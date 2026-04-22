"""GALI: Gradient-Aligned LoRA Initialization for RL.

Core algorithm for computing GALI initialization. This module provides:
  - SVD precomputation and caching for base model weights
  - Spectral projection analysis (project δW onto W's SVD basis)
  - Cross-round consistency-weighted denoising
  - Direction selection (weighted sampling / deterministic)
  - A_init, B_init construction with optional amplitude weighting

Usage as a peft init method:
    config = LoraConfig(
        init_lora_weights="gali",
        gali_config=GaliConfig(
            svd_cache_dir="./gali_data/svd_cache",
            projection_dir="./gali_data/projections",
            eta=0.7,
        ),
    )

Or standalone:
    from peft.tuners.lora.gali import (
        precompute_svd,
        extract_delta_lowrank,
        compute_projection_spectrum,
        aggregate_projections,
        construct_gali_init,
    )
"""

from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class GaliConfig:
    """Configuration for GALI initialization.

    Args:
        svd_cache_dir: Directory with precomputed SVD of base weights (phase 0 output).
        projection_dir: Directory with spectral projection results (phase 2 output).
        eta: Concentration parameter for direction selection.
            0 = uniform (same as random init), 1 = pure importance (may collapse).
            Recommended: 0.5~0.8.
        method: Direction selection strategy.
            "sampling" = weighted multinomial sampling (recommended).
            "deterministic" = top-k by importance + uniform scatter.
        main_ratio: For deterministic method, fraction of rank allocated to top directions.
        weighted_amplitude: Whether to scale each direction's init amplitude by importance.
        seed: Random seed for reproducible direction selection.
    """

    svd_cache_dir: str = "./gali_data/svd_cache"
    projection_dir: str = "./gali_data/projections"
    eta: float = 0.7
    method: str = "sampling"         # "sampling" | "deterministic"
    main_ratio: float = 0.7          # only for deterministic
    weighted_amplitude: bool = False
    seed: int = 42


# ============================================================================
# Phase 0: SVD Precomputation
# ============================================================================

# Weight key helpers
_ATTN_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj"}
_MLP_MODULES = {"gate_proj", "up_proj", "down_proj"}


def _weight_key(layer_idx: int, module: str) -> str:
    if module in _ATTN_MODULES:
        return f"model.layers.{layer_idx}.self_attn.{module}.weight"
    elif module in _MLP_MODULES:
        return f"model.layers.{layer_idx}.mlp.{module}.weight"
    else:
        raise ValueError(f"Unknown module: {module}")


def _layer_module_from_param_name(param_name: str) -> tuple[int, str]:
    """Extract (layer_idx, module_name) from a peft parameter name.

    E.g. 'base_model.model.model.layers.5.self_attn.q_proj.lora_A.default.weight'
         -> (5, 'q_proj')
    """
    parts = param_name.split(".")
    layer_idx = None
    module_name = None
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            layer_idx = int(parts[i + 1])
        if p in (_ATTN_MODULES | _MLP_MODULES):
            module_name = p
    if layer_idx is None or module_name is None:
        raise ValueError(f"Cannot parse layer/module from: {param_name}")
    return layer_idx, module_name


def precompute_svd(
    model_path: str,
    output_dir: str,
    target_modules: list[str] | None = None,
    num_layers: int | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> str:
    """Phase 0: Compute SVD of W for all target layers. CPU-only.

    Args:
        model_path: Path to HuggingFace model directory.
        output_dir: Where to save SVD cache files.
        target_modules: List of module names (default: all linear).
        num_layers: Override auto-detected layer count.
        compute_dtype: Precision for SVD computation.

    Returns:
        output_dir path.
    """
    from safetensors import safe_open

    if target_modules is None:
        target_modules = list(_ATTN_MODULES | _MLP_MODULES)
    os.makedirs(output_dir, exist_ok=True)

    if num_layers is None:
        with open(os.path.join(model_path, "config.json")) as f:
            num_layers = json.load(f)["num_hidden_layers"]

    key_to_file = _build_key_to_file_map(model_path)

    for layer_idx in range(num_layers):
        for module in target_modules:
            out_path = os.path.join(output_dir, f"layer{layer_idx}_{module}.pt")
            if os.path.exists(out_path):
                continue

            key = _weight_key(layer_idx, module)
            W = _load_safetensor_weight(key, key_to_file).to(compute_dtype)
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)

            torch.save(
                {"U": U.float(), "S": S.float(), "Vh": Vh.float(), "shape": list(W.shape)},
                out_path,
            )
            del W, U, S, Vh
            gc.collect()

    return output_dir


def _build_key_to_file_map(model_path: str) -> dict[str, str]:
    from safetensors import safe_open

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        return {k: os.path.join(model_path, v) for k, v in index["weight_map"].items()}

    single = os.path.join(model_path, "model.safetensors")
    if os.path.exists(single):
        with safe_open(single, framework="pt") as f:
            return {k: single for k in f.keys()}

    raise FileNotFoundError(f"No safetensors files found in {model_path}")


def _load_safetensor_weight(key: str, key_to_file: dict[str, str]) -> torch.Tensor:
    from safetensors import safe_open

    filepath = key_to_file[key]
    with safe_open(filepath, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


# ============================================================================
# Phase 1.5: Delta-W extraction (low-rank)
# ============================================================================

def extract_delta_lowrank(
    model_path: str,
    checkpoint_path: str,
    target_modules: list[str] | None = None,
    num_layers: int | None = None,
    max_rank: int = 64,
) -> dict[str, dict[str, torch.Tensor]]:
    """Extract δW = W_merged - W_0 in low-rank form from a merged checkpoint.

    Args:
        model_path: Original model path.
        checkpoint_path: Merged checkpoint path (HF safetensors format).
        target_modules: Module names.
        num_layers: Override layer count.
        max_rank: Truncation rank for SVD(δW).

    Returns:
        Dict mapping "layer{l}_{module}" -> {"B": [m,k], "A": [k,n], "S": [k]}.
    """
    if target_modules is None:
        target_modules = list(_ATTN_MODULES | _MLP_MODULES)

    if num_layers is None:
        with open(os.path.join(model_path, "config.json")) as f:
            num_layers = json.load(f)["num_hidden_layers"]

    orig_map = _build_key_to_file_map(model_path)
    ckpt_map = _build_key_to_file_map(checkpoint_path)

    result = {}
    for layer_idx in range(num_layers):
        for module in target_modules:
            key = _weight_key(layer_idx, module)
            W0 = _load_safetensor_weight(key, orig_map).float()
            W1 = _load_safetensor_weight(key, ckpt_map).float()
            dW = W1 - W0

            k = min(max_rank, min(dW.shape))
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            U_k, S_k, Vh_k = U[:, :k], S[:k], Vh[:k, :]
            sqrt_S = S_k.sqrt()

            name = f"layer{layer_idx}_{module}"
            result[name] = {
                "B": (U_k * sqrt_S.unsqueeze(0)).bfloat16(),  # [m, k]
                "A": (sqrt_S.unsqueeze(1) * Vh_k).bfloat16(),  # [k, n]
                "S": S_k,
            }
            del W0, W1, dW, U, S, Vh
            gc.collect()

    return result


# ============================================================================
# Phase 2: Spectral Projection Analysis
# ============================================================================

def compute_projection_spectrum(
    U_w: torch.Tensor,   # [m, d]
    Vh_w: torch.Tensor,  # [d, n]
    B: torch.Tensor,     # [m, k]  low-rank factor of δW
    A: torch.Tensor,     # [k, n]  low-rank factor of δW
) -> torch.Tensor:
    """Project δW = B @ A onto W's singular directions.

    P_i = u_i^T @ (B @ A) @ v_i

    Efficient O(d * k * (m + n)) computation instead of O(d * m * n).

    Returns:
        P: [d] projection strength per singular direction of W.
    """
    alpha = U_w.T @ B.float()       # [d, k]
    beta = A.float() @ Vh_w.T       # [k, d]
    P = (alpha * beta.T).sum(dim=1)  # [d]
    return P


def aggregate_projections(
    P_all: torch.Tensor,
    method: str = "consistency",
    threshold: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate projection spectra across K exploration rounds.

    Args:
        P_all: [K, d] per-round projection spectra.
        method: "consistency" (recommended), "median", or "trimmed_mean".
        threshold: Sigmoid threshold for consistency weighting.

    Returns:
        (P_final [d], consistency [d])
    """
    P_abs = P_all.abs()

    if method == "median":
        return P_abs.median(dim=0).values, torch.zeros(P_all.shape[1])

    if method == "trimmed_mean":
        K = P_all.shape[0]
        if K <= 2:
            return P_abs.mean(dim=0), torch.zeros(P_all.shape[1])
        sorted_P = P_abs.sort(dim=0).values
        return sorted_P[1:-1].mean(dim=0), torch.zeros(P_all.shape[1])

    # consistency (default)
    P_mean = P_abs.mean(dim=0)
    P_std = P_abs.std(dim=0)
    consistency = P_mean / (P_std + 1e-8)
    weight = torch.sigmoid(consistency - threshold)
    return P_mean * weight, consistency


# ============================================================================
# Phase 3: Direction Selection & Initialization Construction
# ============================================================================

def select_directions(
    importance: torch.Tensor,
    r: int,
    method: str = "sampling",
    eta: float = 0.7,
    main_ratio: float = 0.7,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select r singular directions from importance distribution.

    Args:
        importance: [d] normalized importance weights.
        r: Number of directions to select.
        method: "sampling" or "deterministic".
        eta: For sampling: mix ratio (importance vs uniform).
        main_ratio: For deterministic: fraction allocated to top directions.
        generator: RNG for reproducibility.

    Returns:
        selected: [r] sorted indices of chosen singular directions.
    """
    d = importance.shape[0]
    r = min(r, d)

    if method == "sampling":
        uniform = torch.ones(d) / d
        mixed = eta * importance + (1 - eta) * uniform
        mixed = mixed.clamp(min=0)
        mixed = mixed / mixed.sum()
        selected = torch.multinomial(mixed, num_samples=r, replacement=False, generator=generator)

    elif method == "deterministic":
        r_main = int(main_ratio * r)
        r_cover = r - r_main
        top_idx = importance.topk(r_main).indices
        mask = torch.ones(d, dtype=torch.bool)
        mask[top_idx] = False
        remaining = mask.nonzero(as_tuple=True)[0]
        if r_cover > 0 and len(remaining) > 0:
            perm = remaining[torch.randperm(len(remaining), generator=generator)[:r_cover]]
            selected = torch.cat([top_idx, perm])
        else:
            selected = top_idx
    else:
        raise ValueError(f"Unknown selection method: {method}")

    return selected.sort().values


def construct_gali_init(
    U_w: torch.Tensor,          # [m, d]
    S_w: torch.Tensor,          # [d]
    Vh_w: torch.Tensor,         # [d, n]
    importance: torch.Tensor,   # [d]
    r: int,
    lora_alpha: int,
    eta: float = 0.7,
    method: str = "sampling",
    main_ratio: float = 0.7,
    weighted_amplitude: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct GALI-initialized A and B matrices for one layer.

    The initialization satisfies: at t=0 the model output is unchanged because
    W_frozen is adjusted to W_0 - (α/r) * B_init @ A_init.

    Args:
        U_w, S_w, Vh_w: SVD of the original weight W.
        importance: [d] per-direction importance from Phase 2.
        r: LoRA rank.
        lora_alpha: LoRA alpha.
        eta, method, main_ratio: Direction selection parameters.
        weighted_amplitude: Scale per-direction amplitude by importance.
        generator: RNG for reproducibility.

    Returns:
        (A_init [r, n], B_init [m, r]) ready to assign to lora_A/lora_B weights.
    """
    selected = select_directions(importance, r, method, eta, main_ratio, generator)

    # Scale: (α/r) * B @ A should be a small perturbation.
    # We set B, A so that (α/r) * B @ A = (1/γ)² * U_sel @ Vh_sel
    # with γ = α/r, so the net contribution per direction is 1.
    gamma = lora_alpha / r
    scale = 1.0 / gamma

    if weighted_amplitude:
        sel_imp = importance[selected]
        sel_imp = sel_imp / (sel_imp.sum() + 1e-12)
        weights = (sel_imp * r).sqrt()
        A_init = scale * torch.diag(weights) @ Vh_w[selected, :]  # [r, n]
        B_init = scale * U_w[:, selected] @ torch.diag(weights)   # [m, r]
    else:
        A_init = scale * Vh_w[selected, :]  # [r, n]
        B_init = scale * U_w[:, selected]   # [m, r]

    return A_init, B_init


# ============================================================================
# Integration: per-layer init called from LoraLayer.update_layer
# ============================================================================

def gali_init_layer(
    lora_layer: nn.Module,
    adapter_name: str,
    config: GaliConfig,
) -> None:
    """Initialize a single LoRA layer using GALI.

    Called from LoraLayer.update_layer when init_lora_weights="gali".
    Loads precomputed SVD and projection data, constructs A/B, adjusts base weight.

    Args:
        lora_layer: The LoraLayer instance (has lora_A, lora_B, get_base_layer(), etc.)
        adapter_name: Name of the adapter (usually "default").
        config: GaliConfig with paths and hyperparameters.
    """
    # Identify which layer and module this is
    # We need to find the layer index and module name from the LoRA layer's context.
    # The parent module's name gives us this info via the _gali_layer_module_hint
    # attribute set by the model-level init.
    layer_idx = getattr(lora_layer, "_gali_layer_idx", None)
    module_name = getattr(lora_layer, "_gali_module_name", None)

    if layer_idx is None or module_name is None:
        raise RuntimeError(
            "GALI init requires _gali_layer_idx and _gali_module_name attributes. "
            "These are set automatically when using GaliConfig. "
            "Make sure gali_config is passed in LoraConfig."
        )

    name = f"layer{layer_idx}_{module_name}"
    r = lora_layer.r[adapter_name]
    lora_alpha = lora_layer.lora_alpha[adapter_name]
    scaling = lora_layer.scaling[adapter_name]

    # Load SVD cache
    svd_path = os.path.join(config.svd_cache_dir, f"{name}.pt")
    if not os.path.exists(svd_path):
        raise FileNotFoundError(
            f"GALI SVD cache not found: {svd_path}. "
            f"Run phase0_svd_precompute.py first."
        )
    svd = torch.load(svd_path, map_location="cpu", weights_only=True)
    U_w, S_w, Vh_w = svd["U"], svd["S"], svd["Vh"]

    # Load projection (importance)
    proj_path = os.path.join(config.projection_dir, f"{name}.pt")
    if os.path.exists(proj_path):
        proj = torch.load(proj_path, map_location="cpu", weights_only=True)
        importance = proj["importance"]
    else:
        # Fallback to uniform if no projection data
        import warnings
        warnings.warn(f"GALI projection not found for {name}, using uniform importance.")
        importance = torch.ones(S_w.shape[0]) / S_w.shape[0]

    # Construct A_init, B_init
    generator = torch.Generator().manual_seed(config.seed)
    A_init, B_init = construct_gali_init(
        U_w=U_w,
        S_w=S_w,
        Vh_w=Vh_w,
        importance=importance,
        r=r,
        lora_alpha=lora_alpha,
        eta=config.eta,
        method=config.method,
        main_ratio=config.main_ratio,
        weighted_amplitude=config.weighted_amplitude,
        generator=generator,
    )

    # Assign to LoRA layers
    # lora_A.weight: [r, in_features], lora_B.weight: [out_features, r]
    base_layer = lora_layer.get_base_layer()
    dtype = base_layer.weight.dtype

    lora_layer.lora_A[adapter_name].weight.data = A_init.to(dtype)
    lora_layer.lora_B[adapter_name].weight.data = B_init.to(dtype)

    # Adjust base weight: W_frozen = W_0 - scaling * B @ A
    # so that the initial model output is unchanged
    base_layer.weight.data -= (scaling * (B_init @ A_init)).to(dtype)

    del U_w, S_w, Vh_w, A_init, B_init
    gc.collect()


def annotate_gali_layers(model: nn.Module) -> None:
    """Annotate LoRA layers with their layer index and module name.

    Must be called before gali_init_layer so that each layer knows
    which SVD/projection file to load.
    """
    for name, module in model.named_modules():
        # Parse names like: base_model.model.model.layers.5.self_attn.q_proj
        parts = name.split(".")
        layer_idx = None
        module_name = None
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    layer_idx = int(parts[i + 1])
                except ValueError:
                    pass
            if p in (_ATTN_MODULES | _MLP_MODULES):
                module_name = p
        if layer_idx is not None and module_name is not None:
            module._gali_layer_idx = layer_idx
            module._gali_module_name = module_name
