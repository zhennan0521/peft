"""GALI Integration Module: Apply GALI initialization to an existing PeftModel.

This module provides a high-level API for applying GALI initialization externally —
NO modifications to existing peft source files (config.py, layer.py, model.py) are needed.

Workflow:
    1. Create a PeftModel with `init_lora_weights=False` (skip default init)
    2. Call `apply_gali_init(model, gali_config)` to set lora_A/lora_B and adjust base weights

Example (standalone):
    from peft import get_peft_model, LoraConfig
    from peft.tuners.lora.gali_init import apply_gali_init, GaliInitConfig

    lora_config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        init_lora_weights=False,   # <-- skip default init
    )
    model = get_peft_model(base_model, lora_config)

    gali_cfg = GaliInitConfig(
        svd_cache_dir="./gali_data/svd_cache",
        projection_dir="./gali_data/projections",
        eta=0.7,
    )
    apply_gali_init(model, gali_cfg)

Example (save as PEFT adapter for verl):
    from peft.tuners.lora.gali_init import construct_gali_adapter

    construct_gali_adapter(
        model_path="/path/to/base_model",
        svd_dir="./gali_data/svd_cache",
        projection_dir="./gali_data/projections",
        output_adapter_dir="./gali_data/adapter",
        output_base_model_dir="./gali_data/base_model",
        lora_rank=32, lora_alpha=64, eta=0.7,
    )
"""

from __future__ import annotations

import gc
import json
import os
import shutil
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .gali import (
    GaliConfig,
    _ATTN_MODULES,
    _MLP_MODULES,
    _build_key_to_file_map,
    _load_safetensor_weight,
    _weight_key,
    construct_gali_init,
    select_directions,
)


# ============================================================================
# Config for the external-init workflow
# ============================================================================

@dataclass
class GaliInitConfig:
    """Configuration for external GALI initialization.

    This is separate from the internal GaliConfig used by gali.py's per-layer init.
    It adds fields needed by the high-level apply/construct workflows.
    """
    svd_cache_dir: str = "./gali_data/svd_cache"
    projection_dir: str = "./gali_data/projections"
    eta: float = 0.7
    method: str = "sampling"
    main_ratio: float = 0.7
    weighted_amplitude: bool = False
    seed: int = 42
    target_modules: list[str] | None = None

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = list(_ATTN_MODULES | _MLP_MODULES)


# ============================================================================
# High-level API: Apply GALI init to an existing PeftModel (in-memory)
# ============================================================================

def _parse_lora_layer_info(name: str) -> tuple[int, str] | None:
    """Extract (layer_idx, module_name) from a peft module name.

    Handles patterns like:
        base_model.model.model.layers.5.self_attn.q_proj
        model.layers.12.mlp.gate_proj
    """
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
        return (layer_idx, module_name)
    return None


def apply_gali_init(
    model: nn.Module,
    config: GaliInitConfig,
    adapter_name: str = "default",
) -> None:
    """Apply GALI initialization to all LoRA layers in a PeftModel.

    The model should have been created with `init_lora_weights=False`.
    This function:
      1. Iterates over all LoRA layers
      2. Loads precomputed SVD and projection data
      3. Sets lora_A/lora_B weights
      4. Adjusts base weights: W_frozen = W_0 - scaling * B_init @ A_init

    Args:
        model: A PeftModel with LoRA layers.
        config: GaliInitConfig with paths and hyperparameters.
        adapter_name: Name of the LoRA adapter (usually "default").
    """
    generator = torch.Generator().manual_seed(config.seed)
    initialized = 0

    for name, module in model.named_modules():
        # Check if this is a LoRA layer (has lora_A and lora_B)
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if adapter_name not in module.lora_A:
            continue

        info = _parse_lora_layer_info(name)
        if info is None:
            continue

        layer_idx, module_name = info
        if module_name not in config.target_modules:
            continue

        tag = f"layer{layer_idx}_{module_name}"
        r = module.r[adapter_name]
        lora_alpha = module.lora_alpha[adapter_name]
        scaling = module.scaling[adapter_name]

        # Load SVD
        svd_path = os.path.join(config.svd_cache_dir, f"{tag}.pt")
        if not os.path.exists(svd_path):
            raise FileNotFoundError(
                f"GALI SVD cache not found: {svd_path}. Run phase0 first."
            )
        svd = torch.load(svd_path, map_location="cpu", weights_only=True)
        U_w, S_w, Vh_w = svd["U"], svd["S"], svd["Vh"]

        # Load importance
        proj_path = os.path.join(config.projection_dir, f"{tag}.pt")
        if os.path.exists(proj_path):
            proj = torch.load(proj_path, map_location="cpu", weights_only=True)
            importance = proj["importance"]
        else:
            import warnings
            warnings.warn(f"GALI projection not found for {tag}, using uniform importance.")
            importance = torch.ones(S_w.shape[0]) / S_w.shape[0]

        # Construct A, B
        A_init, B_init = construct_gali_init(
            U_w=U_w, S_w=S_w, Vh_w=Vh_w,
            importance=importance,
            r=r, lora_alpha=lora_alpha,
            eta=config.eta,
            method=config.method,
            main_ratio=config.main_ratio,
            weighted_amplitude=config.weighted_amplitude,
            generator=generator,
        )

        # Assign weights
        base_layer = module.get_base_layer()
        dtype = base_layer.weight.dtype

        module.lora_A[adapter_name].weight.data = A_init.to(dtype)
        module.lora_B[adapter_name].weight.data = B_init.to(dtype)

        # Adjust base weight so initial output is unchanged
        base_layer.weight.data -= (scaling * (B_init @ A_init)).to(dtype)

        initialized += 1
        del U_w, S_w, Vh_w, A_init, B_init
        gc.collect()

    if initialized == 0:
        raise RuntimeError(
            "No LoRA layers were initialized. Check that the model has LoRA layers "
            "and that target_modules matches."
        )

    print(f"GALI initialized {initialized} LoRA layers.")


# ============================================================================
# High-level API: Construct GALI adapter + modified base model (offline, CPU)
# ============================================================================

def _peft_lora_key(layer_idx: int, module: str, ab: str) -> str:
    """Generate PEFT state dict key for lora_A or lora_B.

    ab: "A" or "B"
    """
    if module in _ATTN_MODULES:
        return f"base_model.model.model.layers.{layer_idx}.self_attn.{module}.lora_{ab}.default.weight"
    else:
        return f"base_model.model.model.layers.{layer_idx}.mlp.{module}.lora_{ab}.default.weight"


def construct_gali_adapter(
    model_path: str,
    svd_dir: str,
    projection_dir: str,
    output_adapter_dir: str,
    output_base_model_dir: str | None = None,
    lora_rank: int = 32,
    lora_alpha: int = 64,
    target_modules: list[str] | None = None,
    eta: float = 0.7,
    method: str = "sampling",
    main_ratio: float = 0.7,
    weighted_amplitude: bool = False,
    seed: int = 42,
    num_layers: int | None = None,
    save_dtype: torch.dtype = torch.bfloat16,
) -> tuple[str, str | None]:
    """Construct GALI adapter and optionally modified base model on CPU.

    Creates:
        - adapter_dir/ with adapter_model.safetensors + adapter_config.json
        - base_model_dir/ with W_frozen = W_0 - (α/r) * B_init @ A_init

    Args:
        model_path: Path to original HF model.
        svd_dir: Phase 0 SVD cache directory.
        projection_dir: Phase 2 projection directory.
        output_adapter_dir: Where to save PEFT adapter.
        output_base_model_dir: Where to save modified base model.
            If None, only adapter is saved (no base weight adjustment).
        lora_rank: LoRA rank.
        lora_alpha: LoRA alpha.
        target_modules: Module names to initialize.
        eta: Concentration parameter for direction selection.
        method: "sampling" or "deterministic".
        main_ratio: For deterministic method.
        weighted_amplitude: Scale amplitude by importance.
        seed: Random seed.
        num_layers: Override auto-detection.
        save_dtype: Dtype for saved tensors.

    Returns:
        (adapter_dir, base_model_dir) paths.
    """
    from safetensors.torch import save_file

    if target_modules is None:
        target_modules = list(_ATTN_MODULES | _MLP_MODULES)

    os.makedirs(output_adapter_dir, exist_ok=True)

    if num_layers is None:
        with open(os.path.join(model_path, "config.json")) as f:
            num_layers = json.load(f)["num_hidden_layers"]

    generator = torch.Generator().manual_seed(seed)
    adapter_state_dict = {}
    frozen_deltas = {}  # weight_key -> delta tensor

    for layer_idx in range(num_layers):
        for module in target_modules:
            tag = f"layer{layer_idx}_{module}"

            # Load SVD
            svd_path = os.path.join(svd_dir, f"{tag}.pt")
            if not os.path.exists(svd_path):
                raise FileNotFoundError(f"SVD cache not found: {svd_path}")
            svd = torch.load(svd_path, map_location="cpu", weights_only=True)
            U_w, S_w, Vh_w = svd["U"], svd["S"], svd["Vh"]

            # Load importance
            proj_path = os.path.join(projection_dir, f"{tag}.pt")
            if os.path.exists(proj_path):
                proj = torch.load(proj_path, map_location="cpu", weights_only=True)
                importance = proj["importance"]
            else:
                import warnings
                warnings.warn(f"No projection for {tag}, using uniform importance.")
                importance = torch.ones(S_w.shape[0]) / S_w.shape[0]

            # Construct init
            A_init, B_init = construct_gali_init(
                U_w=U_w, S_w=S_w, Vh_w=Vh_w,
                importance=importance,
                r=lora_rank, lora_alpha=lora_alpha,
                eta=eta, method=method, main_ratio=main_ratio,
                weighted_amplitude=weighted_amplitude,
                generator=generator,
            )

            # Adapter state dict
            adapter_state_dict[_peft_lora_key(layer_idx, module, "A")] = A_init.to(save_dtype)
            adapter_state_dict[_peft_lora_key(layer_idx, module, "B")] = B_init.to(save_dtype)

            # Base weight delta
            if output_base_model_dir is not None:
                scaling = lora_alpha / lora_rank
                frozen_deltas[_weight_key(layer_idx, module)] = (
                    scaling * (B_init @ A_init)
                ).to(save_dtype)

            del U_w, S_w, Vh_w, A_init, B_init
            gc.collect()

    # ---- Save adapter ----
    save_file(adapter_state_dict, os.path.join(output_adapter_dir, "adapter_model.safetensors"))

    adapter_config = {
        "auto_mapping": None,
        "base_model_name_or_path": model_path,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": False,
        "init_lora_weights": True,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": lora_rank,
        "revision": None,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
    with open(os.path.join(output_adapter_dir, "adapter_config.json"), "w") as f:
        json.dump(adapter_config, f, indent=2)

    # ---- Save modified base model ----
    if output_base_model_dir is not None:
        _save_frozen_base_model(model_path, output_base_model_dir, frozen_deltas)

    return output_adapter_dir, output_base_model_dir


def _save_frozen_base_model(
    model_path: str,
    output_dir: str,
    frozen_deltas: dict[str, torch.Tensor],
) -> None:
    """Create modified base model with W_frozen = W_0 - delta."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    os.makedirs(output_dir, exist_ok=True)

    # Copy non-weight files
    for fname in os.listdir(model_path):
        src = os.path.join(model_path, fname)
        dst = os.path.join(output_dir, fname)
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json":
            continue
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
        elif os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)

    # Determine shard structure
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = ["model.safetensors"]
        weight_map = None

    new_weight_map = {}
    total_size = 0

    for shard_file in shard_files:
        shard_path = os.path.join(model_path, shard_file)
        shard_tensors = {}

        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in frozen_deltas:
                    delta = frozen_deltas[key].to(tensor.dtype)
                    tensor = tensor - delta
                    print(f"  Applied frozen delta to {key} (norm={delta.norm():.4f})")
                shard_tensors[key] = tensor
                new_weight_map[key] = shard_file
                total_size += tensor.numel() * tensor.element_size()

        save_file(shard_tensors, os.path.join(output_dir, shard_file))
        del shard_tensors
        gc.collect()

    if weight_map is not None:
        new_index = {
            "metadata": {"total_size": total_size},
            "weight_map": new_weight_map,
        }
        with open(os.path.join(output_dir, "model.safetensors.index.json"), "w") as f:
            json.dump(new_index, f, indent=2)
