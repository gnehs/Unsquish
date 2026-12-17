"""Load separate Wan and Flash safetensors checkpoints."""

import json

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from .models.flash.model import FlashVSRConditionNet
from .models.wan.transformer import WanTransformer3DModel


@torch.no_grad()
def load_checkpoints(wan_path, flash_path, *, device="cuda", dtype=torch.bfloat16):
    """Wan includes its prompt; both files include their architecture metadata."""
    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") not in ("refvsr-wan-v1", "relayvsr-wan-x2-v1"):
            raise ValueError("Expected a RelayVSR Wan safetensors checkpoint.")
        wan_config = json.loads(metadata["config"])
        if torch.device(device).type != "cuda":
            # The checkpoint ships a CUDA-only Triton backend; FlexAttention runs elsewhere.
            wan_config["spatial_attention_backend"] = "flex"
        prompt_shape = handle.get_slice("prompt_embeds").get_shape()
        if (
            len(prompt_shape) != 3
            or prompt_shape[0] != 1
            or prompt_shape[1] < 1
            or prompt_shape[2] != wan_config["text_dim"]
        ):
            raise ValueError("Checkpoint prompt shape does not match the Wan model.")
    with safe_open(str(flash_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") not in ("refvsr-flash-v1", "relayvsr-flash-x2-v1"):
            raise ValueError("Expected a RelayVSR Flash safetensors checkpoint.")
        # The native 2x export stores only its constructor overrides.
        flash_config = {"condition_channels": 48, "norm_eps": 1e-5, "rope_theta": 10000.0, **json.loads(metadata["config"])}
    if (
        flash_config.get("condition_mode") != "endpoints"
        or flash_config.get("temporal_rope_policy") != "current_relative"
    ):
        raise ValueError("Flash checkpoint must use endpoints and current_relative RoPE.")
    scale = flash_config.setdefault("upscale_factor", 4)
    if scale not in (2, 4) or (wan_config.get("upscale_factor") or 4) != scale:
        raise ValueError("Wan and Flash checkpoints must share a 2x or 4x scale.")
    wan_config.pop("upscale_factor", None)
    variant = flash_config.pop("variant", "S")
    with init_empty_weights():
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj(unshuffle=4 * scale)
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)
    wan.load_state_dict(load_file(str(wan_path), device="cpu"), strict=True, assign=True)
    flash.load_state_dict(load_file(str(flash_path), device="cpu"), strict=True, assign=True)
    wan = wan.to(device=device, dtype=dtype).eval().requires_grad_(False)
    flash = flash.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return wan, flash
