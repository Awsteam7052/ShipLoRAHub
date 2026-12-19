"""Kohya SDXL UNet LoRA：rank=64 / alpha=32，A 高斯、B 全零，导出 networks.lora。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
from safetensors.torch import save_file

from .config import Phase1Config

DIFFUSERS_SUFFIX_TO_KOHYA: tuple[tuple[str, str], ...] = (
    ("attn1.to_out.0", "attn1_to_out_0"),
    ("attn2.to_out.0", "attn2_to_out_0"),
    ("ff.net.0.proj", "ff_net_0_proj"),
    ("ff.net.2", "ff_net_2"),
    ("attn1.to_q", "attn1_to_q"),
    ("attn1.to_k", "attn1_to_k"),
    ("attn1.to_v", "attn1_to_v"),
    ("attn2.to_q", "attn2_to_q"),
    ("attn2.to_k", "attn2_to_k"),
    ("attn2.to_v", "attn2_to_v"),
    ("proj_in", "proj_in"),
    ("proj_out", "proj_out"),
)


def _in_range(value: int, bounds: tuple[int, int]) -> bool:
    lo, hi = bounds
    return lo <= value <= hi


def _split_suffix(name: str) -> tuple[str, str] | None:
    for suffix, kohya_type in DIFFUSERS_SUFFIX_TO_KOHYA:
        if name == suffix:
            return "", kohya_type
        token = "." + suffix
        if name.endswith(token):
            return name[: -len(token)], kohya_type
    return None


def diffusers_to_kohya_stem(
    module_name: str,
    layers_per_block: int,
    cfg: Phase1Config,
) -> str | None:
    """Diffusers UNet 线性层名 → Kohya `lora_unet_...` stem。不在目标范围内则返回 None。"""
    split = _split_suffix(module_name)
    if split is None:
        return None
    head, kohya_type = split
    if kohya_type not in cfg.target_module_types:
        return None

    parts = [p for p in head.split(".") if p]
    stride = int(layers_per_block) + 1
    extra: list[str] = []
    sgm_prefix: str | None = None

    if len(parts) >= 4 and parts[0] == "down_blocks" and parts[2] == "attentions":
        block_id = int(parts[1])
        layer_id = int(parts[3])
        sgm_id = block_id * stride + layer_id + 1
        if not _in_range(sgm_id, cfg.input_block_range):
            return None
        sgm_prefix = f"input_blocks_{sgm_id}_1"
        extra = parts[4:]
    elif len(parts) >= 3 and parts[0] == "mid_block" and parts[1] == "attentions":
        sgm_id = 1
        if not _in_range(sgm_id, cfg.middle_block_range):
            return None
        sgm_prefix = "middle_block_1"
        extra = parts[3:]
    elif len(parts) >= 4 and parts[0] == "up_blocks" and parts[2] == "attentions":
        block_id = int(parts[1])
        layer_id = int(parts[3])
        sgm_id = block_id * stride + layer_id
        if not _in_range(sgm_id, cfg.output_block_range):
            return None
        sgm_prefix = f"output_blocks_{sgm_id}_1"
        extra = parts[4:]
    else:
        return None

    extra_tokens: list[str] = []
    idx = 0
    while idx < len(extra):
        token = extra[idx]
        if token == "transformer_blocks" and idx + 1 < len(extra):
            tb = int(extra[idx + 1])
            if not _in_range(tb, cfg.transformer_block_range):
                return None
            extra_tokens.append(f"transformer_blocks_{tb}")
            idx += 2
            continue
        extra_tokens.append(token)
        idx += 1

    pieces = ["lora_unet", sgm_prefix, *extra_tokens, kohya_type]
    return "_".join(p for p in pieces if p)


def get_module(root: nn.Module, name: str) -> nn.Module:
    parent, attr = _parent_and_attr(root, name)
    return parent[int(attr)] if attr.isdigit() else getattr(parent, attr)


def set_module(root: nn.Module, name: str, module: nn.Module) -> None:
    parent, attr = _parent_and_attr(root, name)
    if attr.isdigit():
        parent[int(attr)] = module
    else:
        setattr(parent, attr, module)


def _parent_and_attr(root: nn.Module, name: str) -> tuple[Any, str]:
    parts = name.split(".")
    parent: Any = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


class LoRALinear(nn.Module):
    """y = W x + (alpha/rank) B A x。底模线性层冻结；A/B 为 FP32 可训练参数。"""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, kohya_stem: str, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRA 只能包 Linear，收到 {type(base)}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.kohya_stem = kohya_stem
        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        for param in self.base.parameters():
            param.requires_grad = False
        self.lora_down.weight.requires_grad = True
        self.lora_up.weight.requires_grad = True

    def init_default(self, generator: torch.Generator) -> None:
        with torch.no_grad():
            noise = torch.randn(
                self.lora_down.weight.shape,
                generator=generator,
                dtype=torch.float32,
            )
            self.lora_down.weight.copy_(noise * (1.0 / float(self.rank)))
            self.lora_up.weight.zero_()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        base_out = self.base(hidden)
        lora_in = hidden.to(dtype=self.lora_down.weight.dtype)
        lora_out = self.lora_up(self.dropout(self.lora_down(lora_in)))
        return base_out + lora_out.to(dtype=base_out.dtype) * self.scale


@dataclass
class TargetLinear:
    diffusers_name: str
    kohya_stem: str
    in_features: int
    out_features: int


def collect_target_linears(unet: nn.Module, cfg: Phase1Config) -> list[TargetLinear]:
    layers_per_block = int(getattr(unet.config, "layers_per_block", 2))
    targets: list[TargetLinear] = []
    seen_stems: set[str] = set()
    for name, module in unet.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        stem = diffusers_to_kohya_stem(name, layers_per_block, cfg)
        if stem is None:
            continue
        if stem in seen_stems:
            raise RuntimeError(f"Kohya 模块名冲突: {stem} <- {name}")
        seen_stems.add(stem)
        targets.append(
            TargetLinear(
                diffusers_name=name,
                kohya_stem=stem,
                in_features=int(module.in_features),
                out_features=int(module.out_features),
            )
        )
    targets.sort(key=lambda item: item.kohya_stem)
    if cfg.expected_module_count and len(targets) != cfg.expected_module_count:
        raise RuntimeError(
            f"UNet LoRA 目标层数为 {len(targets)}，协议期望 {cfg.expected_module_count}。"
            "请核对 rank/模块范围是否与 manifest 一致。"
        )
    return targets


class LoRANetwork:
    def __init__(self, cfg: Phase1Config):
        self.cfg = cfg
        self.modules: list[LoRALinear] = []
        self.originals: dict[str, nn.Linear] = {}
        self.targets: list[TargetLinear] = []

    @property
    def injected(self) -> bool:
        return bool(self.modules)

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in self.modules:
            params.append(module.lora_down.weight)
            params.append(module.lora_up.weight)
        return params

    def inject(self, unet: nn.Module, seed: int) -> int:
        if self.injected:
            self.remove(unet)
        self.targets = collect_target_linears(unet, self.cfg)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        device = next(unet.parameters()).device
        for target in self.targets:
            base = get_module(unet, target.diffusers_name)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"{target.diffusers_name} 不是 Linear")
            self.originals[target.diffusers_name] = base
            wrapped = LoRALinear(
                base,
                rank=self.cfg.lora_rank,
                alpha=self.cfg.lora_alpha,
                kohya_stem=target.kohya_stem,
                dropout=self.cfg.lora_dropout,
            )
            wrapped.lora_down.to(device=device, dtype=torch.float32)
            wrapped.lora_up.to(device=device, dtype=torch.float32)
            wrapped.init_default(generator)
            set_module(unet, target.diffusers_name, wrapped)
            self.modules.append(wrapped)
        return len(self.modules)

    def remove(self, unet: nn.Module) -> None:
        for name, original in self.originals.items():
            set_module(unet, name, original)
        self.modules.clear()
        self.originals.clear()
        self.targets = []

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        if not self.modules:
            raise RuntimeError("尚未注入 LoRA，无法导出")
        state: dict[str, torch.Tensor] = {}
        alpha = torch.tensor(float(self.cfg.lora_alpha), dtype=torch.float16)
        for module in self.modules:
            stem = module.kohya_stem
            state[f"{stem}.lora_down.weight"] = module.lora_down.weight.detach().to("cpu", torch.float16).contiguous()
            state[f"{stem}.lora_up.weight"] = module.lora_up.weight.detach().to("cpu", torch.float16).contiguous()
            state[f"{stem}.alpha"] = alpha.clone()
        return state

    def kohya_metadata(self, class_name: str, seed: int, extra: dict[str, str] | None = None) -> dict[str, str]:
        meta = {
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(int(self.cfg.lora_rank)),
            "ss_network_alpha": str(int(self.cfg.lora_alpha) if float(self.cfg.lora_alpha).is_integer() else self.cfg.lora_alpha),
            "ss_network_dropout": str(self.cfg.lora_dropout),
            "ss_base_model_version": "sdxl_base_v1-0",
            "ss_sd_model_name": str(self.cfg.base_model_dir),
            "ss_resolution": f"({self.cfg.canvas_width}, {self.cfg.canvas_height})",
            "ss_mixed_precision": self.cfg.dtype,
            "ss_learning_rate": str(self.cfg.learning_rate),
            "ss_unet_lr": str(self.cfg.learning_rate),
            "ss_text_encoder_lr": "0",
            "ss_seed": str(int(seed)),
            "ss_max_train_steps": str(int(self.cfg.steps)),
            "ss_steps": str(int(self.cfg.steps)),
            "ss_num_train_images": str(int(self.cfg.n_shots)),
            "ss_gradient_checkpointing": str(bool(self.cfg.gradient_checkpointing)),
            "ss_optimizer": "AdamW",
            "ss_output_name": f"{class_name}-fewshot-b5",
            "ss_training_comment": "B5-Fewshot-FT phase-1; expert bank never loaded",
            "modelspec.architecture": "stable-diffusion-xl-v1-base/lora",
            "modelspec.implementation": "https://github.com/huggingface/diffusers",
            "modelspec.prediction_type": "epsilon",
            "modelspec.sai_model_spec": "1.0.0",
            "modelspec.title": f"{class_name}-fewshot-b5",
        }
        if extra:
            meta.update({str(k): str(v) for k, v in extra.items()})
        return meta


def save_kohya_lora(
    network: LoRANetwork,
    path: Path,
    class_name: str,
    seed: int,
    extra_metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = network.export_state_dict()
    metadata = network.kohya_metadata(class_name, seed, extra_metadata)
    save_file(state, str(path), metadata=metadata)


def assert_no_expert_bank_scan(paths: Iterable[Path]) -> None:
    for path in paths:
        text = str(path)
        if "expert_bank_lora" in text and text.endswith(".safetensors"):
            raise RuntimeError(f"B5 禁止扫描或加载专家库权重: {path}")
