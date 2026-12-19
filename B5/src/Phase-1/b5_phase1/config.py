from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .hashing import sha256_json

PHASE1_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PHASE1_DIR / "config.yaml"

DEFAULT_TARGET_MODULE_TYPES = (
    "proj_in",
    "proj_out",
    "attn1_to_q",
    "attn1_to_k",
    "attn1_to_v",
    "attn1_to_out_0",
    "attn2_to_q",
    "attn2_to_k",
    "attn2_to_v",
    "attn2_to_out_0",
    "ff_net_0_proj",
    "ff_net_2",
)


@dataclass
class Phase1Config:
    protocol: str
    phase: int
    train_version: str
    data_root: Path
    lora_manifest: Path
    base_model_dir: Path
    output_root: Path
    phase2_output_root: Path
    support_dirname: str
    prompts_dirname: str
    gt_dirname: str
    n_shots: int
    canvas_width: int
    canvas_height: int
    pad_color: tuple[int, int, int]
    crop_mode: str
    image_extensions: tuple[str, ...]
    steps: int
    learning_rate: float
    lr_scheduler: str
    warmup_steps: int
    batch_size: int
    grad_accum: int
    optimizer: str
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    weight_decay: float
    max_grad_norm: float
    seed_base: int
    gradient_checkpointing: bool
    allow_cpu_offload: bool
    allow_8bit_adam: bool
    unload_vae: bool
    unload_text_encoder: bool
    checkpoint_every: int
    nonfinite_grad_patience: int
    lora_rank: int
    lora_alpha: float
    lora_dropout: float
    train_unet: bool
    train_text_encoder: bool
    lora_init: str
    lora_infer_scale: float
    expected_module_count: int
    target_module_types: tuple[str, ...]
    input_block_range: tuple[int, int]
    middle_block_range: tuple[int, int]
    output_block_range: tuple[int, int]
    transformer_block_range: tuple[int, int]
    dtype: str
    vae_dtype: str
    device: str
    variant: str | None
    prediction_type: str
    scheduler_name: str
    timestep_spacing: str
    use_karras_sigmas: bool
    steps_offset: int
    num_train_timesteps: int
    latent_channels: int
    vae_scale_factor: int
    phase2_record_only: dict[str, Any] = field(default_factory=dict)
    source_yaml: Path | None = None
    run_output_dir: Path | None = None

    @property
    def train_root(self) -> Path:
        if self.run_output_dir is not None:
            return self.run_output_dir
        return self.output_root / f"train_{self.train_version}"

    def fold_dir(self, class_name: str) -> Path:
        return self.train_root / f"fold_{class_name}"

    def official_lora_name(self, class_name: str) -> str:
        return f"{class_name}-fewshot-b5-{self.steps:06d}.safetensors"

    def fold_seed(self, class_id: int) -> int:
        return int(self.seed_base) + int(class_id)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in list(payload.items()):
            if isinstance(value, Path):
                payload[key] = str(value)
        return payload

    def fingerprint(self) -> str:
        payload = self.to_dict()
        payload.pop("source_yaml", None)
        payload.pop("run_output_dir", None)
        return sha256_json(payload)


def _as_path(value: Any) -> Path:
    return Path(str(value)).expanduser()


def _as_int_pair(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    seq = list(value)
    if len(seq) != 2:
        raise ValueError(f"区间必须是长度为 2 的列表，收到: {value}")
    return int(seq[0]), int(seq[1])


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Phase1Config:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件不是 mapping: {config_path}")

    paths = raw.get("paths") or {}
    support = raw.get("support") or {}
    train = raw.get("train") or {}
    lora = raw.get("lora") or {}
    model = raw.get("model") or {}
    phase2 = raw.get("phase2") or {}
    pad = tuple(int(x) for x in support.get("pad_color", [255, 255, 255]))
    if len(pad) != 3:
        raise ValueError("support.pad_color 必须是长度为 3 的 RGB")

    variant = model.get("variant", None)
    if isinstance(variant, str) and variant.lower() in {"", "null", "none"}:
        variant = None

    block_ranges = lora.get("block_ranges") or {}
    cfg = Phase1Config(
        protocol=str(raw.get("protocol", "B5-Fewshot-FT")),
        phase=int(raw.get("phase", 1)),
        train_version=str(raw.get("train_version", "v001")),
        data_root=_as_path(paths["data_root"]),
        lora_manifest=_as_path(paths["lora_manifest"]),
        base_model_dir=_as_path(paths["base_model_dir"]),
        output_root=_as_path(paths["output_root"]),
        phase2_output_root=_as_path(paths.get("phase2_output_root", "/mnt/WDData/ShipLoraHub/B5/output")),
        support_dirname=str(paths.get("support_dirname", "few_shot_support")),
        prompts_dirname=str(paths.get("prompts_dirname", "Prompts")),
        gt_dirname=str(paths.get("gt_dirname", "ground_truth_images")),
        n_shots=int(support.get("n_shots", 5)),
        canvas_width=int(support.get("canvas_width", 1024)),
        canvas_height=int(support.get("canvas_height", 512)),
        pad_color=pad,  # type: ignore[arg-type]
        crop_mode=str(support.get("crop_mode", "center")),
        image_extensions=tuple(str(x).lower() for x in support.get("image_extensions", [".png"])),
        steps=int(train.get("steps", 150)),
        learning_rate=float(train.get("learning_rate", 1.0e-4)),
        lr_scheduler=str(train.get("lr_scheduler", "constant")),
        warmup_steps=int(train.get("warmup_steps", 0)),
        batch_size=int(train.get("batch_size", 1)),
        grad_accum=int(train.get("grad_accum", 1)),
        optimizer=str(train.get("optimizer", "adamw")).lower(),
        adam_beta1=float(train.get("adam_beta1", 0.9)),
        adam_beta2=float(train.get("adam_beta2", 0.999)),
        adam_eps=float(train.get("adam_eps", 1.0e-8)),
        weight_decay=float(train.get("weight_decay", 0.01)),
        max_grad_norm=float(train.get("max_grad_norm", 1.0)),
        seed_base=int(train.get("seed_base", 20261108)),
        gradient_checkpointing=bool(train.get("gradient_checkpointing", True)),
        allow_cpu_offload=bool(train.get("allow_cpu_offload", False)),
        allow_8bit_adam=bool(train.get("allow_8bit_adam", False)),
        unload_vae=bool(train.get("unload_vae", True)),
        unload_text_encoder=bool(train.get("unload_text_encoder", True)),
        checkpoint_every=int(train.get("checkpoint_every", 10)),
        nonfinite_grad_patience=int(train.get("nonfinite_grad_patience", 3)),
        lora_rank=int(lora.get("rank", 64)),
        lora_alpha=float(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.0)),
        train_unet=bool(lora.get("train_unet", True)),
        train_text_encoder=bool(lora.get("train_text_encoder", False)),
        lora_init=str(lora.get("init", "default")),
        lora_infer_scale=float(lora.get("infer_scale", 1.0)),
        expected_module_count=int(lora.get("expected_module_count", 722)),
        target_module_types=tuple(
            str(x) for x in lora.get("target_module_types", DEFAULT_TARGET_MODULE_TYPES)
        ),
        input_block_range=_as_int_pair(block_ranges.get("input_blocks"), (4, 8)),
        middle_block_range=_as_int_pair(block_ranges.get("middle_block"), (1, 1)),
        output_block_range=_as_int_pair(block_ranges.get("output_blocks"), (0, 5)),
        transformer_block_range=_as_int_pair(block_ranges.get("transformer_blocks"), (0, 9)),
        dtype=str(model.get("dtype", "fp16")),
        vae_dtype=str(model.get("vae_dtype", "fp32")),
        device=str(model.get("device", "cuda:0")),
        variant=variant,
        prediction_type=str(model.get("prediction_type", "epsilon")),
        scheduler_name=str(model.get("scheduler", "EulerDiscreteScheduler")),
        timestep_spacing=str(model.get("timestep_spacing", "trailing")),
        use_karras_sigmas=bool(model.get("use_karras_sigmas", False)),
        steps_offset=int(model.get("steps_offset", 0)),
        num_train_timesteps=int(model.get("num_train_timesteps", 1000)),
        latent_channels=int(model.get("latent_channels", 4)),
        vae_scale_factor=int(model.get("vae_scale_factor", 8)),
        phase2_record_only=dict(phase2),
        source_yaml=config_path,
    )

    if overrides:
        for key, value in overrides.items():
            if value is None or not hasattr(cfg, key):
                continue
            current = getattr(cfg, key)
            if isinstance(current, Path):
                value = Path(value)
            setattr(cfg, key, value)

    _validate_frozen_protocol(cfg)
    return cfg


def _validate_frozen_protocol(cfg: Phase1Config) -> None:
    problems: list[str] = []
    if cfg.protocol != "B5-Fewshot-FT":
        problems.append(f"protocol={cfg.protocol}")
    if cfg.phase != 1:
        problems.append(f"phase={cfg.phase}")
    if cfg.n_shots != 5:
        problems.append(f"n_shots={cfg.n_shots}")
    if cfg.steps != 150:
        problems.append(f"steps={cfg.steps}")
    if abs(cfg.learning_rate - 1.0e-4) > 1e-12:
        problems.append(f"learning_rate={cfg.learning_rate}")
    if cfg.batch_size != 1 or cfg.grad_accum != 1:
        problems.append(f"batch={cfg.batch_size}, accum={cfg.grad_accum}")
    if cfg.lora_rank != 64 or float(cfg.lora_alpha) != 32.0:
        problems.append(f"rank/alpha={cfg.lora_rank}/{cfg.lora_alpha}")
    if cfg.train_text_encoder:
        problems.append("禁止训练 Text Encoder LoRA")
    if not cfg.train_unet:
        problems.append("必须训练 UNet LoRA")
    if cfg.allow_cpu_offload or cfg.allow_8bit_adam:
        problems.append("正式协议禁止 CPU offload / 8-bit Adam")
    if cfg.lr_scheduler != "constant" or cfg.warmup_steps != 0:
        problems.append("学习率必须是 constant 且无 warmup")
    if cfg.optimizer != "adamw":
        problems.append(f"optimizer={cfg.optimizer}")
    if cfg.prediction_type != "epsilon":
        problems.append(f"prediction_type={cfg.prediction_type}")
    if cfg.canvas_width != 1024 or cfg.canvas_height != 512:
        problems.append(f"canvas={cfg.canvas_width}x{cfg.canvas_height}")
    if problems:
        raise ValueError("配置偏离 B5 冻结协议: " + " | ".join(problems))
