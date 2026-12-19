from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .hashing import sha256_json
from .schemes import DEFAULT_SCALE_GRID, DEFAULT_TIMESTEP_COUNTS, build_timestep_schemes, union_timesteps

PHASE1_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PHASE1_DIR / "config.yaml"


@dataclass
class Phase1Config:
    protocol: str
    phase: int
    selection_version: str
    data_root: Path
    lora_dir: Path
    lora_manifest: Path
    base_model_dir: Path
    output_root: Path
    support_dirname: str
    prompts_dirname: str
    gt_dirname: str
    n_shots: int
    canvas_width: int
    canvas_height: int
    pad_color: tuple[int, int, int]
    crop_mode: str
    image_extensions: tuple[str, ...]
    timesteps: tuple[int, ...]
    scheduler_num_train_timesteps: int
    timestep_spacing: str
    use_karras_sigmas: bool
    steps_offset: int
    lora_scale: float
    use_cfg: bool
    l1_alpha: float
    mse_reduction: str
    noise_seed_base: int
    relative_gap_epsilon: float
    tie_break: str
    require_all_candidates: bool
    expected_candidate_count: int
    batch_eval: bool
    resident_loras: bool
    sensitivity_version: str
    timestep_schemes: dict[str, tuple[int, ...]]
    sensitivity_lora_scales: tuple[float, ...]
    sensitivity_union_timesteps: tuple[int, ...]
    dtype: str
    vae_dtype: str
    device: str
    variant: str | None
    latent_channels: int
    vae_scale_factor: int
    phase2_record_only: dict[str, Any] = field(default_factory=dict)
    source_yaml: Path | None = None
    run_output_dir: Path | None = None

    @property
    def selection_root(self) -> Path:
        if self.run_output_dir is not None:
            return self.run_output_dir
        return self.output_root / f"selection_{self.selection_version}"

    def fold_dir(self, class_name: str) -> Path:
        return self.selection_root / f"fold_{class_name}"

    @property
    def sensitivity_root(self) -> Path:
        if self.run_output_dir is not None:
            return self.run_output_dir
        return self.output_root / f"sensitivity_{self.sensitivity_version}"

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


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Phase1Config:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件不是 mapping: {config_path}")

    paths = raw.get("paths") or {}
    support = raw.get("support") or {}
    retrieval = raw.get("retrieval") or {}
    sensitivity = raw.get("sensitivity") or {}
    model = raw.get("model") or {}
    timestep_counts = tuple(int(x) for x in sensitivity.get("timestep_counts", DEFAULT_TIMESTEP_COUNTS))
    t_min = int(sensitivity.get("t_min", 150))
    t_max = int(sensitivity.get("t_max", 850))
    schemes = build_timestep_schemes(timestep_counts, t_min=t_min, t_max=t_max)
    schemes["main"] = tuple(int(t) for t in retrieval.get("timesteps", [150, 350, 600, 850]))
    scale_grid = tuple(float(x) for x in sensitivity.get("lora_scales", DEFAULT_SCALE_GRID))
    pad = tuple(int(x) for x in support.get("pad_color", [255, 255, 255]))
    if len(pad) != 3:
        raise ValueError("support.pad_color 必须是长度为 3 的 RGB")

    variant = model.get("variant", None)
    if isinstance(variant, str) and variant.lower() in {"", "null", "none"}:
        variant = None

    cfg = Phase1Config(
        protocol=str(raw.get("protocol", "B4-LoRA-Retrieval")),
        phase=int(raw.get("phase", 1)),
        selection_version=str(raw.get("selection_version", "v001")),
        data_root=_as_path(paths["data_root"]),
        lora_dir=_as_path(paths["lora_dir"]),
        lora_manifest=_as_path(paths["lora_manifest"]),
        base_model_dir=_as_path(paths["base_model_dir"]),
        output_root=_as_path(paths["output_root"]),
        support_dirname=str(paths.get("support_dirname", "few_shot_support")),
        prompts_dirname=str(paths.get("prompts_dirname", "Prompts")),
        gt_dirname=str(paths.get("gt_dirname", "ground_truth_images")),
        n_shots=int(support.get("n_shots", 5)),
        canvas_width=int(support.get("canvas_width", 1024)),
        canvas_height=int(support.get("canvas_height", 512)),
        pad_color=pad,  # type: ignore[arg-type]
        crop_mode=str(support.get("crop_mode", "center")),
        image_extensions=tuple(str(x).lower() for x in support.get("image_extensions", [".png"])),
        timesteps=tuple(int(t) for t in retrieval.get("timesteps", [150, 350, 600, 850])),
        scheduler_num_train_timesteps=int(retrieval.get("scheduler_num_train_timesteps", 1000)),
        timestep_spacing=str(retrieval.get("timestep_spacing", "trailing")),
        use_karras_sigmas=bool(retrieval.get("use_karras_sigmas", False)),
        steps_offset=int(retrieval.get("steps_offset", 0)),
        lora_scale=float(retrieval.get("lora_scale", 0.75)),
        use_cfg=bool(retrieval.get("use_cfg", False)),
        l1_alpha=float(retrieval.get("l1_alpha", 0.0)),
        mse_reduction=str(retrieval.get("mse_reduction", "mean_elements_then_mean_items")),
        noise_seed_base=int(retrieval.get("noise_seed_base", 20261107)),
        relative_gap_epsilon=float(retrieval.get("relative_gap_epsilon", 1e-12)),
        tie_break=str(retrieval.get("tie_break", "expert_id_asc")),
        require_all_candidates=bool(retrieval.get("require_all_candidates", True)),
        expected_candidate_count=int(retrieval.get("expected_candidate_count", 19)),
        batch_eval=bool(retrieval.get("batch_eval", True)),
        resident_loras=bool(retrieval.get("resident_loras", True)),
        sensitivity_version=str(sensitivity.get("version", "v001")),
        timestep_schemes=schemes,
        sensitivity_lora_scales=scale_grid,
        sensitivity_union_timesteps=union_timesteps(schemes),
        dtype=str(model.get("dtype", "fp16")),
        vae_dtype=str(model.get("vae_dtype", "fp32")),
        device=str(model.get("device", "cuda:0")),
        variant=variant,
        latent_channels=int(model.get("latent_channels", 4)),
        vae_scale_factor=int(model.get("vae_scale_factor", 8)),
        phase2_record_only=dict(raw.get("phase2_record_only") or {}),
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
    return cfg
