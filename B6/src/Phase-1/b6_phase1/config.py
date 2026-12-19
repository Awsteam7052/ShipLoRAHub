from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .hashing import sha256_json

PHASE1_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PHASE1_DIR / "config.yaml"
T16_EVEN = (150, 197, 243, 290, 337, 383, 430, 477, 523, 570, 617, 663, 710, 757, 803, 850)


@dataclass
class Phase1Config:
    protocol: str
    phase: int
    adapt_version: str
    method: str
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
    expected_prompts: int
    expected_gt: int
    timesteps: tuple[int, ...]
    scheduler_num_train_timesteps: int
    timestep_spacing: str
    use_karras_sigmas: bool
    steps_offset: int
    use_cfg: bool
    mse_reduction: str
    noise_seed_base: int
    relative_gap_epsilon: float
    failed_loss: float
    batch_eval: bool
    oom_microbatches: tuple[int, ...]
    resident_loras: bool
    extra_global_scale: float
    expected_rank: int
    expected_alpha: float
    expected_candidate_count: int
    retrieve_scale: float
    M: int
    M_allowed: tuple[int, ...]
    tie_break: str
    require_all_candidates: bool
    g0_better_than_zero: bool
    g0_gap_threshold: float
    g0_gap_1pct: float
    oracle_target: bool
    box: tuple[float, float]
    mix_mode: str
    mix_total_scale: float
    init_champion: float
    init_others: float
    sigma0: float
    popsize: int
    n_gen: int
    budget: int
    num_workers: int
    cma_seed_base: int
    equal_weight: float
    top1_scale: float
    b4_reference_scale: float
    snapshot_gens: tuple[int, ...]
    g1_mse_atol: float
    l1_alpha: float
    dtype: str
    vae_dtype: str
    device: str
    variant: str | None
    latent_channels: int
    vae_scale_factor: int
    development_folds: tuple[str, ...]
    gate_fold: str
    allowed_retrieve_fail: tuple[str, ...]
    pilot_folds: tuple[str, ...]
    pilot_output_dirname: str
    pilot_required_g0_folds: tuple[str, ...]
    pilot_min_adapt_complete: int
    preregistered_neighbors: dict[str, list[str]]
    phase2_record_only: dict[str, Any] = field(default_factory=dict)
    source_yaml: Path | None = None
    run_output_dir: Path | None = None

    @property
    def adapt_root(self) -> Path:
        if self.run_output_dir is not None:
            return self.run_output_dir
        return self.output_root / f"adapt_{self.adapt_version}"

    @property
    def calibrate_root(self) -> Path:
        return self.adapt_root / "calibrate"

    @property
    def pilot_root(self) -> Path:
        if self.run_output_dir is not None:
            return self.run_output_dir
        return self.output_root / self.pilot_output_dirname

    def fold_dir(self, class_name: str, root: Path | None = None) -> Path:
        base = self.adapt_root if root is None else root
        return base / f"fold_{class_name}"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in list(payload.items()):
            if isinstance(value, Path):
                payload[key] = str(value)
            elif isinstance(value, tuple):
                payload[key] = list(value)
        return payload

    def fingerprint(self) -> str:
        payload = self.to_dict()
        payload.pop("source_yaml", None)
        payload.pop("run_output_dir", None)
        return sha256_json(payload)

    def validate(self) -> None:
        if self.M not in self.M_allowed:
            raise ValueError(f"M={self.M} 不在允许集合 {list(self.M_allowed)} 中")
        if self.M < 2:
            raise ValueError("M=1 只能当 B4 消融，不能作为 Ours 主实验")
        if self.popsize * self.n_gen != self.budget:
            raise ValueError(
                f"CMA budget 必须等于 popsize*n_gen={self.popsize * self.n_gen}，当前 budget={self.budget}"
            )
        if len(self.box) != 2 or float(self.box[1]) <= float(self.box[0]):
            raise ValueError(f"盒约束非法: {self.box}")
        if abs(float(self.extra_global_scale) - 1.0) > 1e-12:
            raise ValueError("extra_global_scale 必须为 1.0")
        if abs(float(self.l1_alpha)) > 1e-12:
            raise ValueError("纯 MSE，禁止 L1（l1_alpha 必须为 0）")
        if self.use_cfg:
            raise ValueError("检索/CMA 必须关闭 CFG")
        if tuple(int(t) for t in self.timesteps) != T16_EVEN:
            raise ValueError(f"v003 时间步必须是 B4 t16_even {list(T16_EVEN)}")
        if int(self.n_shots) != 5:
            raise ValueError("K 必须为 5")
        if self.mix_mode not in {"rank_harmonic", "champion_rest", "unit_champion"}:
            raise ValueError(f"未知 mix_mode: {self.mix_mode}")
        if not (0.0 < float(self.retrieve_scale) <= 1.5):
            raise ValueError("retrieve_scale 必须落在 (0, 1.5]")
        if not (0.0 < float(self.mix_total_scale) <= float(self.box[1])):
            raise ValueError(f"mix_total_scale 必须落在 (0, {self.box[1]}]")
        for name, value in (("init_champion", self.init_champion), ("init_others", self.init_others), ("top1_scale", self.top1_scale), ("equal_weight", self.equal_weight)):
            if not (float(self.box[0]) <= float(value) <= float(self.box[1])):
                raise ValueError(f"{name}={value} 超出盒约束 {self.box}")


def _as_path(value: Any) -> Path:
    return Path(str(value)).expanduser()


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Phase1Config:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"找不到配置文件: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件不是 mapping: {config_path}")

    paths = raw.get("paths") or {}
    support = raw.get("support") or {}
    probe = raw.get("probe") or {}
    retrieve = raw.get("retrieve") or {}
    compose = raw.get("compose") or {}
    model = raw.get("model") or {}
    development = raw.get("development") or {}
    pilot = raw.get("pilot") or {}
    pad = tuple(int(x) for x in support.get("pad_color", [255, 255, 255]))
    if len(pad) != 3:
        raise ValueError("support.pad_color 必须是长度为 3 的 RGB")

    variant = model.get("variant", None)
    if isinstance(variant, str) and variant.lower() in {"", "null", "none"}:
        variant = None

    box = tuple(float(x) for x in compose.get("box", [0.0, 1.5]))
    neighbors_raw = raw.get("preregistered_neighbors") or {}
    neighbors = {str(k): [str(x) for x in (v or [])] for k, v in neighbors_raw.items()}

    cfg = Phase1Config(
        protocol=str(raw.get("protocol", "B6-ShipLoraHub-RetrieveThenCompose")),
        phase=int(raw.get("phase", 1)),
        adapt_version=str(raw.get("adapt_version", "v003")),
        method=str(raw.get("method", "Retrieve-then-Compose")),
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
        expected_prompts=int(support.get("expected_prompts", 50)),
        expected_gt=int(support.get("expected_gt", 50)),
        timesteps=tuple(int(t) for t in probe.get("timesteps", list(T16_EVEN))),
        scheduler_num_train_timesteps=int(probe.get("scheduler_num_train_timesteps", 1000)),
        timestep_spacing=str(probe.get("timestep_spacing", "trailing")),
        use_karras_sigmas=bool(probe.get("use_karras_sigmas", False)),
        steps_offset=int(probe.get("steps_offset", 0)),
        use_cfg=bool(probe.get("use_cfg", False)),
        mse_reduction=str(probe.get("mse_reduction", "mean_elements_then_mean_items")),
        noise_seed_base=int(probe.get("noise_seed_base", 20261107)),
        relative_gap_epsilon=float(probe.get("relative_gap_epsilon", 1e-12)),
        failed_loss=float(probe.get("failed_loss", 1e6)),
        batch_eval=bool(probe.get("batch_eval", True)),
        oom_microbatches=tuple(int(x) for x in probe.get("oom_microbatches", [8, 1])),
        resident_loras=bool(probe.get("resident_loras", True)),
        extra_global_scale=float(probe.get("extra_global_scale", 1.0)),
        expected_rank=int(probe.get("expected_rank", 64)),
        expected_alpha=float(probe.get("expected_alpha", 32.0)),
        expected_candidate_count=int(retrieve.get("expected_candidate_count", 19)),
        retrieve_scale=float(retrieve.get("retrieve_scale", 0.2)),
        M=int(retrieve.get("M", 3)),
        M_allowed=tuple(int(x) for x in retrieve.get("M_allowed", [2, 3, 4])),
        tie_break=str(retrieve.get("tie_break", "expert_id_asc")),
        require_all_candidates=bool(retrieve.get("require_all_candidates", True)),
        g0_better_than_zero=bool(retrieve.get("g0_better_than_zero", True)),
        g0_gap_threshold=float(retrieve.get("g0_gap_threshold", 0.0)),
        g0_gap_1pct=float(retrieve.get("g0_gap_1pct", 0.01)),
        oracle_target=bool(retrieve.get("oracle_target", True)),
        box=(float(box[0]), float(box[1])),
        mix_mode=str(compose.get("mix_mode", "unit_champion")),
        mix_total_scale=float(compose.get("mix_total_scale", 1.0)),
        init_champion=float(compose.get("init_champion", 1.0)),
        init_others=float(compose.get("init_others", 0.5)),
        sigma0=float(compose.get("sigma0", 0.2)),
        popsize=int(compose.get("popsize", 8)),
        n_gen=int(compose.get("n_gen", 20)),
        budget=int(compose.get("budget", 160)),
        num_workers=int(compose.get("num_workers", 1)),
        cma_seed_base=int(compose.get("cma_seed_base", 20261110)),
        equal_weight=float(compose.get("equal_weight", 0.5)),
        top1_scale=float(compose.get("top1_scale", 1.0)),
        b4_reference_scale=float(compose.get("b4_reference_scale", 0.75)),
        snapshot_gens=tuple(int(x) for x in compose.get("snapshot_gens", [5, 10, 20])),
        g1_mse_atol=float(compose.get("g1_mse_atol", 1e-12)),
        l1_alpha=float(compose.get("l1_alpha", 0.0)),
        dtype=str(model.get("dtype", "fp16")),
        vae_dtype=str(model.get("vae_dtype", "fp32")),
        device=str(model.get("device", "cuda:0")),
        variant=variant,
        latent_channels=int(model.get("latent_channels", 4)),
        vae_scale_factor=int(model.get("vae_scale_factor", 8)),
        development_folds=tuple(str(x) for x in development.get(
            "folds",
            ["PassengerFerry", "RescueVessels", "Dredgers", "AircraftCarriers"],
        )),
        gate_fold=str(development.get("gate_fold", "PassengerFerry")),
        allowed_retrieve_fail=tuple(str(x) for x in development.get("allowed_retrieve_fail", ["AircraftCarriers"])),
        pilot_folds=tuple(str(x) for x in pilot.get(
            "folds",
            ["PassengerFerry", "RescueVessels", "Dredgers"],
        )),
        pilot_output_dirname=str(pilot.get("output_dirname", "adapt_v003_pilot3")),
        pilot_required_g0_folds=tuple(str(x) for x in pilot.get(
            "required_g0_folds",
            ["PassengerFerry", "RescueVessels"],
        )),
        pilot_min_adapt_complete=int(pilot.get("min_adapt_complete", 2)),
        preregistered_neighbors=neighbors,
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

    cfg.validate()
    return cfg
