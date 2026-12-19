from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from .artifacts import (
    append_train_log_row,
    collect_environment,
    dump_run_config,
    ensure_dir,
    mean_last_n,
    negative_prompt_sha256,
    setup_logger,
    utc_now,
    write_json,
    write_summary_row,
    write_train_log_header,
    write_yaml,
)
from .config import Phase1Config
from .data import (
    ClassSpec,
    SupportPair,
    assert_ready_for_training,
    build_data_inventory,
    build_fold_input_manifest,
    class_by_name,
    discover_classes,
    fit_canvas,
    load_class_manifest,
    load_support_pairs,
    prepend_trigger,
    support_manifest_sha256,
)
from .hashing import sha256_file
from .lora import LoRANetwork, assert_no_expert_bank_scan, save_kohya_lora
from .text_encode import encode_conditional_prompt

WEIGHT_PREFIXES = ("diffusion_pytorch_model", "model")


def to_torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def detect_weight_variant(model_dir: Path, subfolder: str) -> str | None:
    folder = model_dir / subfolder
    if not folder.is_dir():
        return None
    for prefix in WEIGHT_PREFIXES:
        for ext in (".safetensors", ".bin"):
            if (folder / f"{prefix}{ext}").exists():
                return None
            if any(folder.glob(f"{prefix}-*{ext}")):
                return None
    variants = set()
    for weight_file in folder.glob("*.safetensors"):
        prefix, _, variant = weight_file.stem.partition(".")
        if prefix in WEIGHT_PREFIXES and variant:
            variants.add(variant.split("-")[0])
    if len(variants) == 1:
        return variants.pop()
    if len(variants) > 1:
        raise RuntimeError(f"{folder} 中存在多个权重变体 {sorted(variants)}，请指定 variant")
    return None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _progress(iterable, total: int, desc: str):
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc, leave=True)
    except Exception:
        return iterable


@dataclass
class CachedShot:
    pair: SupportPair
    conditioned_prompt: str
    z0: torch.Tensor
    prompt_embeds: torch.Tensor
    pooled_embeds: torch.Tensor
    time_ids: torch.Tensor


class TrainEngine:
    def __init__(self, cfg: Phase1Config, device: torch.device, verbose: bool = True):
        self.cfg = cfg
        self.device = device
        self.verbose = verbose
        self.components: dict[str, Any] = {}
        self.scheduler: EulerDiscreteScheduler | None = None
        self.network = LoRANetwork(cfg)
        self.dtype = to_torch_dtype(cfg.dtype)
        self.vae_dtype = to_torch_dtype(cfg.vae_dtype)
        self.load_seconds = 0.0
        self.cuda_note = ""
        self.vae_unloaded = False
        self.te_unloaded = False

    def load_base(self) -> None:
        started = time.time()
        model_dir = self.cfg.base_model_dir
        if not model_dir.is_dir():
            raise FileNotFoundError(f"❌ 底模目录不存在: {model_dir}")
        assert_no_expert_bank_scan([model_dir])

        if self.cfg.variant is None:
            v_te = detect_weight_variant(model_dir, "text_encoder")
            v_te2 = detect_weight_variant(model_dir, "text_encoder_2")
            v_unet = detect_weight_variant(model_dir, "unet")
            v_vae = detect_weight_variant(model_dir, "vae")
        else:
            forced = None if str(self.cfg.variant).lower() == "none" else self.cfg.variant
            v_te = v_te2 = v_unet = v_vae = forced

        if self.verbose:
            print(f"📂 底模: {model_dir}")
            print(f"🎯 设备: {self.device} (unet/clip={self.cfg.dtype}, vae={self.cfg.vae_dtype})")
            print(f"🔎 权重变体: te={v_te}, te2={v_te2}, unet={v_unet}, vae={v_vae}")
            print("🚫 专家库: 本进程不扫描、不加载 expert_bank_lora/*.safetensors")

        self.components["tokenizer"] = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
        self.components["tokenizer_2"] = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer_2")
        self.components["text_encoder"] = CLIPTextModel.from_pretrained(
            model_dir, subfolder="text_encoder", torch_dtype=self.dtype, variant=v_te
        ).to(self.device)
        self.components["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
            model_dir, subfolder="text_encoder_2", torch_dtype=self.dtype, variant=v_te2
        ).to(self.device)
        self.components["unet"] = UNet2DConditionModel.from_pretrained(
            model_dir, subfolder="unet", torch_dtype=self.dtype, variant=v_unet
        ).to(self.device)
        self.components["vae"] = AutoencoderKL.from_pretrained(
            model_dir, subfolder="vae", torch_dtype=self.vae_dtype, variant=v_vae
        ).to(self.device)

        if self.cfg.scheduler_name != "EulerDiscreteScheduler":
            raise ValueError(f"不支持的调度器: {self.cfg.scheduler_name}")
        scheduler = EulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
        scheduler.config.timestep_spacing = self.cfg.timestep_spacing
        scheduler.config.use_karras_sigmas = self.cfg.use_karras_sigmas
        scheduler.config.steps_offset = self.cfg.steps_offset
        scheduler.set_timesteps(self.cfg.num_train_timesteps, device=self.device)
        self.scheduler = scheduler

        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            self.components[key].eval()
            self.components[key].requires_grad_(False)

        if self.cfg.gradient_checkpointing:
            self.components["unet"].enable_gradient_checkpointing()

        self.vae_unloaded = False
        self.te_unloaded = False
        self.load_seconds = time.time() - started
        if self.verbose:
            print(f"✅ 底模已加载 ⏱️ {self.load_seconds:.1f}s | {self.memory_text()}")

    def _ensure_vae(self) -> None:
        if "vae" in self.components and self.components["vae"] is not None:
            return
        model_dir = self.cfg.base_model_dir
        variant = detect_weight_variant(model_dir, "vae") if self.cfg.variant is None else self.cfg.variant
        self.components["vae"] = AutoencoderKL.from_pretrained(
            model_dir, subfolder="vae", torch_dtype=self.vae_dtype, variant=variant
        ).to(self.device)
        self.components["vae"].eval()
        self.components["vae"].requires_grad_(False)
        self.vae_unloaded = False

    def _ensure_text_encoders(self) -> None:
        if "text_encoder" in self.components and self.components["text_encoder"] is not None:
            return
        model_dir = self.cfg.base_model_dir
        if self.cfg.variant is None:
            v_te = detect_weight_variant(model_dir, "text_encoder")
            v_te2 = detect_weight_variant(model_dir, "text_encoder_2")
        else:
            v_te = v_te2 = self.cfg.variant
        self.components["text_encoder"] = CLIPTextModel.from_pretrained(
            model_dir, subfolder="text_encoder", torch_dtype=self.dtype, variant=v_te
        ).to(self.device)
        self.components["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
            model_dir, subfolder="text_encoder_2", torch_dtype=self.dtype, variant=v_te2
        ).to(self.device)
        for key in ("text_encoder", "text_encoder_2"):
            self.components[key].eval()
            self.components[key].requires_grad_(False)
        self.te_unloaded = False

    def unload_vae(self) -> None:
        module = self.components.pop("vae", None)
        del module
        self.vae_unloaded = True
        self._empty_cache()

    def unload_text_encoders(self) -> None:
        for key in ("text_encoder", "text_encoder_2"):
            module = self.components.pop(key, None)
            del module
        self.te_unloaded = True
        self._empty_cache()

    def encode_support_image(self, pair: SupportPair) -> torch.Tensor:
        self._ensure_vae()
        vae = self.components["vae"]
        with Image.open(pair.image_path) as raw:
            raw.load()
            image, _ = fit_canvas(
                raw,
                width=self.cfg.canvas_width,
                height=self.cfg.canvas_height,
                pad_color=self.cfg.pad_color,
                crop_mode=self.cfg.crop_mode,
            )
        array = np.asarray(image, dtype="float32") / 255.0
        pixel = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        pixel = pixel * 2.0 - 1.0
        pixel = pixel.to(device=self.device, dtype=self.vae_dtype)
        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))
        shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
        with torch.no_grad():
            encoded = vae.encode(pixel)
            posterior = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded[0]
            latents = posterior.mode() if hasattr(posterior, "mode") else posterior.mean
            latents = (latents - shift_factor) * scaling_factor
        expected_h = self.cfg.canvas_height // self.cfg.vae_scale_factor
        expected_w = self.cfg.canvas_width // self.cfg.vae_scale_factor
        if tuple(latents.shape) != (1, self.cfg.latent_channels, expected_h, expected_w):
            raise RuntimeError(
                f"VAE latent 形状异常: {tuple(latents.shape)}, "
                f"期望 (1, {self.cfg.latent_channels}, {expected_h}, {expected_w})"
            )
        return latents.float().cpu()

    def encode_support_text(self, prompt: str, num_chunks: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
        self._ensure_text_encoders()
        with torch.no_grad():
            hidden, pooled, used = encode_conditional_prompt(
                self.components,
                prompt,
                device=self.device,
                dtype=self.dtype,
                num_chunks=num_chunks,
            )
        return hidden.cpu(), pooled.cpu(), used

    def time_ids(self) -> torch.Tensor:
        width, height = self.cfg.canvas_width, self.cfg.canvas_height
        return torch.tensor([[width, height, 0, 0, width, height]], dtype=torch.float32)

    def sigma_of(self, timestep: int) -> float:
        if self.scheduler is None:
            raise RuntimeError("调度器尚未加载")
        matches = (self.scheduler.timesteps == timestep).nonzero()
        if matches.numel() == 0:
            raise KeyError(f"timestep {timestep} 不在 Euler 离散表中")
        index = int(matches[0].item())
        return float(self.scheduler.sigmas[index].detach().cpu())

    def cache_support(self, pairs: list[SupportPair], trigger: str) -> list[CachedShot]:
        chunk_counts: list[int] = []
        prompts: list[str] = []
        latents: list[torch.Tensor] = []
        for pair in pairs:
            text = prepend_trigger(pair.prompt, trigger)
            prompts.append(text)
            latents.append(self.encode_support_image(pair))
            _, _, n_chunk = self.encode_support_text(text)
            chunk_counts.append(n_chunk)
        max_chunks = max(chunk_counts)
        time_ids = self.time_ids()
        cached: list[CachedShot] = []
        for pair, text, z0 in zip(pairs, prompts, latents):
            hidden, pooled, _ = self.encode_support_text(text, num_chunks=max_chunks)
            cached.append(
                CachedShot(
                    pair=pair,
                    conditioned_prompt=text,
                    z0=z0,
                    prompt_embeds=hidden,
                    pooled_embeds=pooled,
                    time_ids=time_ids.clone(),
                )
            )
        if self.cfg.unload_vae:
            self.unload_vae()
            if self.verbose:
                print(f"🧹 已卸载 VAE | {self.memory_text()}")
        if self.cfg.unload_text_encoder:
            self.unload_text_encoders()
            if self.verbose:
                print(f"🧹 已卸载 Text Encoder | {self.memory_text()}")
        return cached

    def inject_fresh_lora(self, seed: int) -> int:
        unet = self.components["unet"]
        unet.requires_grad_(False)
        count = self.network.inject(unet, seed=seed)
        if self.verbose:
            n_params = sum(p.numel() for p in self.network.trainable_parameters())
            print(f"🧩 新 LoRA 已注入: {count} 个模块 | 可训练参数 {n_params:,} | rank={self.cfg.lora_rank} alpha={self.cfg.lora_alpha:g}")
        return count

    def drop_lora(self) -> None:
        if "unet" in self.components and self.network.injected:
            self.network.remove(self.components["unet"])

    def memory_text(self) -> str:
        if not torch.cuda.is_available():
            return "显存: 无 CUDA"
        allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        total = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
        return f"显存 {allocated:.2f}GB / 预留 {reserved:.2f}GB / 共 {total:.2f}GB"

    def peak_vram_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3))

    def reset_peak_vram(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def _empty_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def unload(self) -> None:
        try:
            self.drop_lora()
        except Exception:
            pass
        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            module = self.components.pop(key, None)
            del module
        self.components.clear()
        self.scheduler = None
        self._empty_cache()


def _format_loss(value: Any) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.10g}"


def _build_optimizer(cfg: Phase1Config, params: list[torch.nn.Parameter]) -> torch.optim.Optimizer:
    if cfg.optimizer != "adamw":
        raise ValueError(f"正式协议只允许 AdamW，收到 {cfg.optimizer}")
    if cfg.allow_8bit_adam:
        raise RuntimeError("正式协议禁止 8-bit Adam")
    return torch.optim.AdamW(
        params,
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
    )


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is None:
            continue
        grad = param.grad.detach()
        if not torch.isfinite(grad).all():
            return float("nan")
        total += float(grad.float().norm(2).item() ** 2)
    return float(math.sqrt(total))


def train_one_fold(
    cfg: Phase1Config,
    engine: TrainEngine,
    spec: ClassSpec,
    logger,
) -> dict[str, Any]:
    class_name = spec.class_name
    seed = cfg.fold_seed(spec.class_id)
    fold_dir = ensure_dir(cfg.fold_dir(class_name))
    ckpt_dir = ensure_dir(fold_dir / "checkpoints")
    log_dir = ensure_dir(fold_dir / "logs")
    fold_logger = setup_logger(f"b5.phase1.{class_name}", log_dir / "fold.log")
    train_log_path = fold_dir / "train_log.csv"
    write_train_log_header(train_log_path)

    started = time.time()
    engine.reset_peak_vram()
    seed_everything(seed)
    engine.drop_lora()

    support = load_support_pairs(cfg, class_name)
    input_manifest = build_fold_input_manifest(cfg, spec, support)
    write_json(fold_dir / "input_manifest.json", input_manifest)
    run_config = dump_run_config(cfg, extra={
        "fold_id": class_name,
        "class_id": spec.class_id,
        "seed": seed,
        "negative_prompt_sha256": negative_prompt_sha256(cfg),
        "base_model_index_sha256": sha256_file(cfg.base_model_dir / "model_index.json"),
    })
    write_yaml(fold_dir / "run_config.yaml", run_config)

    fold_logger.info("Fold %s class_id=%s seed=%s shots=%d", class_name, spec.class_id, seed, len(support))
    logger.info("🧊 %s: 缓存 5 个 latent / 文本条件，随后卸载 VAE", class_name)

    losses: list[float] = []
    skipped = 0
    consecutive_bad_grad = 0
    status = "train_complete"
    error = ""
    official_path = fold_dir / cfg.official_lora_name(class_name)
    lora_sha = ""
    final_loss: float | None = None
    unet = engine.components["unet"]
    params: list[torch.nn.Parameter] = []
    optimizer = None

    try:
        cached = engine.cache_support(support, trigger=class_name)
        engine.inject_fresh_lora(seed=seed)
        unet.train()
        params = engine.network.trainable_parameters()
        optimizer = _build_optimizer(cfg, params)
        use_scaler = cfg.dtype == "fp16"
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
        amp_dtype = to_torch_dtype(cfg.dtype)

        if engine.scheduler is None:
            raise RuntimeError("调度器尚未加载")
        train_timesteps = engine.scheduler.timesteps
        n_t = int(train_timesteps.shape[0])

        iterator = _progress(range(1, cfg.steps + 1), total=cfg.steps, desc=f"🚂 {class_name}")
        for step in iterator:
            step_t0 = time.time()
            support_index = (step - 1) % cfg.n_shots
            shot = cached[support_index]
            step_gen = torch.Generator(device="cpu").manual_seed(int(seed) + step * 1_000_003 + support_index)
            t_index = int(torch.randint(0, n_t, (1,), generator=step_gen).item())
            timestep = int(train_timesteps[t_index].item())
            sigma = engine.sigma_of(timestep)
            epsilon = torch.randn(shot.z0.shape, generator=step_gen, dtype=torch.float32)
            z0 = shot.z0
            z_t = z0 + epsilon * sigma
            z_in = z_t / math.sqrt(sigma * sigma + 1.0)

            z_in_gpu = z_in.to(device=engine.device, dtype=amp_dtype)
            t_gpu = torch.tensor([timestep], device=engine.device, dtype=torch.long)
            hidden = shot.prompt_embeds.to(device=engine.device, dtype=amp_dtype)
            pooled = shot.pooled_embeds.to(device=engine.device, dtype=amp_dtype)
            time_ids = shot.time_ids.to(device=engine.device, dtype=amp_dtype)
            eps_gpu = epsilon.to(device=engine.device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            skip_reason = ""
            loss_value = float("nan")
            grad_norm = float("nan")
            did_skip = False

            try:
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=cfg.dtype != "fp32"):
                    pred = unet(
                        z_in_gpu,
                        t_gpu,
                        encoder_hidden_states=hidden,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                        return_dict=False,
                    )[0]
                loss = (pred.float() - eps_gpu).pow(2).mean()
                loss_value = float(loss.detach().item())
                if not math.isfinite(loss_value):
                    status = "train_failed"
                    error = f"step {step} 出现非有限 loss={loss_value}"
                    append_train_log_row(train_log_path, {
                        "step": step,
                        "support_index": support_index,
                        "support_stem": shot.pair.stem,
                        "timestep": timestep,
                        "sigma": f"{sigma:.8g}",
                        "loss": _format_loss(loss_value),
                        "lr": cfg.learning_rate,
                        "grad_norm": "",
                        "peak_vram_gb": f"{engine.peak_vram_gb():.4f}",
                        "step_time_sec": f"{time.time() - step_t0:.4f}",
                        "skipped": 1,
                        "skip_reason": "nonfinite_loss",
                    })
                    raise RuntimeError(error)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = _grad_norm(params)
                if not math.isfinite(grad_norm):
                    did_skip = True
                    skip_reason = "nonfinite_grad"
                    skipped += 1
                    consecutive_bad_grad += 1
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    fold_logger.warning("step %d 非有限梯度，跳过更新 (%d/%d)", step, consecutive_bad_grad, cfg.nonfinite_grad_patience)
                    if consecutive_bad_grad >= cfg.nonfinite_grad_patience:
                        status = "train_failed"
                        error = f"连续 {consecutive_bad_grad} 次非有限梯度"
                        raise RuntimeError(error)
                else:
                    consecutive_bad_grad = 0
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    losses.append(loss_value)
                    final_loss = loss_value
            except torch.cuda.OutOfMemoryError as exc:
                status = "train_failed"
                error = f"OOM at step {step}: {exc}"
                engine._empty_cache()
                raise RuntimeError(error) from exc

            peak = engine.peak_vram_gb()
            append_train_log_row(train_log_path, {
                "step": step,
                "support_index": support_index,
                "support_stem": shot.pair.stem,
                "timestep": timestep,
                "sigma": f"{sigma:.8g}",
                "loss": _format_loss(loss_value),
                "lr": cfg.learning_rate,
                "grad_norm": "" if did_skip else f"{grad_norm:.8g}",
                "peak_vram_gb": f"{peak:.4f}",
                "step_time_sec": f"{time.time() - step_t0:.4f}",
                "skipped": int(did_skip),
                "skip_reason": skip_reason,
            })
            if step % cfg.checkpoint_every == 0 or step == cfg.steps:
                ckpt_path = ckpt_dir / f"step_{step:06d}.safetensors"
                save_kohya_lora(
                    engine.network,
                    ckpt_path,
                    class_name=class_name,
                    seed=seed,
                    extra_metadata={"ss_steps": str(step)},
                )
                fold_logger.info("💾 checkpoint %s", ckpt_path.name)

        save_kohya_lora(
            engine.network,
            official_path,
            class_name=class_name,
            seed=seed,
            extra_metadata={"ss_steps": str(cfg.steps)},
        )
        lora_sha = sha256_file(official_path)
        final_ckpt = ckpt_dir / f"step_{cfg.steps:06d}.safetensors"
        if final_ckpt.is_file() and sha256_file(final_ckpt) != lora_sha:
            fold_logger.warning("step-150 checkpoint 与正式权重哈希不同，以正式文件为准")
    except Exception as exc:
        if status == "train_complete":
            status = "train_failed"
            error = f"{type(exc).__name__}: {exc}"
        fold_logger.exception("❌ Fold %s 失败: %s", class_name, error or exc)
        logger.error("❌ Fold %s 失败: %s", class_name, error or exc)
    finally:
        try:
            unet.eval()
        except Exception:
            pass
        try:
            engine.drop_lora()
        except Exception:
            pass
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        optimizer = None
        engine._empty_cache()

    adaptation_time = time.time() - started
    peak_vram = engine.peak_vram_gb()
    last10 = mean_last_n(losses, 10)
    manifest = {
        "protocol": cfg.protocol,
        "fold_id": class_name,
        "target_class": class_name,
        "trigger_word": class_name,
        "class_id": spec.class_id,
        "n_shots": cfg.n_shots,
        "steps": cfg.steps if status == "train_complete" else len(losses),
        "learning_rate": cfg.learning_rate,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "lora_scale_infer": cfg.lora_infer_scale,
        "seed": seed,
        "lora_path": str(official_path) if status == "train_complete" else "",
        "lora_sha256": lora_sha,
        "final_loss": final_loss,
        "mean_last10_loss": last10,
        "adaptation_time_sec": round(adaptation_time, 4),
        "train_peak_vram_gb": round(peak_vram, 4),
        "support_manifest_sha256": support_manifest_sha256(input_manifest),
        "base_model_dir": str(cfg.base_model_dir),
        "config_sha256": cfg.fingerprint(),
        "expert_bank_loaded": False,
        "status": status,
        "error": error,
        "n_skipped_grad": skipped,
        "train_timestamp": utc_now(),
    }
    write_json(fold_dir / "train_manifest.json", manifest)
    write_json(fold_dir / "environment.json", collect_environment({
        "fold_id": class_name,
        "cuda_visible_note": engine.cuda_note,
        "base_load_seconds": engine.load_seconds,
        "peak_vram_gb": peak_vram,
        "expert_bank_loaded": False,
    }))
    summary = {
        "fold_id": class_name,
        "target_class": class_name,
        "status": status,
        "steps": cfg.steps if status == "train_complete" else len(losses),
        "final_loss": _format_loss(final_loss),
        "mean_last10_loss": _format_loss(last10),
        "adaptation_time_sec": round(adaptation_time, 4),
        "train_peak_vram_gb": round(peak_vram, 4),
        "lora_sha256": lora_sha,
        "seed": seed,
        "n_skipped_grad": skipped,
        "error": error,
    }
    write_summary_row(cfg.train_root / "train_summary.csv", summary)
    logger.info(
        "🏁 Fold %s → %s | loss=%s time=%.1fs peak=%.2fGB",
        class_name,
        status,
        _format_loss(final_loss),
        adaptation_time,
        peak_vram,
    )
    return manifest


def fold_is_complete(cfg: Phase1Config, class_name: str) -> bool:
    path = cfg.fold_dir(class_name) / "train_manifest.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if payload.get("status") != "train_complete":
        return False
    lora_path = payload.get("lora_path")
    return bool(lora_path) and Path(lora_path).is_file()


def confirm_start(cfg: Phase1Config, folds: list[str], assume_yes: bool) -> None:
    print("⚓  ShipLoraHub B5  阶段一 · Few-shot LoRA 微调")
    print(f"📌  协议 {cfg.protocol} | 版本 train_{cfg.train_version}")
    print(f"📁  输出 {cfg.train_root}")
    print(f"🧮  {len(folds)} 折 × {cfg.n_shots}-shot × {cfg.steps} step | lr={cfg.learning_rate:g} | rank={cfg.lora_rank} alpha={cfg.lora_alpha:g}")
    print(f"🖼️  画布 {cfg.canvas_width}×{cfg.canvas_height} | 调度 Euler trailing {cfg.num_train_timesteps}")
    print("🚫  不加载专家库 LoRA，不读 Test Prompt / GT 内容")
    print(f"📋  Folds: {', '.join(folds)}")
    if assume_yes:
        print("✅  --yes：跳过确认，直接开跑")
        return
    if not sys_stdin_is_tty():
        raise RuntimeError("非交互终端请加上 --yes 以确认开跑")
    answer = input("❓ 确认开始阶段一训练？[y/N] ").strip().lower()
    if answer not in {"y", "yes"}:
        raise KeyboardInterrupt("用户取消")


def sys_stdin_is_tty() -> bool:
    import sys
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


def run_phase1(
    cfg: Phase1Config,
    folds: list[str] | None = None,
    resume: bool = True,
    force: bool = False,
    dry_run: bool = False,
    assume_yes: bool = False,
    cuda_note: str = "",
) -> int:
    train_root = ensure_dir(cfg.train_root)
    ensure_dir(train_root / "logs")
    logger = setup_logger("b5.phase1", train_root / "logs" / "phase1.log")

    classes = load_class_manifest(cfg)
    inventory = build_data_inventory(cfg, classes)
    write_json(train_root / "data_inventory.json", inventory)
    write_yaml(train_root / "config.yaml", dump_run_config(cfg))
    write_json(train_root / "environment.json", collect_environment({
        "cuda_visible_note": cuda_note,
        "expert_bank_loaded": False,
    }))
    assert_ready_for_training(inventory, cfg)

    available = [item.class_name for item in classes]
    data_names = discover_classes(cfg)
    target_folds = available if not folds else folds
    unknown = [name for name in target_folds if name not in available]
    missing_data = [name for name in target_folds if name not in data_names]
    if unknown:
        raise KeyError(f"未知 Fold: {unknown}；manifest 中可用: {available}")
    if missing_data:
        raise FileNotFoundError(f"数据目录缺少: {missing_data}")

    confirm_start(cfg, target_folds, assume_yes=assume_yes or dry_run)
    logger.info("B5 阶段一 | version=%s | folds=%s", cfg.train_version, ",".join(target_folds))
    if dry_run:
        logger.info("dry-run：已完成数据清单与配置校验，不加载底模、不训练")
        print("🧪 dry-run 通过，未加载底模。")
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA，B5 阶段一需要 GPU")
    if cfg.allow_cpu_offload:
        raise RuntimeError("正式协议禁止 CPU offload")

    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    engine = TrainEngine(cfg, device=device, verbose=True)
    engine.cuda_note = cuda_note
    engine.load_base()

    failed: list[str] = []
    try:
        for index, class_name in enumerate(target_folds):
            if resume and not force and fold_is_complete(cfg, class_name):
                logger.info("⏭️  跳过已完成 Fold: %s", class_name)
                print(f"⏭️  跳过已完成 Fold: {class_name}")
                continue
            spec = class_by_name(classes, class_name)
            logger.info("==== Fold %d/%d %s ====", index + 1, len(target_folds), class_name)
            print(f"\n🚢  Fold {index + 1}/{len(target_folds)}  {class_name}")
            result = train_one_fold(cfg, engine, spec, logger)
            if result.get("status") != "train_complete":
                failed.append(class_name)
    finally:
        engine.unload()

    logger.info("阶段一结束，结果目录: %s", train_root)
    print(f"📦 结果目录: {train_root}")
    if failed:
        print(f"⚠️  失败折: {', '.join(failed)}")
        return 1
    print("🎉 阶段一全部完成")
    return 0
