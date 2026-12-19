from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from .config import Phase1Config
from .data import SupportPair
from .engine import RetrievalEngine, sigma_for_timestep
from .noise import make_noise, noise_seed


@dataclass
class CachedSupport:
    pair: SupportPair
    z0: torch.Tensor
    prompt_embeds: torch.Tensor
    pooled_embeds: torch.Tensor
    time_ids: torch.Tensor
    noises: dict[int, torch.Tensor]


@dataclass
class SupportCache:
    items: list[CachedSupport]
    timesteps: tuple[int, ...]
    noise_seed_base: int
    sigmas: dict[int, float]
    vae_scaling_factor: float
    vae_shift_factor: float
    n_chunks: int
    packed_cpu: dict[str, Any] | None = None
    gpu: dict[str, Any] | None = None
    working_chunk: int | None = None


@dataclass
class CandidateLossResult:
    loss: float | None
    status: str
    error: str
    item_losses: list[dict[str, Any]] = field(default_factory=list)
    used_chunk: int | None = None


def _ensure_noises(
    item: CachedSupport,
    support_index: int,
    timesteps: Sequence[int],
    noise_seed_base: int,
    sigmas: dict[int, float],
    scheduler,
) -> None:
    for timestep in timesteps:
        t = int(timestep)
        if t not in sigmas:
            sigmas[t] = float(sigma_for_timestep(scheduler, t, torch.device("cpu"), torch.float32))
        if t not in item.noises:
            seed = noise_seed(noise_seed_base, support_index, t)
            item.noises[t] = make_noise(tuple(item.z0.shape), seed)


def build_support_cache(
    engine: RetrievalEngine,
    cfg: Phase1Config,
    pairs: list[SupportPair],
    timesteps: Sequence[int] | None = None,
) -> SupportCache:
    if engine.scheduler is None:
        raise RuntimeError("调度器尚未加载")
    if not pairs:
        raise ValueError("Support 为空，无法构建探针缓存")

    wanted = tuple(int(t) for t in (timesteps if timesteps is not None else cfg.timesteps))
    vae = engine.components["vae"]
    scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))
    shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    sigmas: dict[int, float] = {}
    for t in wanted:
        sigmas[t] = float(sigma_for_timestep(engine.scheduler, t, torch.device("cpu"), torch.float32))

    chunk_counts: list[int] = []
    encoded_images: list[torch.Tensor] = []
    for pair in pairs:
        encoded_images.append(engine.encode_support_image(pair))
        _, _, n_chunk = engine.encode_support_text(pair.prompt)
        chunk_counts.append(n_chunk)
    max_chunks = max(chunk_counts)

    items: list[CachedSupport] = []
    time_ids = engine.time_ids()
    for j, pair in enumerate(pairs):
        z0 = encoded_images[j]
        hidden, pooled, _ = engine.encode_support_text(pair.prompt, num_chunks=max_chunks)
        item = CachedSupport(
            pair=pair,
            z0=z0,
            prompt_embeds=hidden,
            pooled_embeds=pooled,
            time_ids=time_ids.clone(),
            noises={},
        )
        _ensure_noises(item, j, wanted, cfg.noise_seed_base, sigmas, engine.scheduler)
        items.append(item)
    return SupportCache(
        items=items,
        timesteps=wanted,
        noise_seed_base=cfg.noise_seed_base,
        sigmas=sigmas,
        vae_scaling_factor=scaling_factor,
        vae_shift_factor=shift_factor,
        n_chunks=max_chunks,
    )


def _stack_eval_batch(cache: SupportCache) -> dict[str, Any]:
    latents_in: list[torch.Tensor] = []
    epsilons: list[torch.Tensor] = []
    timesteps: list[int] = []
    hidden: list[torch.Tensor] = []
    pooled: list[torch.Tensor] = []
    time_ids: list[torch.Tensor] = []
    keys: list[dict[str, Any]] = []

    for item in cache.items:
        z0 = item.z0
        for timestep in cache.timesteps:
            sigma = cache.sigmas[int(timestep)]
            epsilon = item.noises[int(timestep)]
            z_t = z0 + epsilon * sigma
            z_in = z_t / ((sigma ** 2 + 1.0) ** 0.5)
            latents_in.append(z_in)
            epsilons.append(epsilon)
            timesteps.append(int(timestep))
            hidden.append(item.prompt_embeds)
            pooled.append(item.pooled_embeds)
            time_ids.append(item.time_ids)
            keys.append({
                "support_stem": item.pair.stem,
                "timestep": int(timestep),
                "sigma": sigma,
            })

    return {
        "latents_in": torch.cat(latents_in, dim=0),
        "epsilons": torch.cat(epsilons, dim=0),
        "timesteps": torch.tensor(timesteps, dtype=torch.long),
        "prompt_embeds": torch.cat(hidden, dim=0),
        "pooled_embeds": torch.cat(pooled, dim=0),
        "time_ids": torch.cat(time_ids, dim=0),
        "keys": keys,
    }


def _item_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = (pred.float() - target.float()).pow(2)
    return diff.flatten(start_dim=1).mean(dim=1)


def attach_probe_batch(engine: RetrievalEngine, cache: SupportCache, cfg: Phase1Config) -> None:
    """把 K×4 探针张量堆好并常驻 GPU，避免每次 CMA/检索都从 CPU 重算、搬运。"""
    packed = _stack_eval_batch(cache)
    cache.packed_cpu = packed
    cache.working_chunk = None
    try:
        device = engine.device
        dtype = engine.dtype
        cache.gpu = {
            "latents_in": packed["latents_in"].to(device=device, dtype=dtype),
            "epsilons": packed["epsilons"].to(device=device, dtype=torch.float32),
            "timesteps": packed["timesteps"].to(device=device),
            "prompt_embeds": packed["prompt_embeds"].to(device=device, dtype=dtype),
            "pooled_embeds": packed["pooled_embeds"].to(device=device, dtype=dtype),
            "time_ids": packed["time_ids"].to(device=device, dtype=dtype),
            "keys": packed["keys"],
        }
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cache.gpu = None


def _release_gpu_batch(cache: SupportCache) -> None:
    if cache.gpu:
        cache.gpu.clear()
        cache.gpu = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unique_chunks(n_items: int, cfg: Phase1Config, requested: int | None) -> list[int]:
    values: list[int] = []
    if requested is not None:
        values.append(max(int(requested), 1))
    elif cfg.batch_eval:
        values.append(max(int(n_items), 1))
    values.extend(max(int(x), 1) for x in cfg.oom_microbatches)
    values.append(1)
    unique: list[int] = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return unique


def _packed_views(engine: RetrievalEngine, cache: SupportCache) -> tuple[dict[str, Any], bool]:
    if cache.gpu is not None:
        return cache.gpu, True
    packed = cache.packed_cpu if cache.packed_cpu is not None else _stack_eval_batch(cache)
    cache.packed_cpu = packed
    return packed, False


def evaluate_mse(
    engine: RetrievalEngine,
    cache: SupportCache,
    cfg: Phase1Config,
    fill_failed: bool = False,
    chunk_size: int | None = None,
    record_items: bool = True,
) -> CandidateLossResult:
    """同一套 add_noise / scale_model_input 探针。fill_failed=True 时 NaN/OOM 记 failed_loss=1e6。"""
    device = engine.device
    dtype = engine.dtype
    packed, on_gpu = _packed_views(engine, cache)
    n_items = int(packed["latents_in"].shape[0])
    last_error = ""
    last_items: list[dict[str, Any]] = []
    if chunk_size is None and cache.working_chunk is not None:
        chunk_size = int(cache.working_chunk)

    def slice_inputs(start: int, end: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        latents = packed["latents_in"][start:end]
        timesteps = packed["timesteps"][start:end]
        hidden = packed["prompt_embeds"][start:end]
        pooled = packed["pooled_embeds"][start:end]
        time_ids = packed["time_ids"][start:end]
        eps = packed["epsilons"][start:end]
        if on_gpu:
            return latents, timesteps, hidden, pooled, time_ids, eps
        return (
            latents.to(device=device, dtype=dtype),
            timesteps.to(device=device),
            hidden.to(device=device, dtype=dtype),
            pooled.to(device=device, dtype=dtype),
            time_ids.to(device=device, dtype=dtype),
            eps.to(device=device),
        )

    try:
        with torch.inference_mode():
            for step in _unique_chunks(n_items, cfg, chunk_size):
                item_losses: list[dict[str, Any]] = []
                try:
                    values: list[float] = []
                    for start in range(0, n_items, step):
                        end = min(start + step, n_items)
                        latents, timesteps, hidden, pooled, time_ids, eps = slice_inputs(start, end)
                        pred = engine.predict_eps(latents, timesteps, hidden, pooled, time_ids)
                        mses = _item_mse(pred, eps)
                        if not torch.isfinite(mses).all():
                            error = f"NaN/Inf in denoising MSE (microbatch={step})"
                            if fill_failed:
                                return CandidateLossResult(
                                    loss=float(cfg.failed_loss),
                                    status="failed",
                                    error=error,
                                    item_losses=[],
                                    used_chunk=step,
                                )
                            return CandidateLossResult(None, "failed", error, [], step)
                        values.extend(float(v) for v in mses.detach().cpu().tolist())
                    if record_items:
                        for key, value in zip(packed["keys"], values):
                            item_losses.append({**key, "loss": float(value)})
                    mean_loss = float(sum(values) / len(values))
                    if not torch.isfinite(torch.tensor(mean_loss)):
                        error = "mean loss is not finite"
                        if fill_failed:
                            return CandidateLossResult(float(cfg.failed_loss), "failed", error, item_losses, step)
                        return CandidateLossResult(None, "failed", error, item_losses, step)
                    cache.working_chunk = int(step)
                    return CandidateLossResult(mean_loss, "ok", "", item_losses, step)
                except torch.cuda.OutOfMemoryError as exc:
                    last_error = f"CUDA OOM microbatch={step}: {exc}"
                    last_items = item_losses
                    cache.working_chunk = None
                    if on_gpu and step == n_items:
                        _release_gpu_batch(cache)
                        packed, on_gpu = _packed_views(engine, cache)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
        error = last_error or "所有 microbatch 均失败"
        if fill_failed:
            return CandidateLossResult(float(cfg.failed_loss), "failed", error, last_items, 1)
        return CandidateLossResult(None, "failed", error, last_items, 1)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if fill_failed:
            return CandidateLossResult(float(cfg.failed_loss), "failed", error, [], None)
        return CandidateLossResult(None, "failed", error, [], None)


def evaluate_candidate(
    engine: RetrievalEngine,
    cache: SupportCache,
    cfg: Phase1Config,
) -> CandidateLossResult:
    return evaluate_mse(engine, cache, cfg, fill_failed=False)
