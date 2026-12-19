from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from .config import Phase1Config
from .data import SupportPair
from .engine import RetrievalEngine, sigma_for_timestep
from .schemes import noise_seed


@dataclass
class CachedSupport:
    pair: SupportPair
    z0: torch.Tensor                  # CPU fp32 [1, 4, H, W]
    prompt_embeds: torch.Tensor       # CPU [1, seq, dim]
    pooled_embeds: torch.Tensor       # CPU [1, dim]
    time_ids: torch.Tensor            # CPU [1, 6]
    noises: dict[int, torch.Tensor]   # t -> CPU fp32 [1, 4, H, W]


@dataclass
class SupportCache:
    items: list[CachedSupport]
    timesteps: tuple[int, ...]
    noise_seed_base: int
    sigmas: dict[int, float]
    vae_scaling_factor: float
    vae_shift_factor: float
    n_chunks: int


def make_noise(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=generator, dtype=torch.float32)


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


@dataclass
class CandidateLossResult:
    loss: float | None
    status: str
    error: str
    item_losses: list[dict[str, Any]] = field(default_factory=list)


def evaluate_candidate(
    engine: RetrievalEngine,
    cache: SupportCache,
    batch_eval: bool = True,
    chunk_size: int = 8,
) -> CandidateLossResult:
    device = engine.device
    dtype = engine.dtype
    item_losses: list[dict[str, Any]] = []

    try:
        with torch.inference_mode():
            if batch_eval:
                try:
                    packed = _stack_eval_batch(cache)
                    n_items = packed["latents_in"].shape[0]
                    step = max(int(chunk_size), 1)
                    values: list[float] = []
                    for start in range(0, n_items, step):
                        end = min(start + step, n_items)
                        pred = engine.predict_eps(
                            packed["latents_in"][start:end].to(device=device, dtype=dtype),
                            packed["timesteps"][start:end].to(device=device),
                            packed["prompt_embeds"][start:end].to(device=device, dtype=dtype),
                            packed["pooled_embeds"][start:end].to(device=device, dtype=dtype),
                            packed["time_ids"][start:end].to(device=device, dtype=dtype),
                        )
                        mses = _item_mse(pred, packed["epsilons"][start:end].to(device=device))
                        if not torch.isfinite(mses).all():
                            return CandidateLossResult(
                                loss=None,
                                status="failed",
                                error="NaN/Inf in batched denoising MSE",
                                item_losses=[],
                            )
                        values.extend(float(v) for v in mses.detach().cpu().tolist())
                    for key, value in zip(packed["keys"], values):
                        item_losses.append({**key, "loss": float(value)})
                    mean_loss = float(sum(row["loss"] for row in item_losses) / len(item_losses))
                    if not torch.isfinite(torch.tensor(mean_loss)):
                        return CandidateLossResult(None, "failed", "mean loss is not finite", item_losses)
                    return CandidateLossResult(mean_loss, "ok", "", item_losses)
                except torch.cuda.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    item_losses = []
                    batch_eval = False

            if not batch_eval:
                for item in cache.items:
                    z0 = item.z0
                    hidden = item.prompt_embeds.to(device=device, dtype=dtype)
                    pooled = item.pooled_embeds.to(device=device, dtype=dtype)
                    time_ids = item.time_ids.to(device=device, dtype=dtype)
                    for timestep in cache.timesteps:
                        sigma = cache.sigmas[int(timestep)]
                        epsilon = item.noises[int(timestep)]
                        z_t = z0 + epsilon * sigma
                        z_in = (z_t / ((sigma ** 2 + 1.0) ** 0.5)).to(device=device, dtype=dtype)
                        t_tensor = torch.tensor([int(timestep)], device=device, dtype=torch.long)
                        pred = engine.predict_eps(z_in, t_tensor, hidden, pooled, time_ids)
                        mse = _item_mse(pred, epsilon.to(device=device))
                        value = float(mse.item())
                        if not torch.isfinite(mse).all():
                            return CandidateLossResult(
                                loss=None,
                                status="failed",
                                error=f"NaN/Inf at support={item.pair.stem} t={timestep}",
                                item_losses=item_losses,
                            )
                        item_losses.append({
                            "support_stem": item.pair.stem,
                            "timestep": int(timestep),
                            "sigma": sigma,
                            "loss": value,
                        })
        mean_loss = float(sum(row["loss"] for row in item_losses) / len(item_losses))
        if not torch.isfinite(torch.tensor(mean_loss)):
            return CandidateLossResult(None, "failed", "mean loss is not finite", item_losses)
        return CandidateLossResult(mean_loss, "ok", "", item_losses)
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return CandidateLossResult(None, "failed", f"CUDA OOM: {exc}", item_losses)
    except Exception as exc:  # 单个候选失败不得中断整折
        return CandidateLossResult(None, "failed", f"{type(exc).__name__}: {exc}", item_losses)
