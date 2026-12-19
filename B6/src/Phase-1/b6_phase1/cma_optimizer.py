from __future__ import annotations

import time
import warnings
from typing import Any, Callable

import numpy as np

from .artifacts import format_loss, say
from .config import Phase1Config
from .data import LoRAExpert
from .engine import RetrievalEngine
from .lora_compose import (
    compose_disabled,
    compose_selected,
    compose_top1,
    mix_init_weights,
)
from .noise import clip_box, cma_seed
from .objective import SupportCache, evaluate_mse


def _cma_sigma(optimizer: Any) -> float | None:
    try:
        es = getattr(optimizer, "es", None)
        if es is None:
            return None
        sigma = getattr(es, "sigma", None)
        if sigma is None:
            return None
        return float(sigma)
    except Exception:
        return None


def _build_optimizer(x0: list[float], cfg: Phase1Config, seed: int):
    try:
        import nevergrad as ng
        from nevergrad.optimization.optimizerlib import ParametrizedCMA
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("未安装 nevergrad，无法按协议调用 provide_recommendation()") from exc

    array = ng.p.Array(init=np.asarray(x0, dtype=np.float64))
    array.set_bounds(float(cfg.box[0]), float(cfg.box[1]))
    array.random_state.seed(int(seed))
    factory = ParametrizedCMA(
        scale=float(cfg.sigma0),
        popsize=int(cfg.popsize),
        inopts={"seed": int(seed), "verbose": -9},
    )
    optimizer = factory(array, budget=int(cfg.budget), num_workers=int(cfg.num_workers))
    try:
        optimizer.suggest(*x0)
    except Exception:
        pass
    return optimizer


def _pad_names(selected: list[LoRAExpert]) -> tuple[str, str, str]:
    names = [e.class_name for e in selected]
    while len(names) < 3:
        names.append("")
    return names[0], names[1], names[2]


def evaluate_point(
    engine: RetrievalEngine,
    cache: SupportCache,
    cfg: Phase1Config,
    selected: list[LoRAExpert],
    weights: list[float] | None,
    mode: str,
    keep_adapters: bool = False,
) -> tuple[float, str, str, float]:
    started = time.time()
    try:
        if mode == "zero" or weights is None:
            compose_disabled(engine)
        elif mode == "top1":
            compose_top1(engine, selected[0], cfg.top1_scale)
        else:
            compose_selected(engine, selected, weights, cfg.box)
        result = evaluate_mse(engine, cache, cfg, fill_failed=True, record_items=False)
        loss = float(result.loss if result.loss is not None else cfg.failed_loss)
        return loss, result.status, result.error, time.time() - started
    finally:
        if not keep_adapters:
            compose_disabled(engine)


def _lookup_known_mse(trace: list[dict[str, Any]], weights: list[float], m: int, atol: float = 1e-8) -> float | None:
    for row in reversed(trace):
        try:
            known = [float(row[f"w_{i}"]) for i in range(m)]
        except (KeyError, TypeError, ValueError):
            continue
        if all(abs(a - b) <= atol for a, b in zip(known, weights)):
            mse = row.get("mse")
            if mse is not None and row.get("status") in {"ok", "control_zero", None, ""}:
                return float(mse)
            if mse is not None and row.get("status") == "failed":
                return float(mse)
    return None


def run_cma(
    cfg: Phase1Config,
    engine: RetrievalEngine,
    cache: SupportCache,
    target: LoRAExpert,
    selected: list[LoRAExpert],
    mse_at_zero: float,
    mse_top1: float | None,
    on_snapshot: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    m = len(selected)
    if m < 1:
        raise RuntimeError("没有入选专家，无法启动 CMA")
    seed = cma_seed(cfg.cma_seed_base, target.class_id)
    x0 = mix_init_weights(m, cfg.mix_total_scale, cfg.mix_mode)
    x0 = clip_box(x0, cfg.box[0], cfg.box[1])
    box = cfg.box
    started = time.time()
    peak_start = engine.peak_vram_gb()

    say(
        f"🎛️  CMA 初值 {cfg.mix_mode}  基准scale={cfg.mix_total_scale:g}  "
        f"w={['%.4f' % v for v in x0]}  Σ={sum(x0):.4f}  box={list(box)}  σ0={cfg.sigma0}"
    )
    say(f"⚖️  对照 mse(equal) | w_m={cfg.equal_weight:g} × {m}")
    mse_equal, equal_status, equal_error, _ = evaluate_point(
        engine, cache, cfg, selected, [float(cfg.equal_weight)] * m, "compose",
    )
    if equal_status != "ok":
        say(f"⚠️  mse(equal) 失败，记 {format_loss(mse_equal)} | {equal_error}")
    else:
        say(f"   mse(equal) = {format_loss(mse_equal)}")

    trace: list[dict[str, Any]] = []
    zero_row: dict[str, Any] = {
        "eval_id": 0,
        "generation": 0,
        "mse": mse_at_zero,
        "best_mse_so_far": mse_at_zero,
        "sigma": cfg.sigma0,
        "peak_vram_gb": round(engine.peak_vram_gb(), 4),
        "eval_time_sec": 0.0,
        "status": "control_zero",
        "error": "",
    }
    for i in range(m):
        zero_row[f"w_{i}"] = 0.0
    trace.append(zero_row)

    say(
        f"🧬 启动 CMA-ES  M={m}  x0={x0}  σ0={cfg.sigma0}  "
        f"popsize={cfg.popsize}  n_gen={cfg.n_gen}  seed={seed}"
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*Bounds are .* sigma away.*")
        optimizer = _build_optimizer(x0, cfg, seed)

    best_seen_mse = float("inf")
    best_seen_w = list(x0)
    rec_by_gen: dict[int, dict[str, Any]] = {}
    n_eval = 0
    snapshots = {int(g) for g in cfg.snapshot_gens}

    while n_eval < int(cfg.budget):
        candidate = optimizer.ask()
        raw = np.asarray(candidate.value, dtype=np.float64).reshape(-1)
        weights = clip_box(raw.tolist(), box[0], box[1])
        mse, status, error, elapsed = evaluate_point(
            engine, cache, cfg, selected, weights, "compose", keep_adapters=True,
        )
        optimizer.tell(candidate, float(mse))
        n_eval += 1
        generation = (n_eval - 1) // int(cfg.popsize) + 1
        if mse < best_seen_mse:
            best_seen_mse = float(mse)
            best_seen_w = list(weights)
        sigma = _cma_sigma(optimizer)
        row: dict[str, Any] = {
            "eval_id": n_eval,
            "generation": generation,
            "mse": mse,
            "best_mse_so_far": best_seen_mse,
            "sigma": "" if sigma is None else round(float(sigma), 8),
            "peak_vram_gb": round(engine.peak_vram_gb(), 4),
            "eval_time_sec": round(elapsed, 4),
            "status": status,
            "error": error,
        }
        for i, value in enumerate(weights):
            row[f"w_{i}"] = float(value)
        trace.append(row)

        if n_eval % int(cfg.popsize) == 0:
            rec = optimizer.provide_recommendation()
            rec_w = clip_box(np.asarray(rec.value, dtype=np.float64).reshape(-1).tolist(), box[0], box[1])
            need_eval = generation in snapshots or generation == int(cfg.n_gen)
            rec_mse = _lookup_known_mse(trace, rec_w, m)
            rec_status, rec_error = "reused", ""
            if need_eval and rec_mse is None:
                rec_mse, rec_status, rec_error, _ = evaluate_point(
                    engine, cache, cfg, selected, rec_w, "compose", keep_adapters=True,
                )
            if rec_mse is None:
                rec_mse = float(best_seen_mse)
                rec_status, rec_error = "best_seen_proxy", ""
            rec_by_gen[generation] = {
                "n_gen": generation,
                "n_eval": n_eval,
                "w": rec_w,
                "mse_rec": rec_mse,
                "mse_best_seen": best_seen_mse,
                "best_seen_w": list(best_seen_w),
                "sigma": _cma_sigma(optimizer),
                "status": rec_status,
                "error": rec_error,
            }
            flag = "🌟" if rec_mse <= best_seen_mse + 1e-12 else "📉"
            say(
                f"{flag} CMA gen {generation:>2}/{cfg.n_gen} | eval {n_eval}/{cfg.budget} | "
                f"rec={format_loss(rec_mse)} | best_seen={format_loss(best_seen_mse)} | "
                f"σ={format_loss(rec_by_gen[generation]['sigma'])}"
            )
            if generation in snapshots and on_snapshot is not None:
                on_snapshot(generation, rec_by_gen[generation])

    recommendation = optimizer.provide_recommendation()
    rec_w = clip_box(np.asarray(recommendation.value, dtype=np.float64).reshape(-1).tolist(), box[0], box[1])
    rec_mse = _lookup_known_mse(trace, rec_w, m)
    rec_status, rec_error = "reused", ""
    if rec_mse is None:
        rec_mse, rec_status, rec_error, _ = evaluate_point(
            engine, cache, cfg, selected, rec_w, "compose", keep_adapters=True,
        )
    compose_disabled(engine)
    cma_time = time.time() - started
    peak = max(engine.peak_vram_gb(), peak_start)

    top1_ok = mse_top1 is not None
    g1_vs_zero = rec_mse < float(mse_at_zero)
    g1_vs_top1 = top1_ok and rec_mse <= float(mse_top1) + float(cfg.g1_mse_atol)
    g1_pass = bool(g1_vs_zero and g1_vs_top1)
    status = "adapt_complete" if g1_pass else "fallback_b4"

    top1, top2, top3 = _pad_names(selected)
    top1_w = rec_w[0] if rec_w else ""
    top2_w = rec_w[1] if len(rec_w) > 1 else ""
    top3_w = rec_w[2] if len(rec_w) > 2 else ""

    snapshots_rows: list[dict[str, Any]] = []
    for gen in cfg.snapshot_gens:
        info = rec_by_gen.get(int(gen), rec_by_gen.get(max(rec_by_gen or [0]), {}))
        w_snap = list(info.get("w") or rec_w)
        snapshots_rows.append({
            "fold_id": target.class_name,
            "n_gen": int(gen),
            "n_eval": int(info.get("n_eval") or min(int(gen) * cfg.popsize, n_eval)),
            "M": m,
            "mse_rec": info.get("mse_rec", rec_mse),
            "mse_best_seen": info.get("mse_best_seen", best_seen_mse),
            "mse_at_zero": mse_at_zero,
            "mse_top1": mse_top1,
            "mse_equal": mse_equal,
            "sigma": info.get("sigma"),
            "top1": top1,
            "top1_w": w_snap[0] if w_snap else "",
            "top2": top2,
            "top2_w": w_snap[1] if len(w_snap) > 1 else "",
            "top3": top3,
            "top3_w": w_snap[2] if len(w_snap) > 2 else "",
            "adaptation_time_sec": round(cma_time, 4),
            "adapt_peak_vram_gb": round(peak, 4),
        })

    gate = "🟢" if g1_pass else "🔴"
    say(
        f"{gate} G1 {status} | mse(w)={format_loss(rec_mse)} | "
        f"mse(0)={format_loss(mse_at_zero)} | mse(Top-1)={format_loss(mse_top1)} | "
        f"w={['%.4f' % v for v in rec_w]}"
    )
    return {
        "status": status,
        "g1_pass": g1_pass,
        "w": rec_w,
        "mse": rec_mse,
        "mse_status": rec_status,
        "mse_error": rec_error,
        "best_seen_w": best_seen_w,
        "best_seen_mse": best_seen_mse,
        "mse_equal": mse_equal,
        "n_eval": n_eval,
        "cma_seed": seed,
        "cma_time_sec": cma_time,
        "peak_vram_gb": peak,
        "trace": trace,
        "snapshots": snapshots_rows,
        "rec_by_gen": rec_by_gen,
        "x0": x0,
        "top1": top1,
        "top2": top2,
        "top3": top3,
        "top1_w": top1_w,
        "top2_w": top2_w,
        "top3_w": top3_w,
        "g1_vs_zero": g1_vs_zero,
        "g1_vs_top1": g1_vs_top1,
    }
