#!/root/miniconda3/envs/flux-moe/bin/python
# -*- coding: utf-8 -*-
"""
B6 阶段一：20 折 Retrieve-then-Compose。

只在 Support 上做 19 次单模检索 + M 维 CMA，写出 weights.json。
不读取 Test Prompt 正文，不解码 Ground Truth，不出图。

解释器:
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --dry-run
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --yes
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --folds PassengerFerry,RescueVessels
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PHASE1_DIR = Path(__file__).resolve().parent
if str(PHASE1_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_DIR))

from b6_phase1.cuda_setup import setup_cuda_visibility  # noqa: E402

CUDA_LOCAL_INDEX, CUDA_VISIBLE_NOTE = setup_cuda_visibility()

from b6_phase1.artifacts import confirm, say, write_json  # noqa: E402
from b6_phase1.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from b6_phase1.pipeline import judge_pilot, run_folds  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B6 阶段一：20 折检索 Top-M + CMA 调混合比（写 weights.json）",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML 配置路径")
    parser.add_argument("--folds", type=str, default="", help="逗号分隔的目标类别；默认全部 20 折")
    parser.add_argument(
        "--pilot3",
        action="store_true",
        help="只跑 3 折小范围（PassengerFerry, RescueVessels, Dredgers），结果写入 adapt_v003_pilot3",
    )
    parser.add_argument("--device", type=str, default=None, help="物理 GPU，如 cuda:0；脚本会屏蔽算力不足的旧卡")
    parser.add_argument("--output-root", type=Path, default=None, help="覆盖 paths.output_root")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="本次运行结果目录。绝对路径直接使用；相对名放在 output_root 下",
    )
    parser.add_argument("--dry-run", action="store_true", help="只校验数据与 LoRA 映射，不加载底模")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认")
    parser.add_argument("--force", action="store_true", help="覆盖已完成的折")
    parser.add_argument("--no-resume", action="store_true", help="不跳过已有 adapt_complete/fallback_b4 的折")
    return parser.parse_args()


def banner(cfg, folds: list[str] | None) -> None:
    say("╔══════════════════════════════════════════════════════════════╗")
    say("║  🚢  B6 阶段一  ShipLoraHub  Retrieve-then-Compose           ║")
    say("╚══════════════════════════════════════════════════════════════╝")
    say(f"📌  protocol        = {cfg.protocol}")
    say(f"📌  adapt_version   = {cfg.adapt_version}（检索 s 与组合 w 拆开，禁止改回 19 维 L1）")
    say(f"📌  M / 时间步      = {cfg.M} / t{len(cfg.timesteps)}_even {cfg.timesteps[0]}→{cfg.timesteps[-1]}")
    say(f"📌  CMA             = popsize={cfg.popsize} × n_gen={cfg.n_gen} = budget {cfg.budget}")
    say(f"📌  检索 MSE        = t{len(cfg.timesteps)} + s={cfg.retrieve_scale}（只用于少样本打分）")
    say(f"📌  CMA 组合        = 基准scale=1  初值冠军1.0/其余0.5  box={list(cfg.box)}  σ0={cfg.sigma0}")
    say(f"📌  G1 Top-1 / 等权 = {cfg.top1_scale} / {cfg.equal_weight}  | fallback B4 {cfg.b4_reference_scale}")
    say(f"📌  输出目录        = {cfg.adapt_root}")
    say(f"🖥️  CUDA 可见性     = {CUDA_VISIBLE_NOTE} | 进程内 cuda:{CUDA_LOCAL_INDEX}")
    planned = "全部 20 折" if not folds else ", ".join(folds)
    say(f"📋  本轮 Fold       = {planned}")
    say("🚫  阶段一不读 Test Prompt 正文，不解码 GT，不算 CLIP/FID")


def main() -> int:
    args = parse_args()
    overrides: dict = {}
    if args.device:
        overrides["device"] = args.device
    if args.output_root:
        overrides["output_root"] = args.output_root

    cfg = load_config(args.config, overrides=overrides)
    if args.pilot3 and not args.output_dir:
        cfg.run_output_dir = cfg.output_root / cfg.pilot_output_dirname
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = cfg.output_root / output_dir
        cfg.run_output_dir = output_dir

    folds = [name.strip() for name in args.folds.split(",") if name.strip()] or None
    if args.pilot3:
        folds = list(cfg.pilot_folds)
    banner(cfg, folds)
    if args.pilot3:
        say(f"🧪 3 折小范围 | 船型 {', '.join(folds or [])} | 目录 {cfg.adapt_root}")
        say(f"   过关后再把 20 折写入 adapt_{cfg.adapt_version}，本目录只作试点")
    if not confirm("确认开始阶段一检索 + CMA？", yes=args.yes):
        say("⏹️  用户取消")
        return 0

    try:
        result = run_folds(
            cfg,
            folds,
            root=cfg.adapt_root,
            resume=not args.no_resume,
            force=args.force,
            dry_run=args.dry_run,
            cuda_note=CUDA_VISIBLE_NOTE,
            logger_name="b6.phase1",
            log_name="phase1.log",
        )
    except KeyboardInterrupt:
        say("\n⏹️  阶段一被中断；已完成折可 -- 续跑，未完成折会整折重来")
        return 130
    except Exception as exc:
        say(f"❌ 阶段一失败: {type(exc).__name__}: {exc}")
        raise

    if result.get("dry_run"):
        say("🧪 dry-run 结束")
        return 0

    outcomes = result.get("results") or {}
    complete = sum(1 for v in outcomes.values() if (v.get("weights") or {}).get("status") == "adapt_complete")
    fallback = sum(1 for v in outcomes.values() if (v.get("weights") or {}).get("status") == "fallback_b4")
    say(f"\n🎉 阶段一结束 | adapt_complete={complete} | fallback_b4={fallback} | 目录 {cfg.adapt_root}")
    if args.pilot3:
        verdict = judge_pilot(cfg, outcomes)
        write_json(cfg.adapt_root / "pilot_report.json", verdict)
        flag = "🟢" if verdict["promote"] else "🔴"
        say(f"{flag} 3 折判定：{verdict['reason']}")
        return 0 if verdict["promote"] else 2
    say("📎 阶段二只读 fold_*/weights.json + weights.sha256，禁止重搜 w")
    return 0


if __name__ == "__main__":
    sys.exit(main())
