#!/root/miniconda3/envs/flux-moe/bin/python
# -*- coding: utf-8 -*-
"""
B6 G0/G1/G2 校准闸门。

G0  开发折 19 次单模 MSE，过关：gap >= 0.01
G1  同一折 Top-M CMA，过关：mse(w) < mse(0) 且 <= mse(Top-1)
G2  其余开发折各跑一遍同一套超参
任一门不过：停止，不冻结、不上 20 折。

解释器:
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_calibrate.py --dry-run
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_calibrate.py --yes
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_calibrate.py --gate-fold RescueVessels --yes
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

from b6_phase1.artifacts import confirm, ensure_dir, say, write_json  # noqa: E402
from b6_phase1.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from b6_phase1.pipeline import freeze_config_copy, run_folds  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B6 G0/G1/G2 开发折校准闸门")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML 配置路径")
    parser.add_argument("--gate-fold", type=str, default="", help="G0/G1 开发折，默认 config.development.gate_fold")
    parser.add_argument("--device", type=str, default=None, help="物理 GPU，如 cuda:0")
    parser.add_argument("--output-root", type=Path, default=None, help="覆盖 paths.output_root")
    parser.add_argument("--dry-run", action="store_true", help="只校验数据与映射")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认")
    parser.add_argument("--skip-g2", action="store_true", help="G0/G1 过关后不跑其余开发折")
    parser.add_argument("--force", action="store_true", help="覆盖校准目录中已完成的折")
    parser.add_argument("--no-resume", action="store_true", help="不跳过已完成折")
    return parser.parse_args()


def _status_of(bundle: dict) -> tuple[bool, bool, str]:
    retrieve = bundle.get("retrieve") or {}
    weights = bundle.get("weights") or {}
    g0 = bool(bundle.get("g0_pass", retrieve.get("g0_pass")))
    g1 = bool(bundle.get("g1_pass", weights.get("status") == "adapt_complete"))
    status = str(weights.get("status") or retrieve.get("status") or "unknown")
    return g0, g1, status


def main() -> int:
    args = parse_args()
    overrides: dict = {}
    if args.device:
        overrides["device"] = args.device
    if args.output_root:
        overrides["output_root"] = args.output_root
    cfg = load_config(args.config, overrides=overrides)

    gate_fold = (args.gate_fold or cfg.gate_fold).strip()
    if gate_fold not in cfg.development_folds:
        say(f"⚠️  {gate_fold} 不在开发折列表 {list(cfg.development_folds)} 中，仍按指定折做 G0/G1")
    g2_folds = [name for name in cfg.development_folds if name != gate_fold]

    say("╔══════════════════════════════════════════════════════════════╗")
    say("║  🔬  B6 校准闸门  G0 检索 → G1 组合 → G2 开发折               ║")
    say("╚══════════════════════════════════════════════════════════════╝")
    say(f"📌  adapt_version = {cfg.adapt_version}")
    say(f"📌  G0/G1 折     = {gate_fold}")
    say(f"📌  G2 其余折    = {', '.join(g2_folds) or '无'}")
    say(f"📌  允许检索失败 = {list(cfg.allowed_retrieve_fail)}")
    say(f"📌  写出目录     = {cfg.calibrate_root}")
    say(f"🖥️  CUDA         = {CUDA_VISIBLE_NOTE} | cuda:{CUDA_LOCAL_INDEX}")
    say(f"⛔  任一门不过关则停止，不冻结 {cfg.adapt_version}，不上 20 折")

    if not confirm(f"确认在 {gate_fold} 上跑 G0/G1？", yes=args.yes):
        say("⏹️  用户取消")
        return 0

    calibrate_root = ensure_dir(cfg.calibrate_root)
    report: dict = {
        "adapt_version": cfg.adapt_version,
        "gate_fold": gate_fold,
        "g2_folds": g2_folds,
        "g0_pass": False,
        "g1_pass": False,
        "g2_pass": False,
        "frozen": False,
        "reason": "",
        "folds": {},
    }

    try:
        g01 = run_folds(
            cfg,
            [gate_fold],
            root=calibrate_root,
            resume=not args.no_resume,
            force=args.force,
            dry_run=args.dry_run,
            cuda_note=CUDA_VISIBLE_NOTE,
            logger_name="b6.calibrate",
            log_name="calibrate.log",
            compose_if_retrieve_weak=False,
        )
    except KeyboardInterrupt:
        say("\n⏹️  校准被中断")
        return 130

    if g01.get("dry_run"):
        say("🧪 dry-run 结束（未执行 G0/G1 真算）")
        return 0

    gate_bundle = (g01.get("results") or {}).get(gate_fold) or {}
    g0_pass, g1_pass, status = _status_of(gate_bundle)
    report["folds"][gate_fold] = {
        "g0_pass": g0_pass,
        "g1_pass": g1_pass,
        "status": status,
        "gap": (gate_bundle.get("retrieve") or {}).get("gap"),
        "mse": (gate_bundle.get("weights") or {}).get("mse"),
        "top_m": (gate_bundle.get("retrieve") or {}).get("top_m"),
        "preregistered_hit": (gate_bundle.get("retrieve") or {}).get("preregistered_hit"),
    }
    report["g0_pass"] = g0_pass
    report["g1_pass"] = g1_pass

    if not g0_pass:
        report["reason"] = f"G0 未过关：{gate_fold} 最优单模相对底模 gap < {cfg.g0_gap_threshold}"
        say(f"🛑 {report['reason']}")
        say("   专家库对该目标船不可分，不要改回 19 维 L1。")
        write_json(calibrate_root / "gate_report.json", report)
        return 2
    if not g1_pass:
        report["reason"] = f"G1 未过关：{gate_fold} mse(w) 未同时优于 mse(0) 与 mse(Top-1)"
        say(f"🛑 {report['reason']}")
        say("   入选专家调比搬不动这条去噪损失，停止。")
        write_json(calibrate_root / "gate_report.json", report)
        return 3

    say(f"✅ G0/G1 过关：{gate_fold}")
    if args.skip_g2:
        report["reason"] = "G0/G1 过关，按 --skip-g2 跳过 G2"
        freeze_config_copy(cfg, calibrate_root)
        report["frozen"] = True
        write_json(calibrate_root / "gate_report.json", report)
        return 0

    if g2_folds:
        say(f"🧪 G2 开始：{', '.join(g2_folds)}")
        g2 = run_folds(
            cfg,
            g2_folds,
            root=calibrate_root,
            resume=not args.no_resume,
            force=args.force,
            dry_run=False,
            cuda_note=CUDA_VISIBLE_NOTE,
            logger_name="b6.calibrate.g2",
            log_name="calibrate_g2.log",
            compose_if_retrieve_weak=True,
        )
        g2_ok = True
        for name, bundle in (g2.get("results") or {}).items():
            g0_i, g1_i, st = _status_of(bundle)
            report["folds"][name] = {
                "g0_pass": g0_i,
                "g1_pass": g1_i,
                "status": st,
                "gap": (bundle.get("retrieve") or {}).get("gap"),
                "mse": (bundle.get("weights") or {}).get("mse"),
                "top_m": (bundle.get("retrieve") or {}).get("top_m"),
                "preregistered_hit": (bundle.get("retrieve") or {}).get("preregistered_hit"),
            }
            allowed_fail = name in cfg.allowed_retrieve_fail
            if not (g0_i and g1_i) and not allowed_fail:
                g2_ok = False
                say(f"❌ G2 折 {name} 未过关（不允许失败）")
            elif not (g0_i and g1_i) and allowed_fail:
                say(f"🟡 G2 折 {name} 未过关，但协议允许检索失败")
            else:
                say(f"✅ G2 折 {name} 过关")
        report["g2_pass"] = g2_ok
        if not g2_ok:
            report["reason"] = f"G2 存在不允许失败的折未过关，不把 {cfg.adapt_version} 标为已冻结主实验"
            say(f"🛑 {report['reason']}")
            write_json(calibrate_root / "gate_report.json", report)
            return 4
    else:
        report["g2_pass"] = True

    digest = freeze_config_copy(cfg, cfg.adapt_root)
    freeze_config_copy(cfg, calibrate_root)
    report["frozen"] = True
    report["config_sha256"] = digest
    report["reason"] = f"G0/G1/G2 过关，已冻结 adapt_{cfg.adapt_version}/config.yaml"
    write_json(calibrate_root / "gate_report.json", report)
    say("🎉 校准完成。之后请运行 src/Phase-1/run_phase1.py 铺 20 折。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
