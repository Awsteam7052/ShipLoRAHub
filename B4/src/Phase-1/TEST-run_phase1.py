#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B4 阶段一：LoRA Retrieval 候选检索与选择冻结。

只计算 Support 集上的确定性去噪损失并写出 selection.json。
不读取 Test Prompt 内容做选择，不进行阶段二推理。

20 个 LoRA 常驻显存并默认 disable；每个候选单独 enable 打分。
留一目标 LoRA 始终关闭。B4 不能把其余 19 个同时打开。

运行（本机 flux-moe 环境）:
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --dry-run
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --folds Dredgers,Tugboats
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --sensitivity --dry-run
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --sensitivity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PHASE1_DIR = Path(__file__).resolve().parent
if str(PHASE1_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_DIR))

from b4_phase1.cuda_setup import setup_cuda_visibility  # noqa: E402

CUDA_LOCAL_INDEX, CUDA_VISIBLE_NOTE = setup_cuda_visibility()

from b4_phase1.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from b4_phase1.retrieve import run_phase1  # noqa: E402
from b4_phase1.sensitivity import run_sensitivity  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B4 阶段一 LoRA 检索（确定性去噪损失）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML 配置路径")
    parser.add_argument("--selection-version", type=str, default=None, help="覆盖 selection_version，如 v001")
    parser.add_argument("--folds", type=str, default="", help="逗号分隔的目标类别；默认全部 20 折")
    parser.add_argument("--device", type=str, default=None, help="物理 GPU，如 cuda:0 / cuda:1；脚本会屏蔽算力不足的旧卡")
    parser.add_argument("--dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--vae-dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--output-root", type=Path, default=None, help="结果根目录，默认 config.yaml 中的 output_root")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="本次运行结果目录。绝对路径直接使用；相对名放在 output_root 下，例如 sensitivity_t4-10_s05-10",
    )
    parser.add_argument("--dry-run", action="store_true", help="只校验数据与 LoRA 映射，不加载底模")
    parser.add_argument("--force", action="store_true", help="覆盖已完成的 Fold")
    parser.add_argument("--no-resume", action="store_true", help="不跳过已有 selection_complete 的折")
    parser.add_argument("--sensitivity", action="store_true", help="跑时间步×scale 网格，不覆盖正式 selection")
    parser.add_argument(
        "--timestep-counts",
        type=str,
        default="",
        help="敏感性时间步数量，如 4,6,8,10",
    )
    parser.add_argument(
        "--lora-scales",
        type=str,
        default="",
        help="敏感性 LoRA scale，如 0.5,0.6,0.7,0.8,0.9,1.0",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    overrides = {}
    if args.selection_version:
        overrides["selection_version"] = args.selection_version
    if args.device:
        overrides["device"] = args.device
    if args.dtype:
        overrides["dtype"] = args.dtype
    if args.vae_dtype:
        overrides["vae_dtype"] = args.vae_dtype
    if args.output_root:
        overrides["output_root"] = args.output_root

    cfg = load_config(args.config, overrides=overrides)
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = cfg.output_root / output_dir
        cfg.run_output_dir = output_dir
    if args.timestep_counts:
        counts = tuple(int(x) for x in args.timestep_counts.split(",") if x.strip())
        from b4_phase1.schemes import build_timestep_schemes, union_timesteps
        schemes = build_timestep_schemes(counts)
        schemes["main"] = cfg.timesteps
        cfg.timestep_schemes = schemes
        cfg.sensitivity_union_timesteps = union_timesteps(schemes)
    if args.lora_scales:
        cfg.sensitivity_lora_scales = tuple(float(x) for x in args.lora_scales.split(",") if x.strip())
    folds = [name.strip() for name in args.folds.split(",") if name.strip()] or None
    print(f"🖥️  CUDA 可见性: {CUDA_VISIBLE_NOTE} | 进程内设备 cuda:{CUDA_LOCAL_INDEX}")
    try:
        if args.sensitivity:
            return run_sensitivity(
                cfg,
                folds=folds,
                cuda_note=CUDA_VISIBLE_NOTE,
                dry_run=args.dry_run,
            )
        rc = run_phase1(
            cfg,
            folds=folds,
            resume=not args.no_resume,
            force=args.force,
            dry_run=args.dry_run,
            cuda_note=CUDA_VISIBLE_NOTE,
        )
        if rc == 0 and not args.dry_run:
            try:
                from TEST_timing_report import generate_timing_report

                report_path = generate_timing_report(cfg.selection_root, folds=folds)
                print(f"📝 耗时统计报告已生成: {report_path}")
            except Exception as report_exc:
                print(f"⚠️  耗时报告生成失败（不影响阶段一结果）: {type(report_exc).__name__}: {report_exc}")
        return rc
    except KeyboardInterrupt:
        print("\n⏹️  阶段一被中断")
        return 130
    except Exception as exc:
        print(f"❌ 阶段一失败: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    sys.exit(main())
