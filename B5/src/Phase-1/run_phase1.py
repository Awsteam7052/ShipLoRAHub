#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B5 阶段一：5-shot LoRA 梯度微调（Few-shot FT Baseline）。

每折在 SDXL 底模上随机初始化一条新 UNet LoRA，用该类 5 对 Support 图文
以 1e-4 学习率训练 150 个 AdamW step，导出 Kohya SDXL 权重。
不加载专家库，不使用 Test Prompt / Ground Truth 做训练或选 checkpoint。

运行（本机 flux-moe 环境）:
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --dry-run --yes
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --yes
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-1/run_phase1.py --folds Dredgers --yes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PHASE1_DIR = Path(__file__).resolve().parent
if str(PHASE1_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_DIR))

from b5_phase1.cuda_setup import setup_cuda_visibility  # noqa: E402

CUDA_LOCAL_INDEX, CUDA_VISIBLE_NOTE = setup_cuda_visibility()

from b5_phase1.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from b5_phase1.trainer import run_phase1  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="⚓ B5 阶段一：5-shot SDXL LoRA 微调（不加载专家库）",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML 配置路径")
    parser.add_argument("--train-version", type=str, default=None, help="覆盖 train_version，如 v001")
    parser.add_argument("--folds", type=str, default="", help="逗号分隔的目标类别；默认全部 20 折")
    parser.add_argument("--device", type=str, default=None, help="物理 GPU，如 cuda:0；脚本会屏蔽算力不足的旧卡")
    parser.add_argument("--dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--vae-dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--output-root", type=Path, default=None, help="结果根目录")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="本次运行结果目录。绝对路径直接使用；相对名放在 output_root 下",
    )
    parser.add_argument("--dry-run", action="store_true", help="只校验数据与配置，不加载底模、不训练")
    parser.add_argument("--force", action="store_true", help="覆盖已完成的 Fold")
    parser.add_argument("--no-resume", action="store_true", help="不跳过已有 train_complete 的折")
    parser.add_argument("--yes", "-y", action="store_true", help="跳过交互确认，适合批处理")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    overrides: dict = {}
    if args.train_version:
        overrides["train_version"] = args.train_version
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

    folds = [name.strip() for name in args.folds.split(",") if name.strip()] or None
    print(f"🖥️  CUDA 可见性: {CUDA_VISIBLE_NOTE} | 进程内设备 cuda:{CUDA_LOCAL_INDEX}")
    try:
        return run_phase1(
            cfg,
            folds=folds,
            resume=not args.no_resume,
            force=args.force,
            dry_run=args.dry_run,
            assume_yes=args.yes,
            cuda_note=CUDA_VISIBLE_NOTE,
        )
    except KeyboardInterrupt:
        print("\n⏹️  阶段一被中断")
        return 130
    except Exception as exc:
        print(f"❌ 阶段一失败: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    sys.exit(main())
