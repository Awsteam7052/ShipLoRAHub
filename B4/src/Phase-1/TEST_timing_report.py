#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B4 阶段一（TEST-run_phase1.py）耗时统计与 Markdown 报告生成脚本。

在不修改原有核心代码（b4_phase1/* 与 run_phase1.py）的前提下：
1. 读取阶段一输出目录中每一折的 selection.json 与 candidate_scores.csv；
2. 统计每一折计算确定性去噪误差并选定 LoRA 的耗时（retrieval_time_sec）
   以及折内每一次候选 LoRA 去噪评估的耗时（elapsed_sec）；
3. 按“平均值 ± 样本标准差（Mean ± Std, ddof=1）”格式汇总并生成 Markdown 报告。

既可在 TEST-run_phase1.py 运行结束后自动调用，也可单独命令行执行：
    python src/Phase-1/TEST_timing_report.py --result-dir /mnt/LData/ShipLoraHub/B4/output-test/selection_v001
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


def mean_sample_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    """计算平均值与样本标准差（无偏，ddof=1）。"""
    n = len(values)
    if n == 0:
        return None, None
    mean_val = sum(values) / n
    if n == 1:
        return mean_val, None
    var_val = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return mean_val, math.sqrt(var_val)


def fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def fmt_mean_std(values: Sequence[float], digits: int = 4, unit: str = "") -> str:
    mean_val, std_val = mean_sample_std(values)
    if mean_val is None:
        return "N/A"
    suffix = f" {unit}" if unit else ""
    if std_val is None:
        return f"{mean_val:.{digits}f} ± N/A (n=1){suffix}"
    return f"{mean_val:.{digits}f} ± {std_val:.{digits}f}{suffix}"


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_candidate_scores(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))
    return rows


def collect_fold_timings(
    result_dir: Path,
    folds: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """扫描 result_dir 下各 fold_* 目录的 selection.json 与 candidate_scores.csv。"""
    result_dir = Path(result_dir)
    if not result_dir.is_dir():
        raise FileNotFoundError(f"结果目录不存在: {result_dir}")

    fold_filter = set(folds) if folds else None
    records: list[dict[str, Any]] = []

    for fold_dir in sorted(result_dir.glob("fold_*")):
        if not fold_dir.is_dir():
            continue
        selection_path = fold_dir / "selection.json"
        if not selection_path.is_file():
            continue
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        fold_id = str(selection.get("fold_id") or fold_dir.name.removeprefix("fold_"))
        if fold_filter is not None and fold_id not in fold_filter:
            continue

        cand_rows = _load_candidate_scores(fold_dir / "candidate_scores.csv")
        cand_times = [
            t for row in cand_rows
            if (t := _safe_float(row.get("elapsed_sec"))) is not None
        ]
        retrieval_time = _safe_float(selection.get("retrieval_time_sec"))
        cand_sum = sum(cand_times) if cand_times else None
        overhead = (
            max(0.0, retrieval_time - cand_sum)
            if (retrieval_time is not None and cand_sum is not None)
            else None
        )

        records.append({
            "fold_id": fold_id,
            "status": str(selection.get("status") or ""),
            "selected_lora": str(selection.get("selected_lora") or ""),
            "selected_loss": _safe_float(selection.get("selected_loss")),
            "candidate_count": int(selection.get("candidate_count") or len(cand_rows)),
            "valid_candidate_count": int(selection.get("valid_candidate_count") or 0),
            "retrieval_time_sec": retrieval_time,
            "candidate_eval_sum_sec": cand_sum,
            "cache_and_overhead_sec": overhead,
            "candidate_times_sec": cand_times,
            "candidate_rows": cand_rows,
            "peak_vram_gb": _safe_float(selection.get("retrieval_peak_vram_gb")),
            "selection_timestamp": str(selection.get("selection_timestamp") or ""),
            "timesteps": selection.get("timesteps") or [],
            "lora_scale": selection.get("lora_scale"),
            "protocol": selection.get("protocol") or "",
            "selection_version": selection.get("selection_version") or "",
        })

    return records


def _summary_row(label: str, values: Sequence[float], unit: str = "s") -> str:
    if not values:
        return f"| {label} | 0 | N/A | N/A | N/A | N/A | N/A |"
    mean_std = fmt_mean_std(values, digits=4, unit=unit)
    min_val = fmt_float(min(values), 4)
    max_val = fmt_float(max(values), 4)
    med_val = fmt_float(statistics.median(values), 4)
    total_val = fmt_float(sum(values), 4)
    return f"| {label} | {len(values)} | **{mean_std}** | {med_val} {unit} | {min_val} {unit} | {max_val} {unit} | {total_val} {unit} |"


def build_markdown_report(
    result_dir: Path,
    records: list[dict[str, Any]],
) -> str:
    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    complete_records = [r for r in records if r["status"] == "selection_complete"]
    # 统计优先使用 selection_complete 的折；若无则退回全部有记录的折
    stat_records = complete_records if complete_records else records

    fold_retrieval_times = [
        r["retrieval_time_sec"] for r in stat_records if r["retrieval_time_sec"] is not None
    ]
    fold_cand_sum_times = [
        r["candidate_eval_sum_sec"] for r in stat_records if r["candidate_eval_sum_sec"] is not None
    ]
    fold_overhead_times = [
        r["cache_and_overhead_sec"] for r in stat_records if r["cache_and_overhead_sec"] is not None
    ]
    all_cand_times = [
        t for r in stat_records for t in r["candidate_times_sec"]
    ]
    peak_vrams = [
        r["peak_vram_gb"] for r in stat_records if r["peak_vram_gb"] is not None
    ]

    sample_meta = stat_records[0] if stat_records else {}
    timesteps = sample_meta.get("timesteps") or []
    lora_scale = sample_meta.get("lora_scale")
    protocol = sample_meta.get("protocol") or "B4-LoRA-Retrieval"
    version = sample_meta.get("selection_version") or "unknown"

    lines: list[str] = [
        "# B4 阶段一 LoRA 确定性去噪检索耗时统计报告",
        "",
        "## 一、实验元信息",
        "",
        f"- **生成时间**：`{now_str}`",
        f"- **结果目录**：`{result_dir}`",
        f"- **协议 / 版本**：`{protocol}` / `{version}`",
        f"- **统计折数**：共检测到 `{len(records)}` 折，其中 `selection_complete` 为 `{len(complete_records)}` 折",
        f"- **时间步配置（共 {len(timesteps)} 步）**：`{timesteps}`",
        f"- **LoRA 加载强度（`lora_scale`）**：`{lora_scale}`",
        "- **统计口径**：平均值 ± 样本标准差（Mean ± Std，无偏样本标准差 `ddof=1`）；耗时不含底模加载时间。",
        "",
        "## 二、耗时核心统计（Mean ± Std）",
        "",
        "| 统计项 | 样本数 (N) | Mean ± Std | 中位数 | 最小值 | 最大值 | 合计 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        _summary_row("单折选定 LoRA 总耗时 (`retrieval_time_sec`)", fold_retrieval_times, "s"),
        _summary_row("单折纯候选去噪评估耗时之和", fold_cand_sum_times, "s"),
        _summary_row("单折 Support 缓存与开销", fold_overhead_times, "s"),
        _summary_row("单次候选 LoRA 去噪评估耗时 (`elapsed_sec`)", all_cand_times, "s"),
        _summary_row("单折峰值显存 (`retrieval_peak_vram_gb`)", peak_vrams, "GB"),
        "",
        "## 三、逐折耗时明细",
        "",
        "| # | Fold | 状态 | 选定 LoRA | 最小去噪损失 | 选定总耗时 (s) | 候选评估总耗时 (s) | 折内单候选耗时 Mean ± Std (s) | 有效候选数 | 峰值显存 (GB) | 完成时间 |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for idx, rec in enumerate(records, start=1):
        loss_str = "N/A" if rec["selected_loss"] is None else f"{rec['selected_loss']:.6g}"
        cand_mean_std = fmt_mean_std(rec["candidate_times_sec"], digits=4)
        lines.append(
            f"| {idx} | {rec['fold_id']} | `{rec['status']}` | `{rec['selected_lora']}` "
            f"| {loss_str} | {fmt_float(rec['retrieval_time_sec'], 4)} "
            f"| {fmt_float(rec['candidate_eval_sum_sec'], 4)} | {cand_mean_std} "
            f"| {rec['valid_candidate_count']}/{rec['candidate_count']} "
            f"| {fmt_float(rec['peak_vram_gb'], 2)} | `{rec['selection_timestamp']}` |"
        )

    lines.extend([
        "",
        "## 四、各折内每一次候选 LoRA 去噪评估耗时明细",
        "",
    ])

    for rec in records:
        cand_rows = rec["candidate_rows"]
        lines.append(
            f"<details><summary>Fold <code>{rec['fold_id']}</code>（"
            f"选定总耗时 {fmt_float(rec['retrieval_time_sec'], 4)} s，"
            f"单候选 {fmt_mean_std(rec['candidate_times_sec'], digits=4, unit='s')}）</summary>"
        )
        lines.append("")
        lines.append("| Rank | 候选 LoRA | 类别 | 状态 | 去噪损失 | 耗时 (s) |")
        lines.append("| ---: | --- | --- | --- | ---: | ---: |")
        for row in cand_rows:
            rank = row.get("rank", "")
            cand_lora = row.get("candidate_lora", "")
            cand_cls = row.get("candidate_class", "")
            status = row.get("status", "")
            loss_val = row.get("loss", "")
            elapsed_val = fmt_float(_safe_float(row.get("elapsed_sec")), 4)
            lines.append(f"| {rank} | `{cand_lora}` | {cand_cls} | `{status}` | {loss_val} | {elapsed_val} |")
        lines.append("")
        lines.append("</details>")
        lines.append("")

    return "\n".join(lines)


def generate_timing_report(
    result_dir: Path,
    output_path: Path | None = None,
    folds: Sequence[str] | None = None,
) -> Path:
    """收集阶段一各折耗时并写出 Markdown 报告，返回报告路径。"""
    result_dir = Path(result_dir)
    records = collect_fold_timings(result_dir, folds=folds)
    report_path = Path(output_path) if output_path is not None else (result_dir / "timing_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = build_markdown_report(result_dir, records)
    report_path.write_text(report_text, encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 B4 阶段一 LoRA 检索耗时统计 Markdown 报告")
    parser.add_argument(
        "--result-dir",
        type=Path,
        required=True,
        help="阶段一输出目录（包含 fold_*/selection.json 与 candidate_scores.csv）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出 Markdown 报告路径（默认 <result-dir>/timing_report.md）",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default="",
        help="可选：仅统计逗号分隔的指定 Fold；默认统计目录下全部 Fold",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    folds = [name.strip() for name in args.folds.split(",") if name.strip()] or None
    report_path = generate_timing_report(args.result_dir, output_path=args.output, folds=folds)
    print(f"📝 耗时统计报告已生成: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
