#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🌊 ShipLoRAHub · 船舶 Prompts 文本汇总工具
============================================

功能：
  将工作目录下各个船舶类别子文件夹中 `Prompts/` 子目录里的所有
  .txt 文本文件内容，逐文件汇总为一行，收集写入统一的
  `VesselsExperience_prompt.txt` 文件中。

特性：
  🧭 支持用户自定义工作目录
  📁 自动识别工作目录下的船舶类别子文件夹并记录名称
  📝 每个 txt 文件内容输出为独立一行
  ⚙️  以「每个子类文件夹」为单位，顺序执行
  ✅ 每个子类处理完毕后即时校验并打印报告
  💪 具备强健的异常处理与多编码兼容能力
  🎨 全程 emoji 交互式提示

用法：
  python 04-collect_prompts.py
  python 04-collect_prompts.py --work-dir "E:/ShipLoRAHub/Data"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# 🎨 表情常量
# ----------------------------------------------------------------------------
EMOJI = {
    "wave": "🌊",
    "folder": "📁",
    "doc": "📝",
    "check": "✅",
    "cross": "❌",
    "warn": "⚠️",
    "rocket": "🚀",
    "gear": "⚙️",
    "mag": "🔍",
    "chart": "📊",
    "spark": "✨",
    "stop": "🛑",
    "done": "🎉",
    "ship": "🚢",
    "info": "💡",
}

PROMPTS_DIR = "Prompts"
OUTPUT_FILE = "VesselsExperience_prompt.txt"
# 兼容不同大小写的 txt 后缀
TXT_SUFFIXES = (".txt", ".TXT")
# 读取时依次尝试的编码，提升健壮性
ENCODINGS = ("utf-8", "utf-8-sig", "gbk", "gb18030", "latin-1")


def log(msg: str) -> None:
    """统一输出（刷新缓冲，保证交互顺序）。"""
    print(msg, flush=True)


def banner() -> None:
    log("")
    log(f"{EMOJI['wave']} {EMOJI['ship']} ============================================")
    log(f"   ShipLoRAHub · 船舶 Prompts 文本汇总工具")
    log(f"============================================ {EMOJI['wave']}")
    log("")


def get_work_dir(arg_value: str | None) -> Path:
    """获取工作目录：优先命令行参数，否则交互式输入并做存在性校验。"""
    if arg_value:
        work_dir = Path(arg_value).expanduser().resolve()
    else:
        log(f"{EMOJI['folder']} 请输入工作目录路径（包含各船舶类别子文件夹）：")
        raw = input("   ➤ ").strip().strip('"').strip("'")
        if not raw:
            log(f"{EMOJI['warn']} 未输入路径，使用当前目录：{Path.cwd()}")
            work_dir = Path.cwd()
        else:
            work_dir = Path(raw).expanduser().resolve()

    if not work_dir.exists():
        raise FileNotFoundError(f"{EMOJI['cross']} 工作目录不存在：{work_dir}")
    if not work_dir.is_dir():
        raise NotADirectoryError(f"{EMOJI['cross']} 路径不是文件夹：{work_dir}")
    return work_dir


def list_categories(work_dir: Path) -> list[Path]:
    """列出工作目录下的所有子文件夹（即船舶类别），按名称排序并记录。"""
    categories = sorted(p for p in work_dir.iterdir() if p.is_dir())
    return categories


def find_prompt_files(prompts_dir: Path) -> list[Path]:
    """查找 Prompts 目录下的所有 txt 文件，按名称排序，去重。"""
    files: set[Path] = set()
    for suf in TXT_SUFFIXES:
        files.update(prompts_dir.glob(f"*{suf}"))
    return sorted(files)


def read_text_content(file_path: Path) -> str | None:
    """尝试多种编码读取文本，成功返回内容，失败返回 None 并记录原因。"""
    last_err: Exception | None = None
    for enc in ENCODINGS:
        try:
            return file_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            last_err = UnicodeDecodeError(enc, b"", 0, 0, enc)
            continue
        except (OSError, PermissionError) as exc:
            log(f"      {EMOJI['cross']} 读取失败 {file_path.name}: {exc}")
            return None
    log(f"      {EMOJI['warn']} 编码无法识别（{last_err}），跳过：{file_path.name}")
    return None


def flatten_to_line(content: str) -> str:
    """将文件内容压成单行：换行符统一替换为空格，并去除首尾空白。"""
    return (
        content.replace("\r\n", " ")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def process_category(category: Path, out_handle) -> dict:
    """
    处理单个船舶类别：读取 Prompts 下所有 txt，逐行写入汇总文件。
    返回该类别的处理报告字典。
    """
    report = {
        "name": category.name,
        "prompt_files": 0,
        "written": 0,
        "skipped": 0,
        "ok": False,
    }

    prompts_dir = category / PROMPTS_DIR
    if not prompts_dir.is_dir():
        log(f"   {EMOJI['warn']} 未发现 Prompts 子文件夹，跳过该类别")
        return report

    txt_files = find_prompt_files(prompts_dir)
    report["prompt_files"] = len(txt_files)

    if not txt_files:
        log(f"   {EMOJI['info']} 该类别 Prompts 下无 txt 文件")
        report["ok"] = True
        return report

    for i, txt in enumerate(txt_files, start=1):
        content = read_text_content(txt)
        if content is None:
            report["skipped"] += 1
            continue
        # 每个文件内容输出为单独一行（即使内容为空也写空行，保证一一对应）
        line = flatten_to_line(content)
        out_handle.write(line + "\n")
        report["written"] += 1
        log(f"   {EMOJI['doc']} [{i}/{len(txt_files)}] {txt.name}")

    # 校验：成功写入行数 + 跳过数 应等于 txt 总数，且跳过点为 0
    report["ok"] = (
        (report["written"] + report["skipped"]) == report["prompt_files"]
        and report["skipped"] == 0
    )
    return report


def verify_category(report: dict) -> None:
    """校验单个类别并打印报告。"""
    name = report["name"]
    total = report["prompt_files"]
    written = report["written"]
    skipped = report["skipped"]

    match = (written == total) and (skipped == 0)
    icon = EMOJI["check"] if match else EMOJI["cross"]

    log("")
    log(f"   {icon} 类别校验报告 · {name}")
    log(f"      📂 txt 文件总数 : {total}")
    log(f"      📝 成功写入行数 : {written}")
    log(f"      ⚠️  跳过文件数   : {skipped}")
    if match:
        log(f"      {EMOJI['check']} 校验通过：行数 = txt 文件数")
    else:
        log(
            f"      {EMOJI['cross']} 校验异常：写入行数({written}) ≠ txt 数({total}) "
            f"或存在跳过({skipped})"
        )
    log("")


def main() -> int:
    parser = argparse.ArgumentParser(description="船舶 Prompts 文本汇总工具")
    parser.add_argument("--work-dir", default=None, help="工作目录路径")
    args = parser.parse_args()

    banner()
    try:
        work_dir = get_work_dir(args.work_dir)
    except (FileNotFoundError, NotADirectoryError) as exc:
        log(str(exc))
        return 1

    log(f"{EMOJI['folder']} 工作目录：{work_dir}")
    categories = list_categories(work_dir)
    log(f"{EMOJI['mag']} 共发现 {len(categories)} 个船舶类别子文件夹：")
    for c in categories:
        log(f"   🚢 {c.name}")
    log("")

    if not categories:
        log(f"{EMOJI['warn']} 工作目录下没有任何子文件夹，程序结束。")
        return 0

    # 交互确认
    log(f"{EMOJI['gear']} 即将按类别顺序汇总到 {OUTPUT_FILE}")
    confirm = input(f"   是否继续？(Y/n) ➤ ").strip().lower()
    if confirm and confirm not in ("y", "yes"):
        log(f"{EMOJI['stop']} 已取消操作。")
        return 0

    output_path = work_dir / OUTPUT_FILE
    total_written = 0
    total_files = 0
    failed_categories: list[str] = []

    log(f"{EMOJI['rocket']} 开始汇总，输出文件：{output_path}")
    log("")

    # 以「每个子类文件夹」为单位，顺序执行
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for idx, category in enumerate(categories, start=1):
            log(f"{EMOJI['ship']} [{idx}/{len(categories)}] 处理类别：{category.name}")
            try:
                report = process_category(category, out)
            except Exception as exc:  # 兜底：单个类别异常不影响整体
                log(f"   {EMOJI['cross']} 处理类别 {category.name} 时发生异常：{exc}")
                report = {
                    "name": category.name,
                    "prompt_files": 0,
                    "written": 0,
                    "skipped": 0,
                    "ok": False,
                }
            total_written += report["written"]
            total_files += report["prompt_files"]
            if not report["ok"] and report["prompt_files"] > 0:
                failed_categories.append(report["name"])
            verify_category(report)

    # 最终总报告
    log(f"{EMOJI['chart']} ==================== 总报告 ====================")
    log(f"   📁 船舶类别数   : {len(categories)}")
    log(f"   📂 txt 文件总数 : {total_files}")
    log(f"   📝 汇总总行数   : {total_written}")
    line_ok = total_written == total_files
    icon = EMOJI["check"] if line_ok else EMOJI["cross"]
    log(
        f"   {icon} 行数校验     : "
        f"{'通过（行数 = txt 总数）' if line_ok else '异常（行数 ≠ txt 总数）'}"
    )
    if failed_categories:
        log(f"   {EMOJI['warn']} 存在校验未通过的类别：{', '.join(failed_categories)}")
    log(f"   💾 输出文件     : {output_path}")
    log(f"{EMOJI['done']} 处理完成！{EMOJI['spark']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log(f"\n{EMOJI['stop']} 用户中断，程序退出。")
        sys.exit(130)
