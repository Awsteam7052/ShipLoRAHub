#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05-fix_txt_text.py
====================
批量修正工作目录下 txt 文本文件中的目标单词。

功能：
  1. 支持用户输入工作目录路径
  2. 自动扫描目录下所有 .txt 文件
  3. 逐个读取文件，将目标词替换为用户指定的替换词
  4. 每个文件执行完毕后进行校验并打印报告

配置方式：在下方「用户可配置变量区」使用变量进行设置。
"""

import os
import sys

# ============================================================
# 🔧 用户可配置变量区（在此处通过变量进行设置）
# ============================================================
# 工作目录（留空 "" 表示运行时由用户输入）
WORK_DIR = "E:\ShipLoRAHub\Data\AircraftCarriers\Prompts"

# 目标单词（需要被替换的词）
TARGET_WORD = "AircraftCarrier"

# 替换单词（替换后的词）
REPLACE_WORD = "AircraftCarriers"

# 是否区分大小写（True=区分，False=不区分）
CASE_SENSITIVE = False

# 文件编码（常见: utf-8, gbk, latin-1）
FILE_ENCODING = "utf-8"

# 是否自动备份原文件（True=备份为 .bak）
BACKUP_ENABLED = True
# ============================================================


def print_banner() -> None:
    """打印欢迎横幅。"""
    print("=" * 60)
    print("  📝  TXT 文本批量修正工具  📝")
    print("=" * 60)
    print("  ✨ 逐个文件替换目标单词，执行后自动校验 ✨")
    print("=" * 60)


def get_work_dir() -> str:
    """获取工作目录路径，优先使用变量配置，否则交互输入。"""
    global WORK_DIR
    if not WORK_DIR or not os.path.isdir(WORK_DIR):
        while True:
            path = input("📂 请输入工作目录路径（留空使用当前目录）: ").strip()
            if not path:
                path = os.getcwd()
            if os.path.isdir(path):
                WORK_DIR = os.path.abspath(path)
                break
            print(f"❌ 路径不存在或不是目录: {path}，请重新输入。")
    else:
        print(f"📂 使用配置中的工作目录: {WORK_DIR}")
    return WORK_DIR


def get_word(prompt_text: str, default: str) -> str:
    """交互获取单词，若变量已配置则直接使用。"""
    if default:
        print(f"🔤 使用配置中的值: {default}")
        return default
    while True:
        word = input(prompt_text).strip()
        if word:
            return word
        print("❌ 输入不能为空，请重新输入。")


def find_txt_files(work_dir: str) -> list:
    """递归查找目录下所有 .txt 文件。"""
    txt_files = []
    for root, _dirs, files in os.walk(work_dir):
        for f in files:
            if f.lower().endswith(".txt"):
                txt_files.append(os.path.join(root, f))
    return sorted(txt_files)


def count_occurrences(text: str, target: str, case_sensitive: bool) -> int:
    """统计目标词出现次数。"""
    if case_sensitive:
        return text.count(target)
    return text.lower().count(target.lower())


def process_file(file_path: str, target: str, replace: str,
                 case_sensitive: bool, backup: bool) -> dict:
    """处理单个文件，返回校验报告字典。"""
    report = {
        "file": file_path,
        "status": "⏭️  跳过",
        "before": 0,
        "after": 0,
        "changed": 0,
        "error": "",
    }
    try:
        with open(file_path, "r", encoding=FILE_ENCODING, errors="strict") as fh:
            original = fh.read()
    except Exception as exc:  # noqa: BLE001
        report["status"] = "❌ 读取失败"
        report["error"] = str(exc)
        return report

    before_count = count_occurrences(original, target, case_sensitive)

    if before_count == 0:
        report["status"] = "🟡 无匹配"
        report["before"] = 0
        report["after"] = 0
        report["changed"] = 0
        return report

    # 执行替换
    if case_sensitive:
        new_text = original.replace(target, replace)
    else:
        # 不区分大小写替换
        import re
        pattern = re.compile(re.escape(target), re.IGNORECASE)
        new_text = pattern.sub(replace, original)

    after_count = count_occurrences(new_text, target, case_sensitive)

    # 备份原文件
    if backup:
        try:
            backup_path = file_path + ".bak"
            with open(backup_path, "w", encoding=FILE_ENCODING,
                      errors="strict") as bf:
                bf.write(original)
        except Exception as exc:  # noqa: BLE001
            report["status"] = "⚠️  备份失败"
            report["error"] = str(exc)

    # 写回文件
    try:
        with open(file_path, "w", encoding=FILE_ENCODING,
                  errors="strict") as fh:
            fh.write(new_text)
    except Exception as exc:  # noqa: BLE001
        report["status"] = "❌ 写入失败"
        report["error"] = str(exc)
        return report

    changed = before_count - after_count
    report["status"] = "✅ 已替换"
    report["before"] = before_count
    report["after"] = after_count
    report["changed"] = changed
    return report


def print_report(report: dict) -> None:
    """打印单个文件的校验报告。"""
    name = os.path.basename(report["file"])
    if report["error"]:
        print(f"  {report['status']} | {name} | 错误: {report['error']}")
    else:
        print(
            f"  {report['status']} | {name} | "
            f"替换前: {report['before']} → 替换后: {report['after']} | "
            f"本次改动: {report['changed']}"
        )


def main() -> None:
    print_banner()

    work_dir = get_work_dir()
    target = get_word("🔍 请输入目标单词: ", TARGET_WORD)
    replace = get_word("✏️  请输入替换单词: ", REPLACE_WORD)

    if target == replace:
        print("⚠️  目标词与替换词相同，无需处理。程序退出。")
        return

    txt_files = find_txt_files(work_dir)
    total = len(txt_files)

    print(f"\n📊 扫描完成，共发现 {total} 个 .txt 文件。")
    if total == 0:
        print("🚫 没有可处理的文件，程序结束。")
        return

    print("🚀 开始顺序处理...\n")

    summary = {
        "total": total,
        "replaced": 0,
        "skipped_no_match": 0,
        "errors": 0,
        "total_changed": 0,
    }

    for idx, file_path in enumerate(txt_files, start=1):
        print(f"[{idx}/{total}] 正在处理: {os.path.basename(file_path)}")
        report = process_file(
            file_path, target, replace, CASE_SENSITIVE, BACKUP_ENABLED
        )
        print_report(report)

        if report["status"].startswith("✅"):
            summary["replaced"] += 1
            summary["total_changed"] += report["changed"]
        elif report["status"].startswith("🟡"):
            summary["skipped_no_match"] += 1
        elif "❌" in report["status"] or "⚠️" in report["status"]:
            summary["errors"] += 1

    # 总报告
    print("\n" + "=" * 60)
    print("📋 全部处理完成 — 汇总报告")
    print("=" * 60)
    print(f"  📁 文件总数      : {summary['total']}")
    print(f"  ✅ 已替换文件    : {summary['replaced']}")
    print(f"  🟡 无匹配跳过    : {summary['skipped_no_match']}")
    print(f"  ❌/⚠️ 异常文件    : {summary['errors']}")
    print(f"  🔢 累计替换次数  : {summary['total_changed']}")
    print("=" * 60)
    print("🎉 任务结束，感谢使用！")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 用户中断，程序已退出。")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"\n💥 程序发生未预期错误: {exc}")
        sys.exit(1)
