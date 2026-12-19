#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚢 船舶类别文件夹内容清理工具

功能说明：
  1. 支持用户输入工作目录路径
  2. 工作目录下包含 20 类船舶类别子文件夹
  3. 每个船舶类别文件夹下包含三个固定子文件夹：
       - few_shot_support
       - ground_truth_images
       - Prompts
  4. 以每个船舶类别文件夹为工作单位，依次清除上述三个子文件夹下所有内容
  5. 每个船舶类别文件夹执行完毕后进行校验并打印报告

⚠️ 注意：本工具会删除目标文件夹下的内容，请谨慎使用！
"""

import os
import shutil
import sys
from typing import List, Dict, Tuple

# 📁 每个船舶类别文件夹下必须存在的三个子文件夹
REQUIRED_SUBFOLDERS: List[str] = [
    "few_shot_support",
    "ground_truth_images",
    "Prompts",
]


def get_working_directory() -> str:
    """💡 获取并校验用户指定的工作目录。"""
    print("📂 请输入工作目录路径（包含船舶类别子文件夹的根目录）：")
    while True:
        path: str = input("➡️  工作目录 > ").strip().strip('"').strip("'")
        if not path:
            print("⚠️  路径不能为空，请重新输入。")
            continue
        if not os.path.isdir(path):
            print(f"❌ 路径不存在或不是目录：{path}")
            retry = input("🔄 是否重新输入？(y/n) > ").strip().lower()
            if retry in ("n", "no", "否"):
                print("👋 已取消操作。")
                sys.exit(0)
            continue
        return os.path.abspath(path)


def scan_categories(work_dir: str) -> List[str]:
    """📋 扫描工作目录下所有船舶类别子文件夹并记录名称。"""
    try:
        entries = sorted(
            name
            for name in os.listdir(work_dir)
            if os.path.isdir(os.path.join(work_dir, name))
        )
    except OSError as exc:
        print(f"❌ 无法读取工作目录内容：{exc}")
        sys.exit(1)

    print(f"\n🗂️  在工作目录中共扫描到 {len(entries)} 个船舶类别子文件夹：")
    for idx, name in enumerate(entries, start=1):
        print(f"   {idx:>2}. 🚢 {name}")

    if not entries:
        print("⚠️  未找到任何子文件夹，程序将退出。")
        sys.exit(0)

    return entries


def clear_folder_contents(folder_path: str) -> Tuple[int, int]:
    """
    🧹 清空指定文件夹下的所有内容（文件和子文件夹）。
    返回 (删除文件数, 删除文件夹数)。
    """
    deleted_files = 0
    deleted_dirs = 0

    if not os.path.isdir(folder_path):
        # 子文件夹不存在，视为无需清理，不报错
        return deleted_files, deleted_dirs

    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        try:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)
                deleted_files += 1
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
                deleted_dirs += 1
        except (OSError, PermissionError) as exc:
            print(f"   ⚠️  清理失败：{item_path} -> {exc}")

    return deleted_files, deleted_dirs


def select_target_folders() -> List[str]:
    """
    🤔 交互询问用户本次要清理哪些子文件夹，返回选定的子集。
    """
    print("\n🤔 请选择本次需要清理的子文件夹（共 3 个可选）：")
    for idx, sub in enumerate(REQUIRED_SUBFOLDERS, start=1):
        print(f"   {idx}. 📁 {sub}")

    while True:
        raw = (
            input(
                "\n➡️  请输入要清理的编号（如 '1,2,3'；全部清理输入 'all'；"
                "留空表示全部）> "
            )
            .strip()
            .lower()
        )
        if raw in ("", "all", "a"):
            print("✅ 已选择：全部子文件夹")
            return list(REQUIRED_SUBFOLDERS)

        chosen: List[str] = []
        parts = [p.strip() for p in raw.replace("，", ",").split(",") if p.strip()]
        valid = True
        for p in parts:
            if not p.isdigit() or not (1 <= int(p) <= len(REQUIRED_SUBFOLDERS)):
                print(
                    f"❌ 无效输入：{p}，请输入 1~{len(REQUIRED_SUBFOLDERS)} 之间的编号。"
                )
                valid = False
                break
            name = REQUIRED_SUBFOLDERS[int(p) - 1]
            if name not in chosen:
                chosen.append(name)
        if not valid:
            continue
        if not chosen:
            print("⚠️  未选择任何文件夹，请重新输入。")
            continue
        print("✅ 已选择：" + "、".join(chosen))
        return chosen


def validate_category(
    category_path: str, targets: List[str]
) -> Dict[str, Dict[str, int]]:
    """
    ✅ 校验每个船舶类别文件夹下指定子文件夹是否被清空。
    返回每个子文件夹的剩余内容统计。
    """
    report: Dict[str, Dict[str, int]] = {}
    for sub in targets:
        sub_path = os.path.join(category_path, sub)
        remaining_files = 0
        remaining_dirs = 0
        if os.path.isdir(sub_path):
            for item in os.listdir(sub_path):
                item_path = os.path.join(sub_path, item)
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    remaining_files += 1
                elif os.path.isdir(item_path):
                    remaining_dirs += 1
        report[sub] = {
            "exists": os.path.isdir(sub_path),
            "files": remaining_files,
            "dirs": remaining_dirs,
        }
    return report


def process_category(
    work_dir: str, category: str, targets: List[str]
) -> bool:
    """🔧 处理单个船舶类别文件夹，清空选定的子文件夹并校验。"""
    category_path = os.path.join(work_dir, category)
    print(f"\n{'=' * 60}")
    print(f"🚢 正在处理船舶类别文件夹：{category}")
    print(f"{'=' * 60}")

    all_clean = True
    for sub in targets:
        sub_path = os.path.join(category_path, sub)
        if not os.path.isdir(sub_path):
            print(f"   📁 {sub}：子文件夹不存在，自动跳过。")
            continue

        files, dirs = clear_folder_contents(sub_path)
        print(f"   🧹 {sub}：已删除 {files} 个文件，{dirs} 个文件夹")

    # 📝 校验与报告
    print(f"\n📝 校验报告 —— {category}")
    report = validate_category(category_path, targets)
    for sub, stat in report.items():
        if not stat["exists"]:
            print(f"   ⚠️  {sub}：子文件夹不存在，跳过校验")
            continue
        if stat["files"] == 0 and stat["dirs"] == 0:
            print(f"   ✅ {sub}：已清空（剩余 0 文件 / 0 文件夹）")
        else:
            all_clean = False
            print(
                f"   ❌ {sub}：未完全清空（剩余 {stat['files']} 文件 / {stat['dirs']} 文件夹）"
            )

    overall = "✅ 全部清空" if all_clean else "❌ 存在残留"
    print(f"📊 {category} 处理结论：{overall}")
    return all_clean


def main() -> None:
    print("🚀 欢迎使用船舶类别文件夹清理工具 🚢")
    print("=" * 60)

    work_dir = get_working_directory()
    categories = scan_categories(work_dir)

    # 🤔 交互询问本次要清理哪些子文件夹
    targets = select_target_folders()

    print(
        f"\n📌 将依次处理 {len(categories)} 个船舶类别文件夹，"
        f"每个文件夹清理 {len(targets)} 个选定子文件夹："
    )
    for sub in targets:
        print(f"   • {sub}")

    confirm = (
        input("\n⚠️  此操作将删除以上内容，确认继续？(y/n) > ").strip().lower()
    )
    if confirm not in ("y", "yes", "是"):
        print("👋 已取消操作，程序退出。")
        sys.exit(0)

    success_count = 0
    fail_count = 0
    failed_categories: List[str] = []

    for category in categories:
        ok = process_category(work_dir, category, targets)
        if ok:
            success_count += 1
        else:
            fail_count += 1
            failed_categories.append(category)

    print("\n" + "=" * 60)
    print("🏁 全部处理完成，总报告如下：")
    print(f"   ✅ 成功清空：{success_count} 个船舶类别文件夹")
    print(f"   ❌ 存在残留：{fail_count} 个船舶类别文件夹")
    if failed_categories:
        print("   🔍 未完全清空的类别：")
        for name in failed_categories:
            print(f"      - {name}")
    print("👋 感谢使用，程序结束。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⛔ 用户中断操作，程序已退出。")
        sys.exit(130)
    except Exception as exc:  # 兜底异常，保证程序不崩溃
        print(f"\n💥 程序发生未预期错误：{exc}")
        sys.exit(1)
