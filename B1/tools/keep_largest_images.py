#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚢 船舶图像批量筛选工具
============================
功能：遍历工作目录下的每个船舶类别子文件夹，按文件大小排序，
      仅保留每个类别中体积最大的 N 个图像文件，其余直接删除。

设计目标：
  ✅ 支持用户输入工作目录（命令行参数 / 交互式输入）
  ✅ 以单个类别文件夹为单位独立操作
  ✅ 默认保留最大的 50 个文件（可配置）
  ✅ 良好的健壮性（异常隔离，单类别失败不影响其他类别）
  ✅ 良好的交互性（emoji 提示 + 危险操作二次确认 + 试运行模式）

⚠️ 注意：删除操作不可逆！建议先使用 --dry-run 试运行确认结果。
"""

import argparse
import os
import sys

# 常见图像扩展名（不区分大小写）
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif",
    ".tif", ".tiff", ".webp", ".heic", ".heif",
}

# 退出类型标记
EXIT_OK = 0
EXIT_USER_ABORT = 1
EXIT_BAD_PATH = 2


def is_image_file(filename: str) -> bool:
    """判断文件是否为图像文件（依据扩展名）。"""
    ext = os.path.splitext(filename)[1].lower()
    return ext in IMAGE_EXTENSIONS


def collect_image_files(folder: str):
    """
    读取文件夹下所有图像文件，返回 [(完整路径, 大小字节)] 列表。
    忽略子文件夹（不递归）。
    """
    items = []
    for name in os.listdir(folder):
        full = os.path.join(folder, name)
        if not os.path.isfile(full):
            continue
        if not is_image_file(name):
            continue
        try:
            size = os.path.getsize(full)
        except OSError:
            # 取不到大小则视为 0，仍纳入列表以便后续处理
            size = 0
        items.append((full, size))
    return items


def process_category(category_path: str, keep: int, dry_run: bool, verbose: bool) -> dict:
    """
    处理单个类别文件夹。
    返回统计字典：
        {"category", "total", "kept", "deleted", "errors"}
    """
    category_name = os.path.basename(os.path.normpath(category_path))
    stats = {"category": category_name, "total": 0, "kept": 0, "deleted": 0, "errors": 0}

    try:
        images = collect_image_files(category_path)
    except OSError as e:
        print(f"  ❌ 无法读取文件夹 {category_path}：{e}")
        stats["errors"] += 1
        return stats

    stats["total"] = len(images)

    if not images:
        print(f"  🟡 未找到图像文件，跳过。")
        return stats

    if len(images) <= keep:
        print(f"  ✅ 图像数量 {len(images)} ≤ 保留数 {keep}，无需删除。")
        stats["kept"] = len(images)
        return stats

    # 按大小降序排序，体积相同则按文件名排序，保证结果稳定
    images.sort(key=lambda x: (-x[1], x[0]))

    keep_list = images[:keep]
    remove_list = images[keep:]

    stats["kept"] = len(keep_list)
    stats["deleted"] = len(remove_list)

    print(f"  📊 共 {len(images)} 张，保留最大 {keep} 张，将删除 {len(remove_list)} 张。")

    for path, size in remove_list:
        if dry_run:
            print(f"    🔍 [试运行] 将删除：{os.path.basename(path)} ({size} 字节)")
            continue
        try:
            os.remove(path)
            if verbose:
                print(f"    🗑️  已删除：{os.path.basename(path)} ({size} 字节)")
        except OSError as e:
            print(f"    ⚠️  删除失败 {os.path.basename(path)}：{e}")
            stats["errors"] += 1

    return stats


def confirm_deletion(total_to_delete: int) -> bool:
    """危险操作二次确认。"""
    if total_to_delete <= 0:
        return True
    print(f"\n⚠️️  警告：本次将永久删除总计 {total_to_delete} 个图像文件，此操作不可恢复！")
    answer = input("❓ 确认执行删除？(输入 yes 确认，其他任意键取消): ").strip().lower()
    return answer == "yes"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="🚢 船舶图像批量筛选工具：按文件大小保留每个类别最大的 N 个图像。"
    )
    parser.add_argument(
        "path", nargs="?", default=None,
        help="工作目录路径（包含各船舶类别子文件夹）。留空则交互式输入。",
    )
    parser.add_argument(
        "-k", "--keep", type=int, default=50,
        help="每个类别保留的最大文件数量（默认 50）。",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="试运行模式：只显示将删除的文件，不真正删除。",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="详细输出每个被删除的文件名。",
    )
    parser.add_argument(
        "-y", "--yes", action="store_true",
        help="跳过二次确认，直接执行（请谨慎使用）。",
    )
    args = parser.parse_args(argv)

    # ---- 1. 获取并校验工作目录 ----
    work_dir = args.path
    while not work_dir:
        work_dir = input("📂 请输入工作目录路径: ").strip()
        if not work_dir:
            print("  ⚠️  路径不能为空，请重新输入。")

    if not os.path.isdir(work_dir):
        print(f"❌ 路径不存在或不是目录：{work_dir}")
        return EXIT_BAD_PATH

    keep = args.keep
    if keep < 1:
        print(f"❌ 保留数量必须 ≥ 1，当前为 {keep}")
        return EXIT_BAD_PATH

    print(f"\n🚀 启动筛选任务")
    print(f"📁 工作目录 : {work_dir}")
    print(f"🔢 每类保留 : 最大的 {keep} 个文件")
    print(f"🧪 模式     : {'试运行（不删除）' if args.dry_run else '正式执行'}")

    # ---- 2. 获取类别子文件夹 ----
    try:
        sub_dirs = sorted(
            d for d in os.listdir(work_dir)
            if os.path.isdir(os.path.join(work_dir, d))
        )
    except OSError as e:
        print(f"❌ 无法列出工作目录内容：{e}")
        return EXIT_BAD_PATH

    if not sub_dirs:
        print("🟡 工作目录下未找到任何子文件夹，任务结束。")
        return EXIT_OK

    print(f"🗂️  检测到 {len(sub_dirs)} 个类别子文件夹：{', '.join(sub_dirs)}\n")

    # ---- 3. 单类别统计，用于最终确认 ----
    plan = []  # [(category_path, to_delete_count)]
    total_to_delete = 0
    for d in sub_dirs:
        cat_path = os.path.join(work_dir, d)
        try:
            images = collect_image_files(cat_path)
        except OSError:
            images = []
        to_delete = max(0, len(images) - keep)
        plan.append((cat_path, to_delete))
        total_to_delete += to_delete

    # ---- 4. 危险操作确认 ----
    if not args.dry_run and not args.yes:
        if not confirm_deletion(total_to_delete):
            print("🛑 已取消操作，未删除任何文件。")
            return EXIT_USER_ABORT

    # ---- 5. 逐个类别处理（异常隔离） ----
    print("\n" + "=" * 50)
    grand = {"total": 0, "kept": 0, "deleted": 0, "errors": 0}
    for idx, (cat_path, _) in enumerate(plan, start=1):
        print(f"\n[{idx}/{len(plan)}] 📦 处理类别：{os.path.basename(cat_path)}")
        try:
            stats = process_category(cat_path, keep, args.dry_run, args.verbose)
        except Exception as e:  # 兜底：单类别异常不影响整体
            print(f"  💥 处理该类别时发生未预期错误：{e}")
            grand["errors"] += 1
            continue
        grand["total"] += stats["total"]
        grand["kept"] += stats["kept"]
        grand["deleted"] += stats["deleted"]
        grand["errors"] += stats["errors"]

    # ---- 6. 汇总 ----
    print("\n" + "=" * 50)
    print("📈 任务汇总")
    print(f"  🗂️  类别数   : {len(plan)}")
    print(f"  🖼️  图像总数 : {grand['total']}")
    print(f"  ✅ 保留数量 : {grand['kept']}")
    print(f"  🗑️  删除数量 : {grand['deleted']}")
    if grand["errors"]:
        print(f"  ⚠️  错误次数 : {grand['errors']}")
    print("🎉 任务完成！" if grand["errors"] == 0 else "⚠️  任务完成，但存在错误，请检查上方日志。")

    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n🛑 用户中断，程序退出。")
        sys.exit(EXIT_USER_ABORT)
