#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚢 ShipLoRAHub 批量文件重命名工具
=================================
针对工作目录下的 20 类船舶类别子文件夹，逐个处理每个子类中的
`few_shot_support` 文件夹，将文件名按规则去除前缀。

重命名规则：
    原始文件名形如  `5_AircraftCarriers__Ship_Image_2b7142bde5_29901569.png`
    去除第一个 `__`（双下划线）及其之前的所有内容，
    得到           `Ship_Image_2b7142bde5_29901569.png`

设计特点：
    ✅ 支持用户输入工作目录
    ✅ 按子类文件夹顺序逐个处理
    ✅ 重命名前预览，需用户确认
    ✅ 冲突检测 / 错误隔离 / 友好 emoji 交互
    ✅ 全过程异常捕获，单文件失败不影响整体
"""

import os
import sys


# ------------------------------------------------------------------
# 🎨 交互辅助
# ------------------------------------------------------------------
def log_info(msg):
    print(f"ℹ️  {msg}")


def log_ok(msg):
    print(f"✅ {msg}")


def log_warn(msg):
    print(f"⚠️  {msg}")


def log_err(msg):
    print(f"❌ {msg}")


def log_step(msg):
    print(f"\n🔹 {msg}")


# ------------------------------------------------------------------
# 🔧 核心：根据规则生成新文件名
# ------------------------------------------------------------------
def generate_new_name(old_name: str) -> str:
    """
    去除文件名中第一个 '__' 及其之前的内容。
    若不存在 '__'，则视为无需重命名，返回原文件名。

    例如：
        5_AircraftCarriers__Ship_Image_2b7142bde5_29901569.png
        -> Ship_Image_2b7142bde5_29901569.png
    """
    if "__" in old_name:
        # 仅以第一个 '__' 为分隔符，保留其后的所有内容
        return old_name.split("__", 1)[1]
    return old_name


# ------------------------------------------------------------------
# 📂 处理单个 few_shot_support 文件夹
# ------------------------------------------------------------------
def process_few_shot_folder(few_shot_dir: str, preview: bool = True):
    """
    遍历 few_shot_support 文件夹（递归）下的所有文件并重命名。
    返回本次操作统计：(renamed_count, skipped_count, error_count)
    """
    renamed = skipped = error = 0
    plan = []  # 待执行的重命名计划 [(old_path, new_path, new_name)]

    # 递归遍历，确保子目录中的文件也能被处理
    for root, _dirs, files in os.walk(few_shot_dir):
        for fname in files:
            old_path = os.path.join(root, fname)
            new_name = generate_new_name(fname)

            # 文件名未变化，无需重命名
            if new_name == fname:
                skipped += 1
                continue

            new_path = os.path.join(root, new_name)

            # 冲突检测：目标文件已存在且不是同一文件
            if os.path.exists(new_path) and os.path.abspath(new_path) != os.path.abspath(old_path):
                log_warn(f"跳过（目标已存在）: {fname} -> {new_name}")
                error += 1
                continue

            plan.append((old_path, new_path, fname, new_name))

    if not plan:
        log_info("该文件夹下没有需要重命名的文件。")
        return renamed, skipped, error

    # 预览
    if preview:
        log_step(f"📋 预览：将重命名 {len(plan)} 个文件")
        for old_path, new_path, fname, new_name in plan:
            print(f"   🔸 {fname}\n      ➡️  {new_name}")

    # 执行重命名
    for old_path, new_path, fname, new_name in plan:
        try:
            os.rename(old_path, new_path)
            renamed += 1
            if not preview:
                log_ok(f"{fname} ➡️ {new_name}")
        except OSError as e:
            error += 1
            log_err(f"重命名失败: {fname} （{e}）")

    return renamed, skipped, error


# ------------------------------------------------------------------
# 🚀 主流程
# ------------------------------------------------------------------
def main():
    print("=" * 60)
    print("🚢  ShipLoRAHub 批量重命名工具  🚢")
    print("=" * 60)

    # 1️⃣ 获取并校验工作目录
    work_dir = input("\n📁 请输入工作目录路径（含 20 类船舶子文件夹）：\n> ").strip()
    # 去除可能的引号
    work_dir = work_dir.strip('"').strip("'")

    if not work_dir:
        log_err("未输入路径，程序退出。")
        sys.exit(1)

    if not os.path.isdir(work_dir):
        log_err(f"路径不存在或不是文件夹：{work_dir}")
        sys.exit(1)

    log_ok(f"工作目录已确认：{work_dir}")

    # 2️⃣ 扫描子类文件夹（仅顶层一级子目录）
    sub_dirs = sorted(
        [d for d in os.listdir(work_dir)
         if os.path.isdir(os.path.join(work_dir, d))]
    )

    if not sub_dirs:
        log_warn("工作目录下未找到任何子文件夹。")
        sys.exit(0)

    log_info(f"共发现 {len(sub_dirs)} 个子类文件夹，将按顺序逐个处理。")

    # 3️⃣ 预览模式确认
    confirm = input("\n🔍 是否先以“预览模式”查看将要进行的重命名？(Y/n)：").strip().lower()
    preview = confirm != "n"

    # 4️⃣ 顺序处理每个子类
    total_renamed = total_skipped = total_error = 0
    processed_categories = 0

    for idx, sub in enumerate(sub_dirs, start=1):
        sub_path = os.path.join(work_dir, sub)
        few_shot_dir = os.path.join(sub_path, "few_shot_support")

        print("\n" + "-" * 60)
        log_step(f"[{idx}/{len(sub_dirs)}] 处理子类：{sub}")

        if not os.path.isdir(few_shot_dir):
            log_warn(f"未找到 few_shot_support 文件夹，已跳过该子类。")
            continue

        try:
            r, s, e = process_few_shot_folder(few_shot_dir, preview=preview)
        except Exception as ex:
            log_err(f"处理该子类时发生异常：{ex}")
            e = 1
            r = s = 0

        total_renamed += r
        total_skipped += s
        total_error += e
        processed_categories += 1

        log_ok(f"本类完成：重命名 {r} 个，跳过 {s} 个，异常 {e} 个。")

    # 5️⃣ 汇总
    print("\n" + "=" * 60)
    log_step("📊 处理汇总")
    print(f"   🗂  实际处理子类数 : {processed_categories}/{len(sub_dirs)}")
    print(f"   ✏️  成功重命名     : {total_renamed}")
    print(f"   ⏭  无需重命名     : {total_skipped}")
    print(f"   ❌ 异常/冲突       : {total_error}")
    print("=" * 60)

    if total_error > 0:
        log_warn("存在异常或冲突，请检查上方日志。")
    else:
        log_ok("全部处理完成，无异常！🎉")

    input("\n🎯 按 Enter 键退出程序...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_warn("用户中断，程序退出。")
        sys.exit(0)
    except Exception as exc:  # 兜底，避免崩溃
        log_err(f"程序发生未预期错误：{exc}")
        sys.exit(1)
