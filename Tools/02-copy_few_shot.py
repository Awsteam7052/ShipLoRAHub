#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚢 ShipLoRAHub - 分类批量图像文本对复制工具
================================================
功能：将每个船舶类别文件夹中，按图像大小排序后的前 N 对图像-文本对，
      复制到目标目录对应类别下的 few_shot_support 文件夹中。

假设说明（可按需调整）：
  - "图像大小" 默认使用 **文件体积（字节数）** 进行排序；
    如需按像素分辨率排序，可修改 SORT_BY 常量。
  - 图像与文本通过 **相同文件名 + 不同后缀** 匹配。
"""

import os
import shutil
import sys

# ====================== ⚙️ 可配置参数 ======================
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff"}
TEXT_EXTS = {".txt", ".caption", ".text", ".json", ".md"}
TOP_N = 5                       # 每类搬运的前 N 对
SORT_BY = "size"                # "size"=文件体积(字节) | "pixels"=像素数(w*h)
SUPPORT_DIR_NAME = "few_shot_support"
RECURSIVE = True                # True=递归遍历子文件夹下所有层级；False=仅当前层级
# ==========================================================


def emoji_print(msg: str) -> None:
    """统一打印，带 emoji 前缀由调用处提供。"""
    print(msg)


def get_input_path(prompt: str) -> str:
    """交互式获取一个存在的目录路径。"""
    while True:
        path = input(prompt).strip().strip('"').strip("'")
        if not path:
            emoji_print("⚠️ 路径不能为空，请重新输入。")
            continue
        if not os.path.isdir(path):
            emoji_print(f"⚠️ 路径不存在或不是文件夹：{path}")
            continue
        return os.path.abspath(path)


def get_category_folders(root: str) -> list:
    """读取 root 下的一级子文件夹，作为类别文件夹。"""
    folders = []
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        if os.path.isdir(full):
            folders.append((name, full))
    return folders


def image_pixel_count(path: str) -> int:
    """尝试读取图像像素数(w*h)，失败返回 -1。"""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.width * im.height
    except Exception:
        return -1


def _build_text_index(category_dir: str, recursive: bool) -> dict:
    """
    建立 文件名stem -> 文本路径 的索引，供快速匹配图像对应的文本。
    同目录优先；recursive=True 时遍历所有子层级。
    """
    text_index = {}
    if recursive:
        for dirpath, _, filenames in os.walk(category_dir):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext in TEXT_EXTS:
                    stem = os.path.splitext(fn)[0]
                    text_index.setdefault(stem, os.path.join(dirpath, fn))
    else:
        for entry in os.listdir(category_dir):
            fpath = os.path.join(category_dir, entry)
            if os.path.isfile(fpath):
                ext = os.path.splitext(entry)[1].lower()
                if ext in TEXT_EXTS:
                    stem = os.path.splitext(entry)[0]
                    text_index.setdefault(stem, fpath)
    return text_index


def collect_pairs(category_dir: str, recursive: bool) -> list:
    """
    收集 (img_path, text_path_or_None, sort_key) 三元组。
      - img_path:    图像完整路径
      - text_path:   匹配到的文本路径（若无则 None）
      - sort_key:    排序键（文件体积/像素数）
    排序键根据 SORT_BY 决定。
    """
    text_index = _build_text_index(category_dir, recursive)

    # 收集所有图像文件
    img_files = []
    if recursive:
        for dirpath, _, filenames in os.walk(category_dir):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext in IMAGE_EXTS:
                    img_files.append(os.path.join(dirpath, fn))
    else:
        for entry in os.listdir(category_dir):
            fpath = os.path.join(category_dir, entry)
            if os.path.isfile(fpath) and os.path.splitext(entry)[1].lower() in IMAGE_EXTS:
                img_files.append(fpath)

    pairs = []
    for fpath in img_files:
        stem = os.path.splitext(os.path.basename(fpath))[0]
        # 优先同目录查找文本，否则回退到索引中任意位置
        text_path = None
        for t_ext in TEXT_EXTS:
            cand = os.path.join(os.path.dirname(fpath), stem + t_ext)
            if os.path.isfile(cand):
                text_path = cand
                break
        if text_path is None:
            text_path = text_index.get(stem)

        # 计算排序键
        try:
            if SORT_BY == "pixels":
                key = image_pixel_count(fpath)
                if key < 0:
                    key = os.path.getsize(fpath)
            else:
                key = os.path.getsize(fpath)
        except OSError:
            key = -1
        pairs.append((fpath, text_path, key))
    return pairs


def verify_pair(dst_img: str, dst_txt) -> tuple:
    """
    校验单对复制结果（基于目标路径）。
    返回 (是否成功, 说明)。
    """
    base = os.path.basename(dst_img)
    if not (os.path.isfile(dst_img) and os.path.getsize(dst_img) > 0):
        return False, f"图像缺失或为空: {base}"

    if dst_txt:
        base_t = os.path.basename(dst_txt)
        if not (os.path.isfile(dst_txt) and os.path.getsize(dst_txt) > 0):
            return False, f"文本缺失或为空: {base_t}"
    return True, "OK"


def process_category(cat_name: str, src_cat_dir: str, dst_cat_dir: str, recursive: bool) -> dict:
    """
    处理单个类别：
      1. 收集图像-文本对（支持递归）
      2. 按大小排序取前 TOP_N
      3. 扁平复制到 dst_cat_dir/few_shot_support（不保留原目录结构，自动去重）
      4. 校验并返回报告字典
    """
    report = {
        "category": cat_name,
        "total_images": 0,
        "paired": 0,
        "unpaired_images": 0,
        "copied": 0,
        "verified_ok": 0,
        "failed": [],
    }

    pairs = collect_pairs(src_cat_dir, recursive)
    report["total_images"] = len(pairs)
    report["paired"] = sum(1 for _, t, _, _ in pairs if t)
    report["unpaired_images"] = sum(1 for _, t, _, _ in pairs if not t)

    if not pairs:
        emoji_print(f"   🟡 该类别下未发现图像文件，跳过。")
        return report

    # 排序：按 key 降序（从大到小），取前 TOP_N
    pairs.sort(key=lambda x: x[2], reverse=True)
    top_pairs = pairs[:TOP_N]

    support_dir = os.path.join(dst_cat_dir, SUPPORT_DIR_NAME)
    try:
        os.makedirs(support_dir, exist_ok=True)
    except OSError as e:
        emoji_print(f"   ❌ 无法创建目标文件夹 {support_dir}: {e}")
        report["failed"].append(f"创建目录失败: {support_dir}")
        return report

    for img_path, txt_path, _, _ in top_pairs:
        # 扁平复制：仅保留原始文件名，放入 few_shot_support（同名冲突自动加数字后缀避免覆盖）
        try:
            dst_img = _unique_dest(support_dir, os.path.basename(img_path))
            shutil.copy2(img_path, dst_img)
            dst_txt = None
            if txt_path:
                dst_txt = _unique_dest(support_dir, os.path.basename(txt_path))
                shutil.copy2(txt_path, dst_txt)
            report["copied"] += 1
        except Exception as e:
            report["failed"].append(f"复制失败 {os.path.basename(img_path)}: {e}")
            continue

        ok, note = verify_pair(dst_img, dst_txt)
        if ok:
            report["verified_ok"] += 1
        else:
            report["failed"].append(note)

    return report


def _unique_dest(support_dir: str, base: str) -> str:
    """
    生成 support_dir 下不冲突的目标路径（扁平放置，仅保留原始文件名）。
    优先使用 base；若已存在则追加数字后缀避免覆盖。
    """
    path = os.path.join(support_dir, base)
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(base)
    i = 1
    while True:
        cand = os.path.join(support_dir, f"{stem}_{i}{ext}")
        if not os.path.exists(cand):
            return cand
        i += 1


def print_report(report: dict) -> None:
    cat = report["category"]
    if report["failed"]:
        emoji_print(f"   📋 报告 [{cat}]：")
        emoji_print(f"      🖼️ 图像总数: {report['total_images']} | "
                    f"成对: {report['paired']} | 无文本: {report['unpaired_images']}")
        emoji_print(f"      ✅ 已复制: {report['copied']} | 校验通过: {report['verified_ok']}")
        for f in report["failed"]:
            emoji_print(f"      ❌ {f}")
    else:
        emoji_print(f"   📋 报告 [{cat}] ✅ 全部成功："
                    f"复制 {report['copied']} 对，校验通过 {report['verified_ok']} 对。")


def main() -> None:
    emoji_print("🚢 欢迎使用 ShipLoRAHub 分类批量复制工具 🚢")
    emoji_print("📌 该工具将每个船舶类别中按图像大小排序的前 "
                f"{TOP_N} 对图像-文本对，复制到目标目录对应类别的 "
                f"`{SUPPORT_DIR_NAME}` 文件夹中。")
    emoji_print(f"🔧 当前模式：递归查找 = {'开启 🔁' if RECURSIVE else '关闭 📁（仅当前层级）'}\n")

    # 1 & 6. 输入源/目标工作目录
    src_root = get_input_path("📂 请输入【源工作目录】路径（含20类船舶子文件夹）: ")
    dst_root = get_input_path("📂 请输入【目标工作目录】路径（含20类船舶子文件夹）: ")

    # 2. 记录每个子类文件夹名称
    src_cats = get_category_folders(src_root)
    dst_cats = get_category_folders(dst_root)

    if not src_cats:
        emoji_print("❌ 源目录下未找到任何子文件夹，程序退出。")
        sys.exit(1)

    emoji_print(f"\n🔍 源目录共发现 {len(src_cats)} 个类别子文件夹：")
    for name, _ in src_cats:
        emoji_print(f"   • {name}")

    # 校验目标目录是否包含对应类别（宽松：仅提示，不影响执行）
    dst_names = {n for n, _ in dst_cats}
    missing = [n for n, _ in src_cats if n not in dst_names]
    if missing:
        emoji_print(f"\n⚠️ 目标目录中缺少以下类别（将自动创建）: {missing}")
    else:
        emoji_print(f"\n✅ 目标目录包含全部 {len(src_cats)} 个对应类别。")

    emoji_print("\n🚀 开始按类别顺序执行...\n")

    # 9. 以每个子类文件夹为单位，顺序执行
    overall = {"processed": 0, "total_copied": 0, "total_failed": 0}
    for idx, (cat_name, src_cat_dir) in enumerate(src_cats, start=1):
        emoji_print(f"🔹 [{idx}/{len(src_cats)}] 正在处理类别：{cat_name}")
        dst_cat_dir = os.path.join(dst_root, cat_name)
        try:
            os.makedirs(dst_cat_dir, exist_ok=True)
        except OSError as e:
            emoji_print(f"   ❌ 无法创建目标类别目录 {dst_cat_dir}: {e}")
            continue

        report = process_category(cat_name, src_cat_dir, dst_cat_dir, RECURSIVE)
        # 10. 每个子类执行完毕，校验并打印报告
        print_report(report)

        overall["processed"] += 1
        overall["total_copied"] += report["copied"]
        overall["total_failed"] += len(report["failed"])
        emoji_print("")  # 空行分隔

    emoji_print("🎉 全部类别处理完成！汇总：")
    emoji_print(f"   📦 已处理类别数: {overall['processed']}/{len(src_cats)}")
    emoji_print(f"   📤 累计复制图像-文本对: {overall['total_copied']}")
    emoji_print(f"   ⚠️ 累计失败/异常: {overall['total_failed']}")
    emoji_print("👋 程序结束，感谢使用！")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        emoji_print("\n🛑 用户中断，程序退出。")
        sys.exit(130)
    except Exception as e:
        emoji_print(f"\n💥 发生未预期错误：{e}")
        sys.exit(1)
