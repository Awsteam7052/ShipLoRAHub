#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚢 ShipLoRAHub - 分类批量图像文本对搬运工具
================================================
功能：按船舶类别，将源目录中按图像大小排序后的前 N 对图像文本对，
      复制进目标目录对应类别下的 ground_truth_images / Prompts 文件夹。

特性：
  ✅ 交互式输入（emoji 提示）
  ✅ 按文件大小 / 像素尺寸排序，支持升序 / 降序
  ✅ 同名不同后缀匹配图像与文本
  ✅ 逐类别顺序执行 + 执行后校验报告
  ✅ 健壮的异常处理与跳过错配
"""

import os
import sys
import shutil
import logging
from pathlib import Path

# ----------------------------- 配置区 -----------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff", ".tif"}
TEXT_EXTS = {".txt", ".caption", ".md", ".text", ".desc"}
REQUIRED_CATEGORIES_COUNT = 20  # 期望的船舶类别数量（仅做提示，不强制）

# 尝试导入 Pillow 用于读取像素尺寸；不可用时退化为文件大小排序
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def setup_logging() -> None:
    """配置日志输出到控制台与日志文件。"""
    log_path = Path(__file__).resolve().parent / "copy_image_text_pairs.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def print_banner() -> None:
    print("\n" + "=" * 60)
    print("  🚢  ShipLoRAHub 分类批量图像文本对搬运工具  🚢")
    print("=" * 60 + "\n")


def prompt_path(prompt_text: str) -> Path:
    """交互式获取一个目录路径，直到输入合法为止。"""
    while True:
        raw = input(f"{prompt_text} ").strip().strip('"').strip("'")
        if not raw:
            print("  ⚠️  路径不能为空，请重新输入。")
            continue
        p = Path(raw)
        if not p.exists():
            print(f"  ❌  路径不存在：{p}")
            print("       请检查路径是否正确（可直接复制资源管理器中的路径）。")
            continue
        if not p.is_dir():
            print(f"  ❌  该路径不是文件夹：{p}")
            continue
        return p


def prompt_int(prompt_text: str, default: int, minimum: int = 1) -> int:
    while True:
        raw = input(f"{prompt_text} [默认 {default}]: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
        except ValueError:
            print("  ⚠️  请输入一个整数。")
            continue
        if val < minimum:
            print(f"  ⚠️  数值需 ≥ {minimum}。")
            continue
        return val


def prompt_choice(prompt_text: str, options: dict) -> str:
    """options: {key: description}。返回被选中的 key。"""
    while True:
        print(f"\n{prompt_text}")
        for k, v in options.items():
            print(f"    {k}. {v}")
        choice = input("  请选择: ").strip()
        if choice in options:
            return choice
        print("  ⚠️  无效选项，请重新选择。")


def get_category_folders(work_dir: Path) -> list:
    """读取工作目录下所有子文件夹，作为类别目录。"""
    folders = sorted(
        [f for f in work_dir.iterdir() if f.is_dir()],
        key=lambda x: x.name.lower(),
    )
    return folders


def get_image_dimensions(image_path: Path):
    """返回 (width, height)，失败时返回 None。"""
    if not HAS_PIL:
        return None
    try:
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except Exception as e:
        logging.warning(f"读取尺寸失败 {image_path.name}: {e}")
        return None


def collect_pairs(
    category_dir: Path,
    sort_mode: str,
    order: str,
    recursive: bool = True,
) -> list:
    """
    收集类别目录下的图像-文本对，并按指定方式排序。

    当 recursive=True 时，会在子文件夹下递归寻找图像与文本；
    匹配键使用「相对父目录 + 文件名(无后缀)」，避免不同子目录
    下同名文件被错误配对。

    返回: [ (image_path, text_path_or_None, rel_parent), ... ] 已排序
          rel_parent 为相对类别目录的父路径（类别根目录时为 '.'）
    """
    # 1. 建立非图像文件按 key 的索引（用于文本匹配）
    #    key = (相对父目录字符串, 无后缀文件名 stem)
    text_index = {}
    image_files = []
    walker = category_dir.rglob("*") if recursive else category_dir.glob("*")

    for f in walker:
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        rel = f.relative_to(category_dir)
        if ext in IMAGE_EXTS:
            image_files.append((f, rel.parent))
        elif ext in TEXT_EXTS:
            text_index.setdefault((str(rel.parent), rel.stem), f)

    if not image_files:
        return []

    # 2. 构造配对
    pairs = []
    for img, rel_parent in image_files:
        key = (str(rel_parent), img.stem)
        txt = text_index.get(key)  # 可能 None（缺失文本）
        pairs.append((img, txt, rel_parent))

    # 3. 计算排序 key
    def sort_key(item):
        img, _, _ = item
        if sort_mode == "2" and HAS_PIL:  # 像素尺寸
            dims = get_image_dimensions(img)
            if dims:
                return dims[0] * dims[1]
            return 0
        # 默认：文件字节大小
        try:
            return img.stat().st_size
        except OSError:
            return 0

    reverse = (order == "1")  # 1 = 从大到小
    pairs.sort(key=sort_key, reverse=reverse)
    return pairs


def process_category(
    src_cat: Path,
    dst_cat: Path,
    top_n: int,
    sort_mode: str,
    order: str,
    recursive: bool = True,
) -> dict:
    """处理单个类别：排序 -> 搬运 -> 校验，返回报告字典。"""
    report = {
        "category": src_cat.name,
        "total_images": 0,
        "paired": 0,
        "copied_images": 0,
        "copied_texts": 0,
        "skipped_no_text": 0,
        "errors": 0,
        "missing_text_samples": [],
    }

    print(f"\n📂  开始处理类别：{src_cat.name}"
          f"（{'🔁 递归' if recursive else '📄 仅顶层'}）")
    pairs = collect_pairs(src_cat, sort_mode, order, recursive)
    report["total_images"] = len(pairs)

    if not pairs:
        print(f"  🈳  该类别下未发现图像文件，已跳过。")
        return report

    selected = pairs[:top_n]
    print(f"  🔢  目录下共 {len(pairs)} 对，本次选取前 {len(selected)} 对搬运。")

    # 平铺复制：所有图像 -> ground_truth_images/，文本 -> Prompts/
    # 保留原始文件名（不修改原名）；仅当发生同名冲突时追加序号防覆盖，
    # 以保证图像与其文本始终使用同一目标文件名，维持配对关系。
    dst_img_dir = dst_cat / "ground_truth_images"
    dst_txt_dir = dst_cat / "Prompts"
    try:
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_txt_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"  ❌  创建目标文件夹失败：{e}")
        report["errors"] += 1
        return report

    used_names = set()  # 已占用的目标文件名，用于同名防重

    def safe_name(original_name: str) -> str:
        """保留原始文件名；仅同名冲突时追加序号避免覆盖。"""
        name = original_name
        n = 1
        while name in used_names:
            p = Path(original_name)
            name = f"{p.stem}_{n}{p.suffix}"
            n += 1
        used_names.add(name)
        return name

    for img, txt, rel_parent in selected:
        img_dst_name = safe_name(img.name)

        # 复制图像
        try:
            shutil.copy2(img, dst_img_dir / img_dst_name)
            report["copied_images"] += 1
        except OSError as e:
            logging.error(f"复制图像失败 {img}: {e}")
            report["errors"] += 1
            continue

        # 复制文本（若存在）
        if txt is not None:
            txt_dst_name = safe_name(txt.name)
            try:
                shutil.copy2(txt, dst_txt_dir / txt_dst_name)
                report["copied_texts"] += 1
                report["paired"] += 1
            except OSError as e:
                logging.error(f"复制文本失败 {txt}: {e}")
                report["errors"] += 1
        else:
            report["skipped_no_text"] += 1
            if len(report["missing_text_samples"]) < 5:
                report["missing_text_samples"].append(img.name)

    return report


def print_category_report(report: dict) -> None:
    """打印单个类别的校验报告。"""
    name = report["category"]
    ok = (report["errors"] == 0)
    status = "✅ 校验通过" if ok else "⚠️ 存在异常，请查看上方日志"

    print(f"\n{'─' * 50}")
    print(f"📋  类别报告：{name}  {status}")
    print(f"    🖼️  图像总数        : {report['total_images']}")
    print(f"    ✅  已复制图像       : {report['copied_images']}")
    print(f"    📝  已复制文本       : {report['copied_texts']}")
    print(f"    🔗  成功配对         : {report['paired']}")
    print(f"    ⚠️  缺文本跳过       : {report['skipped_no_text']}")
    print(f"    ❌  错误数           : {report['errors']}")
    if report["missing_text_samples"]:
        samples = ", ".join(report["missing_text_samples"][:3])
        print(f"    🔎  缺文本样例       : {samples} ...")
    print(f"{'─' * 50}")


def main() -> None:
    setup_logging()
    print_banner()

    # 1. 源工作目录
    src_root = prompt_path("📥  请输入【源工作目录】路径（含 20 类船舶子文件夹）：")

    # 2. 读取类别子文件夹
    src_cats = get_category_folders(src_root)
    if not src_cats:
        print("❌  源目录下没有任何子文件夹，程序终止。")
        sys.exit(1)
    print(f"\n🗂️  共检测到 {len(src_cats)} 个类别子文件夹：")
    for i, c in enumerate(src_cats, 1):
        print(f"    {i:2d}. {c.name}")
    if len(src_cats) != REQUIRED_CATEGORIES_COUNT:
        print(f"  ⚠️  期望 {REQUIRED_CATEGORIES_COUNT} 类，实际 {len(src_cats)} 类，"
              f"程序将继续处理全部检测到的类别。")

    # 3. 目标工作目录
    dst_root = prompt_path("📤  请输入【目标工作目录】路径（含 20 类船舶子文件夹）：")

    # 校验目标是否包含同名类别（允许缺失，缺失时自动创建）
    dst_cats_map = {c.name: c for c in get_category_folders(dst_root)}
    missing = [c.name for c in src_cats if c.name not in dst_cats_map]
    if missing:
        print(f"\n⚠️  目标目录中缺少以下类别文件夹（将自动创建）："
              f" {', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}")

    # 4. 参数选择
    top_n = prompt_int("🔢  每类搬运前多少对（图像大小排序）", default=50)
    sort_mode = prompt_choice(
        "📏  按什么方式排序？",
        {"1": "文件大小（字节）",
         "2": ("像素尺寸(宽×高)" if HAS_PIL else "像素尺寸(需Pillow，未安装将退化为文件大小)")},
    )
    order = prompt_choice(
        "⬇️  排序方向？",
        {"1": "从大到小（最大的前 N 对）", "2": "从小到大（最小的前 N 对）"},
    )
    recursive = prompt_choice(
        "🔍  是否递归子文件夹查找图像文本对？",
        {"1": "是，递归遍历所有子目录（推荐）", "2": "否，仅扫描类别根目录"},
    ) == "1"

    # 5. 逐类别顺序执行
    print(f"\n🚀  开始批量搬运（共 {len(src_cats)} 类）...\n")
    all_reports = []
    for src_cat in src_cats:
        # 目标类别目录：存在则复用，不存在则创建
        if src_cat.name in dst_cats_map:
            dst_cat = dst_cats_map[src_cat.name]
        else:
            dst_cat = dst_root / src_cat.name
            dst_cat.mkdir(parents=True, exist_ok=True)
            dst_cats_map[src_cat.name] = dst_cat

        report = process_category(
            src_cat, dst_cat, top_n, sort_mode, order, recursive
        )
        print_category_report(report)
        all_reports.append(report)

    # 6. 总报告
    total_pairs = sum(r["paired"] for r in all_reports)
    total_img = sum(r["copied_images"] for r in all_reports)
    total_txt = sum(r["copied_texts"] for r in all_reports)
    total_err = sum(r["errors"] for r in all_reports)
    print(f"\n{'=' * 60}")
    print(f"🎉  全部处理完成！总报告")
    print(f"    📁  处理类别数   : {len(all_reports)}")
    print(f"    🖼️  复制图像总数  : {total_img}")
    print(f"    📝  复制文本总数  : {total_txt}")
    print(f"    🔗  成功配对总数  : {total_pairs}")
    print(f"    ❌  错误总数      : {total_err}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⛔  用户中断，程序已退出。")
        sys.exit(0)
    except Exception as e:  # 顶层兜底，保证不裸崩
        logging.exception("程序发生未捕获异常：")
        print(f"\n💥  程序异常终止：{e}")
        sys.exit(1)
