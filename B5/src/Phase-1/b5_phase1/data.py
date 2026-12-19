from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .config import Phase1Config
from .hashing import sha256_file, sha256_json, sha256_text


@dataclass(frozen=True)
class ClassSpec:
    """只读 manifest 中的类别与架构字段，不打开任何专家 LoRA 权重。"""

    expert_id: int
    class_id: int
    class_name: str
    rank: int | None
    alpha: float | None
    lora_format: str
    network_module: str
    target_architecture: str
    module_types: tuple[str, ...]
    input_block_range: tuple[int, int] | None
    middle_block_range: tuple[int, int] | None
    output_block_range: tuple[int, int] | None
    training_resolution: tuple[int, int] | None


@dataclass
class SupportPair:
    stem: str
    image_path: Path
    prompt_path: Path
    prompt: str
    prompt_sha256: str
    image_sha256: str
    raw_width: int
    raw_height: int
    raw_mode: str
    processed_width: int
    processed_height: int
    crop_left: int
    crop_top: int
    pad_left: int
    pad_top: int


def load_class_manifest(cfg: Phase1Config) -> list[ClassSpec]:
    """读取 manifest.json 的 class_name / 架构字段。禁止加载 .safetensors。"""
    path = Path(cfg.lora_manifest)
    if not path.is_file():
        raise FileNotFoundError(f"找不到类别映射表: {path}")
    if path.suffix.lower() == ".safetensors":
        raise RuntimeError("B5 禁止把专家 LoRA 权重当作 manifest 读取")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"LoRA manifest 为空或格式错误: {path}")

    classes: list[ClassSpec] = []
    seen: set[str] = set()
    for item in payload:
        class_name = str(item["class_name"])
        if class_name in seen:
            raise ValueError(f"manifest 中 class_name 重复: {class_name}")
        seen.add(class_name)
        groups = item.get("target_module_groups") or {}
        module_types = tuple(str(x) for x in groups.get("module_types", ()))
        ranges = item.get("block_ranges") or {}
        reso = item.get("training_resolution")
        classes.append(
            ClassSpec(
                expert_id=int(item.get("expert_id", item.get("class_id", len(classes) + 1))),
                class_id=int(item.get("class_id", item.get("expert_id", len(classes) + 1))),
                class_name=class_name,
                rank=item.get("rank"),
                alpha=item.get("alpha"),
                lora_format=str(item.get("lora_format", "")),
                network_module=str(item.get("network_module", "")),
                target_architecture=str(item.get("target_architecture", "")),
                module_types=module_types,
                input_block_range=_optional_pair(ranges.get("input_blocks")),
                middle_block_range=_optional_pair(ranges.get("middle_block")),
                output_block_range=_optional_pair(ranges.get("output_blocks")),
                training_resolution=_optional_pair(reso),
            )
        )
    classes.sort(key=lambda c: c.class_id)
    return classes


def _optional_pair(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    seq = list(value)
    if len(seq) != 2:
        return None
    return int(seq[0]), int(seq[1])


def discover_classes(cfg: Phase1Config) -> list[str]:
    names = sorted(p.name for p in cfg.data_root.iterdir() if p.is_dir())
    if not names:
        raise FileNotFoundError(f"数据根目录下没有类别文件夹: {cfg.data_root}")
    return names


def class_by_name(classes: list[ClassSpec], class_name: str) -> ClassSpec:
    mapping = {item.class_name: item for item in classes}
    if class_name not in mapping:
        raise KeyError(f"目标类别 {class_name} 在 manifest.json 中没有精确映射，禁止模糊匹配")
    return mapping[class_name]


def _list_images(folder: Path, extensions: Iterable[str]) -> list[Path]:
    allowed = {ext.lower() for ext in extensions}
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in allowed]
    files.sort(key=lambda p: p.name)
    return files


def to_rgb_on_white(image: Image.Image, pad_color: tuple[int, int, int]) -> Image.Image:
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGB", rgba.size, pad_color)
    background.paste(rgba, mask=rgba.split()[-1])
    return background


def fit_canvas(
    image: Image.Image,
    width: int,
    height: int,
    pad_color: tuple[int, int, int],
    crop_mode: str = "center",
) -> tuple[Image.Image, dict[str, int]]:
    """只裁剪或白边填充，不缩放。奇数余量放在右/下侧。"""
    if crop_mode != "center":
        raise ValueError(f"不支持的 crop_mode: {crop_mode}")

    image = to_rgb_on_white(image, pad_color)
    raw_w, raw_h = image.size
    crop_left = crop_top = pad_left = pad_top = 0

    if raw_h > height:
        crop_top = (raw_h - height) // 2
        image = image.crop((0, crop_top, raw_w, crop_top + height))
    elif raw_h < height:
        pad_top = (height - raw_h) // 2
        canvas = Image.new("RGB", (raw_w, height), pad_color)
        canvas.paste(image, (0, pad_top))
        image = canvas

    cur_w, cur_h = image.size
    if cur_w > width:
        crop_left = (cur_w - width) // 2
        image = image.crop((crop_left, 0, crop_left + width, cur_h))
    elif cur_w < width:
        pad_left = (width - cur_w) // 2
        canvas = Image.new("RGB", (width, height), pad_color)
        canvas.paste(image, (pad_left, 0))
        image = canvas

    if image.size != (width, height):
        raise RuntimeError(f"画布拟合失败: got {image.size}, expected {(width, height)}")
    return image, {
        "raw_width": raw_w,
        "raw_height": raw_h,
        "crop_left": crop_left,
        "crop_top": crop_top,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "processed_width": width,
        "processed_height": height,
    }


def prepend_trigger(prompt: str, trigger: str) -> str:
    text = (prompt or "").strip()
    if not text:
        raise ValueError("Support 文本为空，无法追加触发词")
    first = text.split(",", 1)[0].strip()
    if first == trigger:
        return text
    return f"{trigger}, {text}"


def load_support_pairs(cfg: Phase1Config, class_name: str) -> list[SupportPair]:
    folder = cfg.data_root / class_name / cfg.support_dirname
    if not folder.is_dir():
        raise FileNotFoundError(f"缺少 Support 目录: {folder}")

    images = _list_images(folder, cfg.image_extensions)
    pairs: list[SupportPair] = []
    for image_path in images:
        prompt_path = image_path.with_suffix(".txt")
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Support 图像缺少同名文本: {prompt_path}")
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError(f"Support 文本为空: {prompt_path}")
        with Image.open(image_path) as raw:
            raw.load()
            processed, geom = fit_canvas(
                raw,
                width=cfg.canvas_width,
                height=cfg.canvas_height,
                pad_color=cfg.pad_color,
                crop_mode=cfg.crop_mode,
            )
            raw_mode = raw.mode
        del processed
        pairs.append(
            SupportPair(
                stem=image_path.stem,
                image_path=image_path,
                prompt_path=prompt_path,
                prompt=prompt,
                prompt_sha256=sha256_text(prompt),
                image_sha256=sha256_file(image_path),
                raw_width=int(geom["raw_width"]),
                raw_height=int(geom["raw_height"]),
                raw_mode=raw_mode,
                processed_width=int(geom["processed_width"]),
                processed_height=int(geom["processed_height"]),
                crop_left=int(geom["crop_left"]),
                crop_top=int(geom["crop_top"]),
                pad_left=int(geom["pad_left"]),
                pad_top=int(geom["pad_top"]),
            )
        )

    extra_txt = [
        p for p in folder.glob("*.txt")
        if p.stem not in {pair.stem for pair in pairs}
    ]
    if extra_txt:
        names = ", ".join(p.name for p in extra_txt)
        raise ValueError(f"{class_name} 存在未配对的 Support 文本: {names}")
    if len(pairs) != cfg.n_shots:
        raise ValueError(
            f"{class_name} Support 数量为 {len(pairs)}，协议要求 {cfg.n_shots}"
        )
    return pairs


def list_side_files(folder: Path, pattern: str) -> list[dict[str, str]]:
    if not folder.is_dir():
        return []
    records = []
    for path in sorted(folder.glob(pattern)):
        if path.is_file():
            records.append({"name": path.name, "sha256": sha256_file(path)})
    return records


def build_fold_input_manifest(
    cfg: Phase1Config,
    spec: ClassSpec,
    support: list[SupportPair],
) -> dict[str, Any]:
    class_name = spec.class_name
    class_dir = cfg.data_root / class_name
    prompts = list_side_files(class_dir / cfg.prompts_dirname, "*.txt")
    gt = list_side_files(class_dir / cfg.gt_dirname, "*.png")
    payload = {
        "fold_id": class_name,
        "target_class": class_name,
        "trigger_word": class_name,
        "class_id": spec.class_id,
        "expert_bank_loaded": False,
        "support_dir": str(class_dir / cfg.support_dirname),
        "support": [
            asdict(item) | {
                "image_path": str(item.image_path),
                "prompt_path": str(item.prompt_path),
            }
            for item in support
        ],
        "test_prompts_inventoried_not_used_for_training": {
            "dir": str(class_dir / cfg.prompts_dirname),
            "count": len(prompts),
            "files": prompts,
        },
        "ground_truth_inventoried_not_used_for_training": {
            "dir": str(class_dir / cfg.gt_dirname),
            "count": len(gt),
            "files": gt,
        },
    }
    for item in payload["support"]:
        item.pop("prompt", None)
    return payload


def support_manifest_sha256(manifest: dict[str, Any]) -> str:
    support_view = {
        "fold_id": manifest["fold_id"],
        "class_id": manifest["class_id"],
        "support": manifest["support"],
        "expert_bank_loaded": False,
    }
    return sha256_json(support_view)


def build_data_inventory(cfg: Phase1Config, classes: list[ClassSpec]) -> dict[str, Any]:
    folder_names = discover_classes(cfg)
    class_names = [item.class_name for item in classes]
    missing_in_data = [name for name in class_names if name not in folder_names]
    missing_in_manifest = [name for name in folder_names if name not in set(class_names)]
    folds = []
    for class_name in class_names:
        if class_name not in folder_names:
            folds.append({
                "class_name": class_name,
                "status": "missing_folder",
                "n_support": 0,
            })
            continue
        support = load_support_pairs(cfg, class_name)
        class_dir = cfg.data_root / class_name
        folds.append({
            "class_name": class_name,
            "class_id": class_by_name(classes, class_name).class_id,
            "n_support": len(support),
            "support_stems": [p.stem for p in support],
            "n_test_prompts": len(list_side_files(class_dir / cfg.prompts_dirname, "*.txt")),
            "n_ground_truth": len(list_side_files(class_dir / cfg.gt_dirname, "*.png")),
        })
    return {
        "data_root": str(cfg.data_root),
        "n_classes": len(folder_names),
        "classes": folder_names,
        "manifest_classes": class_names,
        "missing_class_folders": missing_in_data,
        "missing_manifest_entries": missing_in_manifest,
        "expert_bank_loaded": False,
        "folds": folds,
    }


def assert_ready_for_training(inventory: dict[str, Any], cfg: Phase1Config) -> None:
    problems: list[str] = []
    if inventory["missing_class_folders"]:
        problems.append(f"数据目录缺少类别: {inventory['missing_class_folders']}")
    if inventory["missing_manifest_entries"]:
        problems.append(f"manifest 缺少类别: {inventory['missing_manifest_entries']}")
    for fold in inventory["folds"]:
        if fold.get("n_support") != cfg.n_shots:
            problems.append(f"{fold.get('class_name')} Support={fold.get('n_support')}")
    if problems:
        raise RuntimeError("数据/映射检查失败: " + " | ".join(problems))
