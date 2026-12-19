from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .config import Phase1Config
from .hashing import sha256_file, sha256_json, sha256_text
from .noise import gen_seed


@dataclass(frozen=True)
class LoRAExpert:
    expert_id: int
    class_id: int
    class_name: str
    file_name: str
    path: Path
    sha256: str
    rank: int | None = None
    alpha: float | None = None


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


def load_lora_manifest(cfg: Phase1Config) -> list[LoRAExpert]:
    payload = json.loads(Path(cfg.lora_manifest).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"LoRA manifest 为空或格式错误: {cfg.lora_manifest}")

    experts: list[LoRAExpert] = []
    seen_classes: set[str] = set()
    seen_ids: set[int] = set()
    for item in payload:
        class_name = str(item["class_name"])
        file_name = str(item["file"])
        expert_id = int(item["expert_id"])
        if class_name in seen_classes:
            raise ValueError(f"manifest 中 class_name 重复: {class_name}")
        if expert_id in seen_ids:
            raise ValueError(f"manifest 中 expert_id 重复: {expert_id}")
        seen_classes.add(class_name)
        seen_ids.add(expert_id)
        path = cfg.lora_dir / file_name
        if not path.is_file():
            raise FileNotFoundError(f"manifest 指向的 LoRA 不存在: {path}")
        experts.append(
            LoRAExpert(
                expert_id=expert_id,
                class_id=int(item.get("class_id", expert_id)),
                class_name=class_name,
                file_name=file_name,
                path=path,
                sha256=sha256_file(path),
                rank=item.get("rank"),
                alpha=item.get("alpha"),
            )
        )
    experts.sort(key=lambda e: e.expert_id)
    return experts


def warn_rank_alpha(experts: list[LoRAExpert], cfg: Phase1Config) -> list[str]:
    notes: list[str] = []
    for expert in experts:
        if expert.rank is not None and int(expert.rank) != int(cfg.expected_rank):
            notes.append(f"{expert.class_name} rank={expert.rank} ≠ {cfg.expected_rank}")
        if expert.alpha is not None and abs(float(expert.alpha) - float(cfg.expected_alpha)) > 1e-6:
            notes.append(f"{expert.class_name} alpha={expert.alpha} ≠ {cfg.expected_alpha}")
    return notes


def discover_classes(cfg: Phase1Config) -> list[str]:
    if not cfg.data_root.is_dir():
        raise FileNotFoundError(f"数据根目录不存在: {cfg.data_root}")
    names = sorted(p.name for p in cfg.data_root.iterdir() if p.is_dir())
    if not names:
        raise FileNotFoundError(f"数据根目录下没有类别文件夹: {cfg.data_root}")
    return names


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
    """只裁剪或白边填充，不缩放。"""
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
    if len(pairs) < cfg.n_shots:
        raise ValueError(
            f"{class_name} Support 数量为 {len(pairs)}，协议要求至少 {cfg.n_shots}"
        )
    return pairs[: cfg.n_shots]


def list_side_files(folder: Path, pattern: str) -> list[dict[str, str]]:
    if not folder.is_dir():
        return []
    files = sorted(folder.glob(pattern))
    records = []
    for path in files:
        if not path.is_file():
            continue
        records.append({"name": path.name, "sha256": sha256_file(path)})
    return records


def build_fold_input_manifest(
    cfg: Phase1Config,
    class_name: str,
    support: list[SupportPair],
    excluded: LoRAExpert,
    candidates: list[LoRAExpert],
) -> dict[str, Any]:
    class_dir = cfg.data_root / class_name
    prompts = list_side_files(class_dir / cfg.prompts_dirname, "*.txt")
    gt = list_side_files(class_dir / cfg.gt_dirname, "*.png")
    payload = {
        "fold_id": class_name,
        "target_class": class_name,
        "support_dir": str(class_dir / cfg.support_dirname),
        "support": [
            asdict(item) | {
                "image_path": str(item.image_path),
                "prompt_path": str(item.prompt_path),
            }
            for item in support
        ],
        "test_prompts_inventoried_not_used_for_selection": {
            "dir": str(class_dir / cfg.prompts_dirname),
            "count": len(prompts),
            "files": prompts,
        },
        "ground_truth_inventoried_not_used_for_selection": {
            "dir": str(class_dir / cfg.gt_dirname),
            "count": len(gt),
            "files": gt,
        },
        "excluded_target_lora": {
            "class_name": excluded.class_name,
            "file": excluded.file_name,
            "sha256": excluded.sha256,
            "expert_id": excluded.expert_id,
            "class_id": excluded.class_id,
        },
        "candidates": [
            {
                "expert_id": e.expert_id,
                "class_id": e.class_id,
                "class_name": e.class_name,
                "file": e.file_name,
                "sha256": e.sha256,
            }
            for e in candidates
        ],
        "note": "阶段一不读 Test Prompt 正文，不解码 GT。",
    }
    for item in payload["support"]:
        item.pop("prompt", None)
    return payload


def support_manifest_sha256(manifest: dict[str, Any]) -> str:
    support_view = {
        "fold_id": manifest["fold_id"],
        "support": manifest["support"],
        "excluded_target_lora": manifest["excluded_target_lora"],
        "candidates": manifest["candidates"],
    }
    return sha256_json(support_view)


def candidates_for_fold(experts: list[LoRAExpert], target_class: str) -> tuple[LoRAExpert, list[LoRAExpert]]:
    mapping = {e.class_name: e for e in experts}
    if target_class not in mapping:
        raise KeyError(
            f"目标类别 {target_class} 在 manifest.json 中没有精确映射，禁止模糊匹配"
        )
    excluded = mapping[target_class]
    candidates = [e for e in experts if e.class_name != target_class]
    candidates.sort(key=lambda e: e.expert_id)
    return excluded, candidates


def expert_by_class(experts: list[LoRAExpert], class_name: str) -> LoRAExpert:
    mapping = {e.class_name: e for e in experts}
    if class_name not in mapping:
        raise KeyError(f"类别 {class_name} 在 manifest.json 中没有精确映射")
    return mapping[class_name]


def build_data_inventory(cfg: Phase1Config, experts: list[LoRAExpert]) -> dict[str, Any]:
    classes = discover_classes(cfg)
    expert_names = [e.class_name for e in experts]
    missing_in_data = [name for name in expert_names if name not in classes]
    missing_in_manifest = [name for name in classes if name not in set(expert_names)]
    folds = []
    for class_name in classes:
        support = load_support_pairs(cfg, class_name)
        class_dir = cfg.data_root / class_name
        folds.append({
            "class_name": class_name,
            "n_support": len(support),
            "support_stems": [p.stem for p in support],
            "n_test_prompts": len(list_side_files(class_dir / cfg.prompts_dirname, "*.txt")),
            "n_ground_truth": len(list_side_files(class_dir / cfg.gt_dirname, "*.png")),
        })
    return {
        "data_root": str(cfg.data_root),
        "n_classes": len(classes),
        "classes": classes,
        "n_loras": len(experts),
        "lora_classes": expert_names,
        "missing_class_folders": missing_in_data,
        "missing_manifest_entries": missing_in_manifest,
        "rank_alpha_notes": warn_rank_alpha(experts, cfg),
        "folds": folds,
    }


def assert_ready_for_loocv(inventory: dict[str, Any], cfg: Phase1Config) -> None:
    problems: list[str] = []
    if inventory["missing_class_folders"]:
        problems.append(f"数据目录缺少类别: {inventory['missing_class_folders']}")
    if inventory["missing_manifest_entries"]:
        problems.append(f"manifest 缺少类别: {inventory['missing_manifest_entries']}")
    if inventory["n_classes"] != inventory["n_loras"]:
        problems.append(
            f"类别数 {inventory['n_classes']} 与 LoRA 数 {inventory['n_loras']} 不一致"
        )
    n_experts = inventory["n_loras"]
    if n_experts - 1 != cfg.expected_candidate_count:
        problems.append(
            f"留一后候选数应为 {cfg.expected_candidate_count}，当前 n_lora-1={n_experts - 1}"
        )
    for fold in inventory["folds"]:
        name = fold["class_name"]
        if int(fold["n_support"]) != cfg.n_shots:
            problems.append(f"{name} Support={fold['n_support']}，要求 {cfg.n_shots}")
        if int(fold["n_test_prompts"]) != cfg.expected_prompts:
            problems.append(f"{name} Prompts={fold['n_test_prompts']}，要求 {cfg.expected_prompts}")
        if int(fold["n_ground_truth"]) != cfg.expected_gt:
            problems.append(f"{name} GT={fold['n_ground_truth']}，要求 {cfg.expected_gt}")
    if problems:
        raise RuntimeError("数据/映射检查失败: " + " | ".join(problems))


def build_seed_map_rows(cfg: Phase1Config, experts: list[LoRAExpert]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for expert in sorted(experts, key=lambda e: e.class_id):
        prompt_dir = cfg.data_root / expert.class_name / cfg.prompts_dirname
        files = list_side_files(prompt_dir, "*.txt")
        for index, record in enumerate(files):
            rows.append({
                "fold_id": expert.class_name,
                "target_class": expert.class_name,
                "class_id": expert.class_id,
                "prompt_index": index,
                "prompt_file": record["name"],
                "prompt_sha256": record["sha256"],
                "seed": gen_seed(expert.class_id, index),
            })
    return rows
