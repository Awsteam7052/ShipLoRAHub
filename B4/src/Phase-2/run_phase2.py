#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 B4 阶段二：LoRA Retrieval Baseline 推理
================================================================

基于 tools/v3_sdxl_euler_simple_interactive_inference.py 开发。
完整保留 v3 的 SDXL 加载 / 双 CLIP 长文本编码 / Euler+simple 采样 / VAE 解码，
并按阶段一冻结的 selection.json 为每条提示词挂载唯一最优 LoRA。

pipeline：
  1. 加载 SDXL 底模进入 GPU 显存（常驻）
  2. 将专家库全部 20 个 LoRA 注入 UNet，权重均设为 0.2，随后全部 disable
  3. 逐行读取提示词；每行第一个英文逗号前为类别词，类别词本身参加推理
  4. 用类别词在 selection.json 中查找阶段一选出的最优 LoRA
  5. 将该 LoRA 设为 enable，并在提示词开头追加其触发词（文件名第一个 `-` 前的词）
  6. 推理 → 按类别保存图片 → disable 所选 LoRA → 处理下一行

本阶段只做生成，不计算 CLIP / DINOv2 / FID。

运行示例：
    python3 src/Phase-2/run_phase2.py
    python3 src/Phase-2/run_phase2.py --yes --loop-count 1 --batch-size 1
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# CUDA 设备可见性预配置（必须在 import torch 之前执行）—— 逻辑与 v3 完全一致
# ---------------------------------------------------------------------------
MIN_CUDA_CAPABILITY = (7, 5)

warnings.filterwarnings(
    "ignore", category=UserWarning,
    message=r"(?s).*(which is of cuda capability|is not compatible with the current PyTorch installation).*",
)


def _parse_gpu_index(value: str) -> int | None:
    """从 'cuda:N' / 'N' 形式的取值中解析 GPU 序号。"""
    value = (value or "").strip()
    if value.lower().startswith("cuda:"):
        value = value.split(":", 1)[1]
    return int(value) if value.isdigit() else None


def _requested_gpu_index() -> int | None:
    """从命令行 --device 解析用户期望的 GPU 序号（此时还未初始化 CUDA）。"""
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--device" and i + 1 < len(argv):
            return _parse_gpu_index(argv[i + 1])
        if arg.startswith("--device="):
            return _parse_gpu_index(arg.split("=", 1)[1])
    return None


def _query_supported_gpus() -> list[int] | None:
    """用 nvidia-smi 查询算力 >= MIN_CUDA_CAPABILITY 的 GPU 序号（PCI 总线序）。"""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    supported: list[int] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            index = int(parts[0])
            capability = tuple(int(x) for x in parts[1].split("."))
        except ValueError:
            continue
        if capability >= MIN_CUDA_CAPABILITY:
            supported.append(index)
    return supported or None


def _setup_cuda_visibility() -> tuple[int, str]:
    """限制本进程可见的 GPU，返回 (进程内设备序号, 说明)。"""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return _requested_gpu_index() or 0, os.environ["CUDA_VISIBLE_DEVICES"]

    requested = _requested_gpu_index()
    supported = _query_supported_gpus()

    if supported is None:
        visible = [requested if requested is not None else 0]
        note = "按 CUDA 默认序号"
    else:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        visible = [requested] if requested in supported else [supported[0]]
        note = f"按算力 >= {MIN_CUDA_CAPABILITY[0]}.{MIN_CUDA_CAPABILITY[1]} 筛选"

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in visible)
    return 0, f"{note}，可见 PCI 序号 {visible}"


CUDA_LOCAL_INDEX, CUDA_VISIBLE_NOTE = _setup_cuda_visibility()

import torch  # noqa: E402  （必须在可见性设置之后导入）
from PIL import Image  # noqa: E402
from diffusers import (  # noqa: E402
    AutoencoderKL,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.loaders.lora_conversion_utils import (  # noqa: E402
    _maybe_map_sgm_blocks_to_diffusers,
    _convert_non_diffusers_lora_to_diffusers,
)
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402
from safetensors.torch import load_file as load_safetensors  # noqa: E402
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# 默认配置（与 v3 保持一致，路径按 B4 阶段二要求固定）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_MODEL_DIR = Path("/mnt/LData/SDXL_Model/model/stable-diffusion-xl-base-1.0")
DEFAULT_LORA_DIR = Path("/mnt/LData/SDXL_Model/model/expert_bank_lora")
DEFAULT_PROMPT_FILE = Path("/mnt/LData/ShipLoraHub/Data_Prompt/VesselsExperience_prompt_1000.txt")
DEFAULT_SELECTION_FILE = PROJECT_ROOT / "output-Phase-1" / "config_result" / "selection.json"
DEFAULT_OUTPUT_DIR = Path("/mnt/WDData/ShipLoraHub/B4/output")

# 阶段一冻结的确定性去噪 MSE 最优 LoRA 使用 scale=0.2
DEFAULT_LORA_WEIGHT = 0.2
EXPECTED_LORA_COUNT = 20

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_BATCH_SIZE = 1
DEFAULT_LOOP_COUNT = 1

DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, missing fingers, extra fingers, extra digits, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, "
    "username, blurry, deformed, disfigured, mutated, ugly, duplicate, morbid, mutilated, "
    "poorly drawn face, gross proportions, out of frame, text, error, bad composition, "
    "cloned face, cartoon, 3d render, painting, drawing, sketch, unnatural skin, plastic skin"
)

DEFAULT_GUIDANCE_SCALE = 5.5
DEFAULT_STEPS = 25
DEFAULT_DENOISE = 1.0
SEED_BITS = 16

VAE_SCALE_FACTOR = 8
LATENT_CHANNELS = 4

CLIP_MAX_LENGTH = 77
CLIP_CONTENT_LENGTH = CLIP_MAX_LENGTH - 2

MIN_SIDE, MAX_SIDE = 256, 2048
MIN_STEPS, MAX_STEPS = 1, 150
MIN_GUIDANCE, MAX_GUIDANCE = 1.0, 30.0
MAX_BATCH_SIZE = 8
MAX_LOOP_COUNT = 50

LOAD_PROGRESS_UNITS = 1000
WEIGHT_PREFIXES = ("diffusion_pytorch_model", "model")


# ---------------------------------------------------------------------------
# 进度条工具（加载进度 / 推理进度）
# ---------------------------------------------------------------------------
try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None


class _SimpleBar:
    """纯标准库进度条：tqdm 不可用时的回退实现。"""

    WIDTH = 28

    def __init__(self, total: int, desc: str = "", unit: str = "step", leave: bool = True):
        self.total = max(int(total), 1)
        self.desc = desc or ""
        self.unit = unit
        self.leave = leave
        self.n = 0
        self._closed = False
        self._start = time.time()

    def set_description(self, desc: str) -> None:
        self.desc = desc or self.desc

    def update(self, n: int = 1) -> None:
        if self._closed:
            return
        self.n = min(self.n + int(n), self.total)
        self._render()

    def _render(self) -> None:
        ratio = self.n / self.total
        filled = int(round(self.WIDTH * ratio))
        bar = "█" * filled + "·" * (self.WIDTH - filled)
        elapsed = time.time() - self._start
        speed = self.n / elapsed if elapsed > 1e-6 else 0.0
        sys.stdout.write(
            f"\r{self.desc} |{bar}| {self.n}/{self.total} "
            f"({ratio * 100:5.1f}%, {elapsed:.1f}s, {speed:.1f}{self.unit}/s)   "
        )
        sys.stdout.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        sys.stdout.write("\n")
        sys.stdout.flush()

    def __enter__(self) -> "_SimpleBar":
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False


def make_progress(total: int, desc: str = "", unit: str = "step", leave: bool = False):
    """创建进度条：有 tqdm 用 tqdm，否则用自带实现。"""
    if _tqdm is not None:
        return _tqdm(
            total=max(int(total), 1),
            desc=desc,
            unit=unit,
            leave=leave,
            dynamic_ncols=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    return _SimpleBar(total=total, desc=desc, unit=unit, leave=leave)


class InferenceProgress:
    """一轮推理的进度条：文本编码 → Euler 采样 → VAE 解码，三段连续推进。"""

    def __init__(self, encode_units: int, sample_steps: int, title: str = "🚀 推理"):
        self.encode_units = max(int(encode_units), 1)
        self.sample_steps = max(int(sample_steps), 1)
        self.total = self.encode_units + self.sample_steps + 1
        self._bar = make_progress(total=self.total, desc=f"{title} 🧠 文本编码", unit="step")

    def __enter__(self) -> "InferenceProgress":
        self._bar.__enter__()
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False

    def advance(self, desc: str | None = None, n: int = 1) -> None:
        if desc:
            self._bar.set_description(desc)
        self._bar.update(n)

    def close(self) -> None:
        try:
            self._bar.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 通用工具函数（与 v3 保持一致）
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B4 阶段二：按阶段一 selection.json 挂载最优 LoRA 做 SDXL 推理",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="diffusers 格式的 SDXL 模型目录")
    parser.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR,
                        help="SDXL LoRA 专家库目录（20 个类别）")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE,
                        help="提示词文本文件（每行一条，第一个逗号前为类别词）")
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION_FILE,
                        help="阶段一冻结的 selection.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="推理结果根目录，下按类别创建子文件夹")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="每轮推理的批大小（默认 1）")
    parser.add_argument("--loop-count", type=int, default=DEFAULT_LOOP_COUNT,
                        help="整体外层循环次数（默认 1）")
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE_SCALE,
                        help="引导系数 CFG")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--denoise", type=float, default=DEFAULT_DENOISE,
                        help="降噪强度 0~1，1 表示完整 100% 去噪")
    parser.add_argument("--lora-weight", type=float, default=DEFAULT_LORA_WEIGHT,
                        help="20 个类别 LoRA 的挂载权重（默认 0.2）")
    parser.add_argument("--seed", type=int, default=None,
                        help=f"固定噪波随机种；不指定则每轮随机取 {SEED_BITS} 位")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="目标 GPU（如 cuda:0）")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"],
                        help="UNet / 文本编码器计算精度")
    parser.add_argument("--vae-dtype", type=str, default="fp32", choices=["fp16", "bf16", "fp32"],
                        help="VAE 解码精度（fp32 更稳）")
    parser.add_argument("--variant", type=str, default=None,
                        help="权重文件变体（如 fp16）；默认按文件名自动探测，'none' 表示标准命名")
    parser.add_argument("--no-warmup", action="store_true",
                        help="跳过启动预热")
    parser.add_argument("--yes", action="store_true",
                        help="跳过启动确认，直接开始推理")
    parser.add_argument("--quiet", action="store_true",
                        help="安静模式：不打印每轮的详细信息")
    return parser.parse_args()


def to_torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def make_seed(seed: int | None) -> int:
    """16 位噪波随机种：未指定时随机生成 [0, 2^16) 范围内的种子。"""
    if seed is not None:
        return int(seed)
    return random.getrandbits(SEED_BITS)


def detect_weight_variant(model_dir: Path, subfolder: str) -> str | None:
    """探测子目录中的权重变体（如 fp16 / bf16），标准命名时返回 None。"""
    folder = model_dir / subfolder
    if not folder.is_dir():
        return None
    for prefix in WEIGHT_PREFIXES:
        for ext in (".safetensors", ".bin"):
            if (folder / f"{prefix}{ext}").exists():
                return None
            if any(folder.glob(f"{prefix}-*{ext}")):
                return None
    variants = set()
    for weight_file in folder.glob("*.safetensors"):
        prefix, _, variant = weight_file.stem.partition(".")
        if prefix in WEIGHT_PREFIXES and variant:
            variants.add(variant.split("-")[0])
    if len(variants) == 1:
        return variants.pop()
    if len(variants) > 1:
        raise RuntimeError(f"{folder} 中存在多个权重变体 {sorted(variants)}，请用 --variant 指定")
    return None


def weight_size_mb(model_dir: Path, subfolder: str) -> int:
    """统计子目录内权重文件体积（MB），用于给加载进度条分配权重。"""
    folder = model_dir / subfolder
    if not folder.is_dir():
        return 0
    total = 0
    for file in folder.iterdir():
        if file.is_file() and file.suffix in (".safetensors", ".bin", ".pt", ".pth"):
            try:
                total += file.stat().st_size
            except OSError:
                continue
    return max(int(total // (1024 * 1024)), 0)


def build_scheduler(model_dir: Path) -> EulerDiscreteScheduler:
    """Euler 采样器 + simple 调度器（timestep_spacing='trailing'）。"""
    scheduler = EulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
    scheduler.config.timestep_spacing = "trailing"
    scheduler.config.use_karras_sigmas = False
    scheduler.config.steps_offset = 0
    return scheduler


def lora_trigger_word(filename: str) -> str:
    """LoRA 文件名第一个短横线前的词：类别词，也是触发词。"""
    stem = Path(str(filename)).stem
    return stem.split("-", 1)[0].strip()


def parse_prompt_line(raw_line: str) -> Tuple[str, str]:
    """用第一个英文逗号拆出类别词；整行（含类别词）作为原始提示词。"""
    text = (raw_line or "").replace("\ufeff", "").strip()
    if not text:
        return "", ""
    category = text.split(",", 1)[0].strip()
    return category, text


def compose_prompt_with_trigger(trigger: str, original_prompt: str) -> str:
    """在提示词开头追加所选 LoRA 触发词，用英文逗号分隔。"""
    prompt = (original_prompt or "").strip()
    word = (trigger or "").strip()
    if not word:
        return prompt
    if prompt.lower().startswith(word.lower() + ","):
        return prompt
    if not prompt:
        return word
    return f"{word},{prompt}"


def load_selection_json(path: Path) -> Dict[str, Any]:
    """读取阶段一冻结的 selection.json，返回规范化后的映射。"""
    selection_path = Path(path).expanduser()
    if not selection_path.is_file():
        raise FileNotFoundError(f"❌ 阶段一选择文件不存在: {selection_path}")
    try:
        with open(selection_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"❌ 无法解析 selection.json: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError("❌ selection.json 顶层必须是对象")

    mapping_raw = data.get("selected_lora")
    if not isinstance(mapping_raw, dict) or not mapping_raw:
        raise RuntimeError("❌ selection.json 缺少非空的 selected_lora 映射")

    selected: Dict[str, str] = {}
    for key, value in mapping_raw.items():
        class_name = str(key).strip()
        filename = Path(str(value).strip()).name
        if not class_name or not filename:
            raise RuntimeError(f"❌ selection.json 存在空映射项: {key!r} -> {value!r}")
        selected[class_name] = filename

    lora_scale = data.get("lora_scale", DEFAULT_LORA_WEIGHT)
    try:
        lora_scale = float(lora_scale)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"❌ selection.json 的 lora_scale 非法: {lora_scale!r}") from exc

    return {
        "path": selection_path,
        "raw": data,
        "selected_lora": selected,
        "lora_scale": lora_scale,
        "n_timesteps": data.get("n_timesteps"),
    }


# ---------------------------------------------------------------------------
# CLIP 文本编码（长提示词分块 + 双编码器 + 池化向量）—— 与 v3 完全一致
# ---------------------------------------------------------------------------
def chunk_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[list[int]]:
    content_ids = _content_token_ids(tokenizer, text)
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    if bos_id is None or eos_id is None:
        raise RuntimeError("CLIP tokenizer 缺少 BOS/EOS token，无法进行长文本分块")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    chunks: list[list[int]] = []
    for start in range(0, max(len(content_ids), 1), CLIP_CONTENT_LENGTH):
        piece = content_ids[start:start + CLIP_CONTENT_LENGTH]
        chunk = [bos_id] + piece + [eos_id]
        chunk += [pad_id] * (CLIP_MAX_LENGTH - len(chunk))
        chunks.append(chunk)
    return chunks


def count_chunks(tokenizer: CLIPTokenizer, text: str) -> int:
    content_len = max(len(_content_token_ids(tokenizer, text)), 1)
    return max(1, (content_len + CLIP_CONTENT_LENGTH - 1) // CLIP_CONTENT_LENGTH)


def _content_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[int]:
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None:
        return list(backend.encode(text, add_special_tokens=False).ids)
    import logging as _logging
    token_logger = _logging.getLogger("transformers.tokenization_utils_base")
    previous_level = token_logger.level
    token_logger.setLevel(_logging.ERROR)
    try:
        tokens = tokenizer.tokenize(text, add_special_tokens=False)
        return list(tokenizer.convert_tokens_to_ids(tokens))
    finally:
        token_logger.setLevel(previous_level)


def encode_clip_chunks(text_encoder: CLIPTextModel, chunk_ids: list[list[int]],
                       device: torch.device,
                       on_chunk=None) -> Tuple[torch.Tensor, torch.Tensor | None]:
    hidden_states_list: list[torch.Tensor] = []
    pooled_output: torch.Tensor | None = None
    for ids in chunk_ids:
        input_ids = torch.tensor([ids], device=device)
        output = text_encoder(input_ids, output_hidden_states=True)
        hidden_states_list.append(output.hidden_states[-2])
        if pooled_output is None and output[0].ndim == 2:
            pooled_output = output[0]
        if on_chunk is not None:
            on_chunk()
    return torch.cat(hidden_states_list, dim=1), pooled_output


def encode_prompt(components: Dict[str, object], prompt: str, negative_prompt: str,
                  device: torch.device, dtype: torch.dtype, guidance_scale: float,
                  batch_size: int = 1,
                  on_chunk=None) -> Tuple[torch.Tensor, torch.Tensor]:
    use_negative = bool(negative_prompt and negative_prompt.strip())

    pos_chunks_1 = chunk_token_ids(components["tokenizer"], prompt)
    pos_chunks_2 = chunk_token_ids(components["tokenizer_2"], prompt)
    neg_chunks_1 = chunk_token_ids(components["tokenizer"], negative_prompt) if use_negative else []
    neg_chunks_2 = chunk_token_ids(components["tokenizer_2"], negative_prompt) if use_negative else []

    num_chunks = max(len(pos_chunks_1), len(pos_chunks_2), len(neg_chunks_1), len(neg_chunks_2))

    def pad_chunks(chunks: list[list[int]], tokenizer: CLIPTokenizer) -> list[list[int]]:
        empty_chunk = chunk_token_ids(tokenizer, "")[0]
        return chunks + [empty_chunk] * (num_chunks - len(chunks))

    hidden_1, _ = encode_clip_chunks(
        components["text_encoder"],
        pad_chunks(pos_chunks_1, components["tokenizer"]),
        device, on_chunk,
    )
    hidden_2, pooled = encode_clip_chunks(
        components["text_encoder_2"],
        pad_chunks(pos_chunks_2, components["tokenizer_2"]),
        device, on_chunk,
    )
    if pooled is None:
        raise RuntimeError("text_encoder_2 未返回池化向量，无法构造 SDXL 的 added_cond_kwargs")
    prompt_embeds = torch.cat([hidden_1, hidden_2], dim=-1)
    pooled_prompt_embeds = pooled

    if use_negative:
        neg_hidden_1, _ = encode_clip_chunks(
            components["text_encoder"],
            pad_chunks(neg_chunks_1, components["tokenizer"]),
            device, on_chunk,
        )
        neg_hidden_2, neg_pooled = encode_clip_chunks(
            components["text_encoder_2"],
            pad_chunks(neg_chunks_2, components["tokenizer_2"]),
            device, on_chunk,
        )
        negative_prompt_embeds = torch.cat([neg_hidden_1, neg_hidden_2], dim=-1)
        negative_pooled_prompt_embeds = neg_pooled if neg_pooled is not None else torch.zeros_like(pooled_prompt_embeds)
    else:
        negative_prompt_embeds = torch.zeros_like(prompt_embeds)
        negative_pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)

    seq_len = prompt_embeds.shape[1]
    neg_seq_len = negative_prompt_embeds.shape[1]
    prompt_embeds = prompt_embeds.repeat(1, batch_size, 1).view(batch_size, seq_len, -1)
    negative_prompt_embeds = negative_prompt_embeds.repeat(1, batch_size, 1).view(batch_size, neg_seq_len, -1)
    pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, batch_size).view(batch_size, -1)
    negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, batch_size).view(batch_size, -1)

    cond_hidden = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0).to(device=device, dtype=dtype)
    cond_pooled = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0).to(device=device, dtype=dtype)
    return cond_hidden, cond_pooled


# ---------------------------------------------------------------------------
# 空 latent 与初始噪波（与 v3 一致）
# ---------------------------------------------------------------------------
def create_empty_latent(batch_size: int, height: int, width: int,
                        device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    latent_h, latent_w = height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR
    return torch.zeros(
        (batch_size, LATENT_CHANNELS, latent_h, latent_w),
        device=device, dtype=dtype,
    )


def create_initial_noise(empty_latent: torch.Tensor, seed: int,
                         init_sigma: float) -> torch.Tensor:
    generator = torch.Generator(device=empty_latent.device).manual_seed(seed)
    noise = randn_tensor(
        empty_latent.shape,
        generator=generator,
        device=empty_latent.device,
        dtype=empty_latent.dtype,
    )
    return empty_latent + noise * init_sigma


def decode_latents(vae: AutoencoderKL, latents: torch.Tensor) -> list[Image.Image]:
    scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))
    shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)

    vae_dtype = next(vae.parameters()).dtype
    latents = (latents.to(vae_dtype) / scaling_factor) + shift_factor
    with torch.no_grad():
        decoded = vae.decode(latents, return_dict=False)[0]

    decoded = decoded.float()
    decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
    decoded = decoded.permute(0, 2, 3, 1)
    images: list[Image.Image] = []
    for frame in decoded:
        array = (frame * 255.0).round().to(torch.uint8).cpu().numpy()
        images.append(Image.fromarray(array))
    return images


# ---------------------------------------------------------------------------
# 生成参数
# ---------------------------------------------------------------------------
@dataclass
class GenConfig:
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    batch_size: int = DEFAULT_BATCH_SIZE
    steps: int = DEFAULT_STEPS
    guidance: float = DEFAULT_GUIDANCE_SCALE
    denoise: float = DEFAULT_DENOISE
    seed: Optional[int] = None
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    dtype: str = "fp16"
    vae_dtype: str = "fp32"
    model_dir: Path = DEFAULT_MODEL_DIR
    variant: Optional[str] = None
    lora_weight: float = DEFAULT_LORA_WEIGHT
    loop_count: int = DEFAULT_LOOP_COUNT

    def validate(self) -> None:
        for name, value in (("width", self.width), ("height", self.height)):
            if value % VAE_SCALE_FACTOR:
                raise ValueError(f"❌ {name}={value} 必须是 {VAE_SCALE_FACTOR} 的倍数")
            if not (MIN_SIDE <= value <= MAX_SIDE):
                raise ValueError(f"❌ {name}={value} 超出范围 [{MIN_SIDE}, {MAX_SIDE}]")
        if not (1 <= self.batch_size <= MAX_BATCH_SIZE):
            raise ValueError(f"❌ batch_size={self.batch_size} 超出范围 [1, {MAX_BATCH_SIZE}]")
        if not (MIN_STEPS <= self.steps <= MAX_STEPS):
            raise ValueError(f"❌ steps={self.steps} 超出范围 [{MIN_STEPS}, {MAX_STEPS}]")
        if not (MIN_GUIDANCE <= self.guidance <= MAX_GUIDANCE):
            raise ValueError(f"❌ guidance={self.guidance} 超出范围 [{MIN_GUIDANCE}, {MAX_GUIDANCE}]")
        if not (0.0 < self.denoise <= 1.0):
            raise ValueError(f"❌ denoise={self.denoise} 必须在 (0, 1] 之间")
        if not (0.0 < self.lora_weight <= 2.0):
            raise ValueError(f"❌ lora_weight={self.lora_weight} 必须在 (0, 2] 之间")
        if not (1 <= self.loop_count <= MAX_LOOP_COUNT):
            raise ValueError(f"❌ loop_count={self.loop_count} 超出范围 [1, {MAX_LOOP_COUNT}]")
        if self.dtype not in ("fp16", "bf16", "fp32") or self.vae_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("❌ dtype / vae_dtype 只能是 fp16 / bf16 / fp32")

    def summary(self) -> str:
        seed_text = "随机(16位)" if self.seed is None else str(self.seed)
        return (f"画布 {self.width}x{self.height} | 批次 {self.batch_size} | "
                f"步数 {self.steps} | CFG {self.guidance:g} | 降噪 {self.denoise:g} | "
                f"LoRA权重 {self.lora_weight:g} | 循环 {self.loop_count} | "
                f"种子 {seed_text} | 精度 {self.dtype}/vae-{self.vae_dtype}")

    def next_seed(self) -> int:
        return make_seed(self.seed)


@dataclass
class LoRARecord:
    path: Path
    file_name: str
    trigger: str
    adapter_name: str


@dataclass
class HistoryItem:
    index: int
    category: str
    original_prompt: str
    composed_prompt: str
    selected_lora: str
    trigger: str
    seed: int
    paths: List[Path] = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# 常驻显存的推理引擎
# ---------------------------------------------------------------------------
class SDXLEulerEngine:
    """模型一次性加载后常驻 GPU 显存，供多轮（按提示词文件逐行）推理复用。"""

    def __init__(self, model_dir: Path, device: torch.device, dtype: str, vae_dtype: str,
                 variant: Optional[str] = None, lora_dir: Path = DEFAULT_LORA_DIR,
                 lora_weight: float = DEFAULT_LORA_WEIGHT, verbose: bool = True):
        self.model_dir = model_dir
        self.device = device
        self.dtype_name = dtype
        self.vae_dtype_name = vae_dtype
        self.variant = variant
        self.lora_dir = Path(lora_dir)
        self.lora_weight = float(lora_weight)
        self.verbose = verbose

        self.components: Dict[str, object] = {}
        self.scheduler: Optional[EulerDiscreteScheduler] = None
        self.loaded = False
        self.load_seconds = 0.0

        self.lora_files: list[Path] = []
        self.lora_records: list[LoRARecord] = []
        self.lora_by_filename: Dict[str, LoRARecord] = {}
        self.active_adapter: Optional[str] = None

    def scan_lora_expert_bank(self) -> list[Path]:
        """列出 LoRA 专家库权重，并记录文件名第一个 `-` 前的触发词。"""
        if not self.lora_dir.is_dir():
            raise FileNotFoundError(f"❌ LoRA 专家库目录不存在: {self.lora_dir}")

        self.lora_files = sorted(
            path for path in self.lora_dir.glob("*.safetensors") if path.is_file()
        )
        print(f"📚 LoRA 专家库: {self.lora_dir}")
        if not self.lora_files:
            raise RuntimeError(f"❌ 未发现 .safetensors LoRA 权重文件: {self.lora_dir}")

        print(f"🧩 发现 {len(self.lora_files)} 个 LoRA 权重文件（触发词 = 文件名第一个 `-` 前的词）:")
        seen_triggers: Dict[str, str] = {}
        for lora_file in self.lora_files:
            trigger = lora_trigger_word(lora_file.name)
            if not trigger:
                raise RuntimeError(f"❌ 无法从 LoRA 文件名解析触发词: {lora_file.name}")
            if trigger in seen_triggers:
                print(f"⚠️  触发词 {trigger} 出现多次: {seen_triggers[trigger]} 与 {lora_file.name}")
            seen_triggers[trigger] = lora_file.name
            print(f"  • {lora_file.name}  →  触发词: {trigger}")

        if len(self.lora_files) != EXPECTED_LORA_COUNT:
            print(f"⚠️  期望 {EXPECTED_LORA_COUNT} 个类别 LoRA，实际扫描到 {len(self.lora_files)} 个")
        return self.lora_files

    def _load_lora_expert_bank(self, lora_files: Sequence[Path]) -> None:
        """把专家库中的全部 Kohya SDXL LoRA 挂载到 UNet。

        每个 LoRA 以独立 adapter 注入，权重统一设为 self.lora_weight（默认 0.2），
        注入完成后立即全部 disable。推理时只 enable 阶段一选出的那一个。
        """
        if not lora_files:
            raise RuntimeError("❌ LoRA 专家库为空，无法进行阶段二检索推理")

        pipeline_args = {
            "vae": self.components["vae"],
            "text_encoder": self.components["text_encoder"],
            "text_encoder_2": self.components["text_encoder_2"],
            "tokenizer": self.components["tokenizer"],
            "tokenizer_2": self.components["tokenizer_2"],
            "unet": self.components["unet"],
            "scheduler": self.scheduler,
            "feature_extractor": None,
            "image_encoder": None,
        }
        accepted = inspect.signature(StableDiffusionXLPipeline.__init__).parameters
        StableDiffusionXLPipeline(
            **{key: value for key, value in pipeline_args.items() if key in accepted}
        )

        self.lora_records = []
        self.lora_by_filename.clear()
        adapter_names: list[str] = []
        for index, lora_file in enumerate(lora_files):
            trigger = lora_trigger_word(lora_file.name)
            adapter_name = f"b4_{index:03d}_{trigger}"
            try:
                raw_state_dict = load_safetensors(str(lora_file), device="cpu")
                raw_state_dict = _maybe_map_sgm_blocks_to_diffusers(
                    raw_state_dict,
                    self.components["unet"].config,
                    delimiter="_",
                    block_slice_pos=5,
                )
                state_dict, network_alphas = _convert_non_diffusers_lora_to_diffusers(
                    raw_state_dict,
                    unet_name="unet",
                    text_encoder_name="text_encoder",
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=UserWarning,
                        message=r"Already found a `peft_config` attribute.*",
                    )
                    StableDiffusionXLPipeline.load_lora_into_unet(
                        state_dict,
                        network_alphas=network_alphas,
                        unet=self.components["unet"],
                        adapter_name=adapter_name,
                    )
            except (TypeError, AttributeError, ValueError, KeyError, OSError) as exc:
                raise RuntimeError(
                    f"LoRA {lora_file.name} 的 Kohya SDXL 权重无法映射到当前 UNet: {exc}"
                ) from exc

            record = LoRARecord(
                path=lora_file,
                file_name=lora_file.name,
                trigger=trigger,
                adapter_name=adapter_name,
            )
            self.lora_records.append(record)
            self.lora_by_filename[lora_file.name] = record
            adapter_names.append(adapter_name)

        unet = self.components["unet"]
        if not hasattr(unet, "set_adapters"):
            raise RuntimeError("当前 diffusers 版本不支持多 LoRA 适配器激活，请升级 diffusers")
        unet.set_adapters(adapter_names, weights=[self.lora_weight] * len(adapter_names))
        self.disable_all_lora()

        if self.verbose:
            print(
                f"🧩 已挂载 LoRA 专家库: {len(lora_files)} 个 | "
                f"权重全部 {self.lora_weight:g} | 当前状态: 全部禁用(disable)"
            )

    def load(self) -> None:
        if self.loaded:
            return
        if not self.model_dir.exists():
            raise FileNotFoundError(f"❌ 模型目录不存在: {self.model_dir}")

        started = time.time()
        dtype = to_torch_dtype(self.dtype_name)
        vae_dtype = to_torch_dtype(self.vae_dtype_name)

        if self.verbose:
            print(f"📂 模型目录: {self.model_dir}")
            print(f"🎯 目标设备: {self.device} (unet/clip={self.dtype_name}, vae={self.vae_dtype_name})")

        if self.variant is None:
            v_te = detect_weight_variant(self.model_dir, "text_encoder")
            v_te2 = detect_weight_variant(self.model_dir, "text_encoder_2")
            v_unet = detect_weight_variant(self.model_dir, "unet")
            v_vae = detect_weight_variant(self.model_dir, "vae")
        else:
            v_te = v_te2 = v_unet = v_vae = None if self.variant.lower() == "none" else self.variant
        if self.verbose:
            print(f"🔎 权重变体: te={v_te}, te2={v_te2}, unet={v_unet}, vae={v_vae}")

        weights = {
            "tokenizer": 1,
            "tokenizer_2": 1,
            "text_encoder": max(weight_size_mb(self.model_dir, "text_encoder"), 1),
            "text_encoder_2": max(weight_size_mb(self.model_dir, "text_encoder_2"), 1),
            "unet": max(weight_size_mb(self.model_dir, "unet"), 1),
            "vae": max(weight_size_mb(self.model_dir, "vae"), 1),
            "scheduler": 1,
        }
        scale = LOAD_PROGRESS_UNITS / max(sum(weights.values()), 1)
        units = {key: max(int(value * scale), 1) for key, value in weights.items()}
        total_units = sum(units.values())

        bar = make_progress(total=total_units, desc="📥 加载 tokenizer", unit="step")
        try:
            bar.set_description("📥 加载 tokenizer")
            self.components["tokenizer"] = CLIPTokenizer.from_pretrained(
                self.model_dir, subfolder="tokenizer")
            bar.update(units["tokenizer"])

            bar.set_description("📥 加载 tokenizer_2")
            self.components["tokenizer_2"] = CLIPTokenizer.from_pretrained(
                self.model_dir, subfolder="tokenizer_2")
            bar.update(units["tokenizer_2"])

            bar.set_description("📥 加载 text_encoder (CLIP-ViT/L)")
            self.components["text_encoder"] = CLIPTextModel.from_pretrained(
                self.model_dir, subfolder="text_encoder", torch_dtype=dtype, variant=v_te
            ).to(self.device)
            bar.update(units["text_encoder"])

            bar.set_description("📥 加载 text_encoder_2 (CLIP-ViT/bigG)")
            self.components["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
                self.model_dir, subfolder="text_encoder_2", torch_dtype=dtype, variant=v_te2
            ).to(self.device)
            bar.update(units["text_encoder_2"])

            bar.set_description("📥 加载 unet")
            self.components["unet"] = UNet2DConditionModel.from_pretrained(
                self.model_dir, subfolder="unet", torch_dtype=dtype, variant=v_unet
            ).to(self.device)
            bar.update(units["unet"])

            bar.set_description("📥 加载 vae")
            self.components["vae"] = AutoencoderKL.from_pretrained(
                self.model_dir, subfolder="vae", torch_dtype=vae_dtype, variant=v_vae
            ).to(self.device)
            bar.update(units["vae"])

            bar.set_description("📥 加载 scheduler (Euler + simple)")
            self.scheduler = build_scheduler(self.model_dir)
            bar.update(units["scheduler"])

            bar.set_description(f"🧩 挂载 LoRA 专家库 (权重 {self.lora_weight:g} / 全部禁用)")
            self._load_lora_expert_bank(self.lora_files)

            bar.set_description("🧩 切换 eval / 冻结参数")
            for module in (self.components["text_encoder"], self.components["text_encoder_2"],
                           self.components["unet"], self.components["vae"]):
                module.eval()
                module.requires_grad_(False)
        finally:
            bar.close()

        self.loaded = True
        self.load_seconds = time.time() - started
        if self.verbose:
            print(f"✅ 模型已常驻显存 ⏱️  加载耗时 {self.load_seconds:.1f}s | {self.memory_text()}")

    def unload(self) -> None:
        try:
            self.disable_all_lora()
        except Exception:
            pass
        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            module = self.components.pop(key, None)
            try:
                del module
            except Exception:
                pass
        self.components.clear()
        self.scheduler = None
        self.lora_records.clear()
        self.lora_by_filename.clear()
        self.active_adapter = None
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def _ensure_loaded(self) -> None:
        if not self.loaded or not self.components:
            raise RuntimeError("❌ 模型尚未加载，请先调用 load()")

    def lookup_lora(self, filename: str) -> LoRARecord:
        name = Path(str(filename)).name
        record = self.lora_by_filename.get(name)
        if record is None:
            raise KeyError(f"❌ 专家库中找不到 selection.json 指定的 LoRA: {name}")
        return record

    def enable_lora(self, filename: str) -> LoRARecord:
        """按文件名启用唯一一个 LoRA；其余保持 disable。"""
        self.disable_all_lora()
        record = self.lookup_lora(filename)
        unet = self.components["unet"]
        if hasattr(unet, "enable_lora"):
            unet.enable_lora()
        if not hasattr(unet, "set_adapters"):
            raise RuntimeError("当前 UNet 不支持 set_adapters，无法切换常驻 LoRA")
        unet.set_adapters([record.adapter_name], weights=[self.lora_weight])
        self.active_adapter = record.adapter_name
        if self.verbose:
            print(
                f"🎯 启用 LoRA: {record.file_name} | 触发词 {record.trigger} | "
                f"adapter {record.adapter_name} | 权重 {self.lora_weight:g}"
            )
        return record

    def disable_all_lora(self) -> None:
        """将所有 LoRA 适配器设为禁用。"""
        unet = self.components.get("unet")
        if unet is None:
            self.active_adapter = None
            return
        try:
            if hasattr(unet, "disable_lora"):
                unet.disable_lora()
            elif hasattr(unet, "disable_adapters"):
                unet.disable_adapters()
        except Exception as exc:
            if self.verbose:
                print(f"⚠️  禁用 LoRA 时出现问题: {type(exc).__name__}: {exc}")
        self.active_adapter = None

    def memory_text(self) -> str:
        if not torch.cuda.is_available():
            return "显存: 无 CUDA"
        allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        total = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
        return f"显存 {allocated:.2f}GB / 预留 {reserved:.2f}GB / 共 {total:.2f}GB"

    def _run_sampler(self, latents: torch.Tensor, cond_hidden: torch.Tensor,
                     cond_pooled: torch.Tensor, timesteps: torch.Tensor,
                     width: int, height: int, guidance_scale: float,
                     progress: InferenceProgress) -> torch.Tensor:
        unet = self.components["unet"]
        scheduler = self.scheduler

        batch_size = latents.shape[0]
        add_time_ids = torch.tensor(
            [[width, height, 0, 0, width, height]], device=self.device, dtype=cond_pooled.dtype
        ).repeat(batch_size * 2, 1)
        added_cond_kwargs = {"text_embeds": cond_pooled, "time_ids": add_time_ids}

        do_cfg = guidance_scale > 1.0
        total = len(timesteps)
        for i, t in enumerate(timesteps):
            latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
            latent_model_input = scheduler.scale_model_input(latent_model_input, t)

            noise_pred = unet(
                latent_model_input,
                t,
                encoder_hidden_states=cond_hidden,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]

            if do_cfg:
                noise_uncond, noise_text = noise_pred.chunk(2)
                noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            progress.advance(desc=f"🎨 采样 {i + 1}/{total}", n=1)
        return latents

    def generate(self, prompt: str, cfg: GenConfig, seed: int) -> Tuple[List[Image.Image], Dict[str, object]]:
        self._ensure_loaded()
        cfg.validate()

        dtype = to_torch_dtype(cfg.dtype)
        width, height, batch_size = int(cfg.width), int(cfg.height), int(cfg.batch_size)
        negative_prompt = cfg.negative_prompt or ""

        total_steps = (cfg.steps if cfg.denoise >= 1.0
                       else max(cfg.steps + 1, int(round(cfg.steps / max(cfg.denoise, 1e-6)))))
        scheduler = self.scheduler
        scheduler.set_timesteps(total_steps, device=self.device)
        timesteps = scheduler.timesteps if cfg.denoise >= 1.0 else scheduler.timesteps[-cfg.steps:]

        first_index = len(scheduler.timesteps) - len(timesteps)
        init_sigma = float(scheduler.sigmas[first_index])

        encode_units = 2 * (count_chunks(self.components["tokenizer"], prompt)
                            + count_chunks(self.components["tokenizer_2"], prompt))
        if negative_prompt.strip():
            encode_units += 2 * (count_chunks(self.components["tokenizer"], negative_prompt)
                                 + count_chunks(self.components["tokenizer_2"], negative_prompt))

        started = time.time()
        with torch.inference_mode():
            with InferenceProgress(encode_units, len(timesteps)) as progress:
                progress.advance(desc="🧠 文本编码", n=0)
                cond_hidden, cond_pooled = encode_prompt(
                    self.components, prompt, negative_prompt,
                    self.device, dtype, cfg.guidance, batch_size,
                    on_chunk=lambda: progress.advance(desc="🧠 文本编码", n=1),
                )

                empty_latent = create_empty_latent(batch_size, height, width, self.device, dtype)
                latents = create_initial_noise(empty_latent, seed, init_sigma)
                latents = self._run_sampler(
                    latents=latents,
                    cond_hidden=cond_hidden,
                    cond_pooled=cond_pooled,
                    timesteps=timesteps,
                    width=width,
                    height=height,
                    guidance_scale=cfg.guidance,
                    progress=progress,
                )

                progress.advance(desc="🖼️  VAE 解码", n=0)
                images = decode_latents(self.components["vae"], latents)
                progress.advance(desc="✅ 完成", n=1)

        elapsed = time.time() - started
        meta = {
            "seed": seed,
            "steps": len(timesteps),
            "init_sigma": init_sigma,
            "seconds": elapsed,
            "width": width,
            "height": height,
            "pos_tokens": int(cond_hidden.shape[1]),
        }
        return images, meta

    def warmup(self, cfg: GenConfig) -> None:
        if not self.loaded:
            return
        self.disable_all_lora()
        try:
            with torch.inference_mode():
                warm_cfg = GenConfig(
                    width=min(cfg.width, 512), height=min(cfg.height, 512),
                    batch_size=1, steps=1, guidance=cfg.guidance, denoise=1.0,
                    seed=0, negative_prompt=cfg.negative_prompt or "",
                    dtype=cfg.dtype, vae_dtype=cfg.vae_dtype,
                    lora_weight=cfg.lora_weight,
                )
                self.generate("warmup", warm_cfg, 0)
        except Exception as exc:
            print(f"⚠️  预热跳过（{type(exc).__name__}: {exc}）")
        finally:
            self.disable_all_lora()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 批量推理会话
# ---------------------------------------------------------------------------
class Phase2InferenceSession:
    """按提示词文件逐行推理：读取阶段一最优 LoRA，enable → 推理 → disable。"""

    def __init__(self, engine: SDXLEulerEngine, cfg: GenConfig, selection: Dict[str, Any]):
        self.engine = engine
        self.cfg = cfg
        self.selection = selection
        self.history: List[HistoryItem] = []
        self.round = 0
        self.seq = 0
        self.last_images: List[Image.Image] = []

    def resolve_selected_lora(self, category: str) -> str:
        mapping: Dict[str, str] = self.selection["selected_lora"]
        if category in mapping:
            return mapping[category]
        lowered = {key.lower(): value for key, value in mapping.items()}
        if category.lower() in lowered:
            return lowered[category.lower()]
        raise KeyError(f"❌ selection.json 中没有类别 {category!r} 的最优 LoRA")

    def _ensure_output_dir(self, category: str) -> Path:
        root = Path(self.cfg.output_dir).expanduser()
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"❌ 无法创建输出目录 {root}: {exc}") from exc
        if not os.access(root, os.W_OK):
            raise RuntimeError(f"❌ 输出目录不可写: {root}")

        folder = root / self._safe_dirname(category)
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"❌ 无法创建类别子目录 {folder}: {exc}") from exc
        if not os.access(folder, os.W_OK):
            raise RuntimeError(f"❌ 类别子目录不可写: {folder}")
        return folder

    @staticmethod
    def _timestamp() -> Tuple[str, str]:
        now = datetime.now()
        return now.strftime("%Y%m%d"), now.strftime("%H%M%S")

    @staticmethod
    def _safe_dirname(name: str, limit: int = 64) -> str:
        cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "", name).strip()
        cleaned = cleaned.replace(" ", "_")
        return (cleaned or "unknown")[:limit]

    def _save_images(self, images: Sequence[Image.Image], category: str, seq: int) -> List[Path]:
        out = self._ensure_output_dir(category)
        date_str, time_str = self._timestamp()
        paths: List[Path] = []
        try:
            base = f"{category}_{date_str}_{time_str}_{seq:04d}"
            for offset, image in enumerate(images):
                suffix = f"_{offset:02d}" if len(images) > 1 else ""
                path = out / f"{base}{suffix}.png"
                image.save(path)
                paths.append(path)
        except OSError as exc:
            raise RuntimeError(f"❌ 图像保存失败: {exc}") from exc
        return paths

    def run_line(self, line: str) -> bool:
        try:
            self.cfg.validate()
        except ValueError as exc:
            print(f"{exc}（可用命令行参数修正）")
            return False

        category, original_prompt = parse_prompt_line(line)
        if not original_prompt:
            return False
        if not category:
            print("⚠️  该行缺少类别词，已跳过")
            return False

        try:
            selected_file = self.resolve_selected_lora(category)
            record = self.engine.lookup_lora(selected_file)
        except KeyError as exc:
            print(str(exc))
            print("🚫 本行跳过：阶段一选择结果与当前专家库无法对齐")
            return False

        composed_prompt = compose_prompt_with_trigger(record.trigger, original_prompt)
        seed = self.cfg.next_seed()
        self.round += 1
        self.seq += 1
        seq = self.seq

        print(f"\n🟢 第 {self.round} 轮 | 类别词: {category} | 种子 {seed} ({SEED_BITS}位)")
        print(f"📌 阶段一最优 LoRA: {record.file_name} | 触发词: {record.trigger}")
        print(f"📝 原始提示词: {self._shorten(original_prompt, 90)}")
        print(f"🪄 整理后提示词: {self._shorten(composed_prompt, 90)}")
        print(f"⚙️  {self.cfg.summary()}")

        images: List[Image.Image] = []
        meta: Dict[str, object] = {}
        success = False
        started = time.time()
        try:
            self.engine.enable_lora(record.file_name)
            images, meta = self.engine.generate(composed_prompt, self.cfg, seed)
            success = True
        except KeyboardInterrupt:
            print("\n⏹️  已中断本轮生成，模型仍在显存中，继续下一行。")
            self._free_cache()
        except torch.cuda.OutOfMemoryError as exc:
            print(f"\n🔥 显存不足: {exc}")
            print("💡 建议：调小 --width/--height、保持 --batch-size 1、或 --dtype fp16 后重试")
            self._free_cache()
        except RuntimeError as exc:
            message = str(exc)
            if "out of memory" in message.lower():
                print(f"\n🔥 显存不足: {message}")
                print("💡 建议：调小 --width/--height、保持 --batch-size 1、或 --dtype fp16 后重试")
            else:
                print(f"\n❌ 推理失败: {type(exc).__name__}: {message}")
            self._free_cache()
        except Exception as exc:
            print(f"\n❌ 推理失败: {type(exc).__name__}: {exc}")
            self._free_cache()
        finally:
            self.engine.disable_all_lora()

        if not success:
            self.round -= 1
            self.seq -= 1
            return False

        try:
            paths = self._save_images(images, category, seq)
        except RuntimeError as exc:
            print(str(exc))
            self.round -= 1
            self.seq -= 1
            return False

        self.last_images = list(images)
        total = time.time() - started
        self.history.append(HistoryItem(
            index=self.round,
            category=category,
            original_prompt=original_prompt,
            composed_prompt=composed_prompt,
            selected_lora=record.file_name,
            trigger=record.trigger,
            seed=seed,
            paths=paths,
            seconds=total,
        ))

        print(f"💾 已保存 {len(paths)} 张:")
        for path in paths:
            print(f"   ✅ {path}")
        print(
            f"⏱️  采样 {meta['steps']} 步 / 总耗时 {total:.1f}s "
            f"({meta['steps'] / max(total, 1e-6):.2f} it/s) | 正向 token {meta['pos_tokens']} | "
            f"初始 sigma {meta['init_sigma']:.4f}"
        )
        print(f"📊 {self.engine.memory_text()}")
        print("🔌 已卸载本轮 LoRA（disable），准备下一条提示词")
        return True

    def _free_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _shorten(text: str, limit: int) -> str:
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit] + " …"

    @staticmethod
    def read_prompt_lines(prompt_file: Path) -> List[str]:
        if not prompt_file or not Path(prompt_file).is_file():
            raise FileNotFoundError(f"❌ 提示词文件不存在: {prompt_file}")
        lines: List[str] = []
        try:
            with open(prompt_file, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        lines.append(line)
        except OSError as exc:
            raise RuntimeError(f"❌ 读取提示词文件失败: {exc}") from exc
        if not lines:
            raise RuntimeError(f"⚠️  提示词文件为空: {prompt_file}")
        return lines

    def preview_plan(self, lines: Sequence[str]) -> None:
        print("\n🗺️  阶段二推理计划（类别 → 阶段一最优 LoRA → 触发词）")
        missing = 0
        for line in lines:
            category, _ = parse_prompt_line(line)
            try:
                selected = self.resolve_selected_lora(category)
                trigger = lora_trigger_word(selected)
                mark = "✅"
                available = {path.name for path in self.engine.lora_files}
                extra = "" if selected in available else "  ⚠️ 专家库中没有该文件"
                print(f"   {mark} {category:<24} → {selected:<40} 触发词 {trigger}{extra}")
            except KeyError:
                missing += 1
                print(f"   ❌ {category:<24} → 未在 selection.json 中找到")
        if missing:
            print(f"⚠️  有 {missing} 条提示词缺少阶段一选择结果，运行时将跳过")

    def run_file(self, prompt_file: Path, cycles: int = 1) -> None:
        lines = self.read_prompt_lines(prompt_file)
        total = len(lines)
        cycles = max(int(cycles), 1)
        print(f"\n📄 提示词文件: {prompt_file}")
        print(f"📋 共 {total} 行（每行一次推理） | 🔁 整体循环轮次: {cycles} 次")
        self.preview_plan(lines)
        print("─" * 78)

        total_ok, total_fail = 0, 0
        interrupted = False
        for cycle in range(1, cycles + 1):
            print(f"\n🔄 ===== 整体循环轮次 {cycle}/{cycles} 开始 =====")
            ok, fail = 0, 0
            for idx, line in enumerate(lines, 1):
                category, _ = parse_prompt_line(line)
                print(f"\n🔎 [{idx}/{total}] 处理类别词: {category or '(空)'}")
                try:
                    if self.run_line(line):
                        ok += 1
                    else:
                        fail += 1
                except KeyboardInterrupt:
                    print("\n⏹️  用户中断，停止后续推理。")
                    interrupted = True
                    self.engine.disable_all_lora()
                    break
                except Exception as exc:
                    print(f"❌ 该行处理出现异常: {type(exc).__name__}: {exc}")
                    fail += 1
                    self.engine.disable_all_lora()
                    self._free_cache()
                    continue
            total_ok += ok
            total_fail += fail
            print(f"\n🏁 循环轮次 {cycle}/{cycles} 结束：成功 {ok} 轮，失败/跳过 {fail} 轮")
            if interrupted:
                break

        print("\n" + "=" * 78)
        print(
            f"🏁 全部推理结束（共 {cycles} 轮循环）：成功 {total_ok} 轮，"
            f"失败/跳过 {total_fail} 轮，"
            f"共生成 {sum(len(item.paths) for item in self.history)} 张图像"
        )
        print(f"📁 输出目录: {Path(self.cfg.output_dir).expanduser()}（每个类别词一个子文件夹）")
        print("=" * 78)

    def show_summary(self) -> None:
        if not self.history:
            print("📭 本次没有成功生成的记录")
            return
        print(f"\n📜 生成记录（共 {len(self.history)} 条）")
        for item in self.history:
            print(
                f"   #{item.index:03d} [{item.category}] seed={item.seed:<6} "
                f"{item.seconds:5.1f}s  LoRA={item.selected_lora} 触发词={item.trigger}"
            )
            for path in item.paths:
                print(f"        -> {path}")


# ---------------------------------------------------------------------------
# 启动交互
# ---------------------------------------------------------------------------
def ask_yes(prompt_text: str, default: bool = False) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    try:
        ans = input(f"{prompt_text} {hint}: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if not ans:
        return default
    return ans in ("y", "yes", "是", "1")


def print_banner(engine: SDXLEulerEngine, cfg: GenConfig, prompt_file: Path,
                 selection: Dict[str, Any]) -> None:
    print("=" * 78)
    print("🚀 B4 阶段二 · LoRA Retrieval Baseline 推理 (Euler + simple)")
    print("📦 模型常驻显存 · 全部 LoRA disable · 按阶段一结果逐条 enable")
    if torch.cuda.is_available():
        print(f"🖥️  {torch.cuda.get_device_name(engine.device)} | {CUDA_VISIBLE_NOTE}")
    print(f"⚙️  {cfg.summary()}")
    print(f"📁 底模目录: {cfg.model_dir}")
    print(f"🧩 LoRA 专家库: {engine.lora_dir} | 扫描 {len(engine.lora_files)} 个")
    print(f"📌 阶段一选择: {selection['path']}")
    print(f"   n_timesteps={selection.get('n_timesteps')} | selection.lora_scale={selection.get('lora_scale')}")
    print(f"📄 提示词文件: {prompt_file}")
    print(f"🖼️  输出目录: {cfg.output_dir}")
    print("💡 本阶段只做推理，不计算 CLIP / DINOv2 / FID")
    print("=" * 78)


def validate_selection_against_bank(selection: Dict[str, Any], lora_files: Sequence[Path]) -> None:
    available = {path.name for path in lora_files}
    missing = sorted({
        filename for filename in selection["selected_lora"].values()
        if filename not in available
    })
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"❌ selection.json 引用了专家库中不存在的 LoRA: {joined}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    args = parse_args()

    if not torch.cuda.is_available():
        print("❌ 未检测到可用的 CUDA 设备，任务要求加载到 GPU 上推理")
        return 2

    device = torch.device("cuda", CUDA_LOCAL_INDEX)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    try:
        selection = load_selection_json(Path(args.selection).expanduser())
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc))
        return 2

    cfg = GenConfig(
        width=int(args.width), height=int(args.height), batch_size=int(args.batch_size),
        steps=int(args.steps), guidance=float(args.guidance), denoise=float(args.denoise),
        seed=args.seed, negative_prompt=args.negative_prompt or "",
        output_dir=Path(args.output_dir).expanduser(),
        dtype=args.dtype, vae_dtype=args.vae_dtype,
        model_dir=Path(args.model_dir), variant=args.variant,
        lora_weight=float(args.lora_weight),
        loop_count=int(args.loop_count),
    )
    try:
        cfg.validate()
    except ValueError as exc:
        print(str(exc))
        return 2

    if abs(cfg.lora_weight - float(selection["lora_scale"])) > 1e-8:
        print(
            f"⚠️  命令行 LoRA 权重 {cfg.lora_weight:g} 与 selection.json 的 "
            f"lora_scale={selection['lora_scale']:g} 不一致，将使用命令行值"
        )

    engine = SDXLEulerEngine(
        model_dir=cfg.model_dir, device=device, dtype=cfg.dtype,
        vae_dtype=cfg.vae_dtype, variant=cfg.variant,
        lora_dir=Path(args.lora_dir).expanduser(),
        lora_weight=cfg.lora_weight, verbose=not args.quiet,
    )

    try:
        engine.scan_lora_expert_bank()
        validate_selection_against_bank(selection, engine.lora_files)
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc))
        return 2

    prompt_file = Path(args.prompt_file).expanduser()
    if not prompt_file.is_file():
        print(f"❌ 提示词文件不存在: {prompt_file}")
        return 2

    print_banner(engine, cfg, prompt_file, selection)

    if not args.yes and not args.quiet:
        print("\n🤖 准备开始 B4 阶段二批量推理，请确认：")
        print(f"   • 底模: {cfg.model_dir}")
        print(f"   • LoRA 专家库: {engine.lora_dir}（{len(engine.lora_files)} 个，全部 disable，权重 {cfg.lora_weight:g}）")
        print(f"   • 阶段一选择: {selection['path']}（{len(selection['selected_lora'])} 个类别）")
        print(f"   • 提示词文件: {prompt_file}")
        print(f"   • 输出目录: {cfg.output_dir}")
        print(f"   • 批次: {cfg.batch_size} | 整体循环: {cfg.loop_count} | 步数: {cfg.steps}")
        print("   • 每条提示词会在开头追加所选 LoRA 的触发词")
        if not ask_yes("是否开始批量推理？", default=False):
            print("👋 已取消，未执行任何推理。")
            return 0

    try:
        engine.load()
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"❌ 模型加载失败: {exc}")
        return 2
    except KeyboardInterrupt:
        print("\n⏹️  加载被中断")
        return 130

    if not args.no_warmup:
        print("🔥 正在预热采样链路…")
        engine.warmup(cfg)

    session = Phase2InferenceSession(engine, cfg, selection)
    try:
        session.run_file(prompt_file, cycles=cfg.loop_count)
    except KeyboardInterrupt:
        print("\n👋 已退出")
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc))
        engine.unload()
        return 2
    finally:
        try:
            session.show_summary()
        except Exception:
            pass

    print("🧹 正在释放显存…")
    try:
        engine.unload()
    except Exception as exc:
        print(f"⚠️  释放显存时出错: {exc}")
    print("👋 已退出，感谢使用！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
