#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 SDXL (diffusers) 推理脚本 —— K 折留一交叉验证版（基于 v3 模板）
================================================================

在 tools/v3_sdxl_euler_simple_interactive_inference.py 基础上迭代开发：
**完全保留** v3 的 SDXL 模型加载 / 文本编码 / Euler 采样 / VAE 解码 逻辑，
并新增「K 折留一交叉验证 (leave-one-out)」批处理推理能力。

核心设计（按任务要求）：
 1. 加载 SDXL 底模进入 GPU 显存（常驻，模型只加载一次）。
 2. 扫描 LoRA 专家库（20 个类别），全部加载进显存，初始全部禁用 (disable)。
    每个 LoRA 的挂载权重 = 1/20 = 0.05，20 个权重总和 = 1.0。
 3. 读取提示词文本文件，按行读取；每行第一个英文逗号 `,` 之前的词为类别词，
    类别词本身也参与推理（整行作为提示词送入模型）。
 4. 解析每个 LoRA 文件名的类别词（文件名第一个短横线 `-` 之前的词）。
 5. 留一交叉验证：将「提示词类别词」与「LoRA 类别词」比对，
    匹配的 LoRA 该轮禁用，未匹配的 LoRA 该轮启用。
 6. 推理 → 保存图片 → 继续下一条提示词。
 7. batch_size 默认 1，整体外层循环次数默认为 1。
 8. 结果保存到 output/<类别词>/ 子目录，文件命名：
    <类别词>_<8位年月日>_<时分秒>_<推理序号>.png
 9. 程序具备良好健壮性（异常捕获 / 资源回收 / 路径校验）与交互性（emoji 提示）。

运行示例：
    python3 src/sdxl_kfold_lora_inference.py
    python3 src/sdxl_kfold_lora_inference.py --loop-count 1 --batch-size 1
    python3 src/sdxl_kfold_lora_inference.py --prompt-file /path/to/prompt.txt
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# CUDA 设备可见性预配置（必须在 import torch 之前执行）—— 逻辑与 v3 完全一致
# ---------------------------------------------------------------------------
MIN_CUDA_CAPABILITY = (7, 5)

# 兜底：万一无法按算力筛选（如 nvidia-smi 不可用），仍屏蔽特定告警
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
# 默认配置
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = Path("/mnt/LData/SDXL_Model/model/stable-diffusion-xl-base-1.0")
DEFAULT_OUTPUT_DIR = Path("/mnt/WDData/ShipLoraHub/B3/output")
DEFAULT_LORA_DIR = Path("/mnt/LData/SDXL_Model/model/expert_bank_lora")
DEFAULT_PROMPT_FILE = Path("/mnt/LData/ShipLoraHub/Data_Prompt/VesselsExperience_prompt_1000.txt")

# LoRA 专家库：每个 LoRA 权重 = 1/20，20 个总和为 1.0
NUM_LORA_CLASSES = 20
LORA_WEIGHT = 1.0 / NUM_LORA_CLASSES  # 0.05

# 画布与批次
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_BATCH_SIZE = 1
DEFAULT_LOOP_COUNT = 1

# CLIP 文本内容（负向提示词默认通用画质/畸形类）
DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, missing fingers, extra fingers, extra digits, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, "
    "username, blurry, deformed, disfigured, mutated, ugly, duplicate, morbid, mutilated, "
    "poorly drawn face, gross proportions, out of frame, text, error, bad composition, "
    "cloned face, cartoon, 3d render, painting, drawing, sketch, unnatural skin, plastic skin"
)

# 引导（CFG）设置
DEFAULT_GUIDANCE_SCALE = 5.5

# 采样器设置
DEFAULT_STEPS = 25          # 步数
DEFAULT_DENOISE = 1.0       # 降噪强度 100%
SEED_BITS = 16              # 16 位噪波随机种（0 ~ 65535）

VAE_SCALE_FACTOR = 8        # SDXL：潜空间为输入的 1/8
LATENT_CHANNELS = 4         # SDXL VAE 潜空间通道数

# CLIP 长提示词分块参数
CLIP_MAX_LENGTH = 77
CLIP_CONTENT_LENGTH = CLIP_MAX_LENGTH - 2

# 健壮性参数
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
# 通用工具函数
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SDXL (diffusers) K 折留一交叉验证推理 —— 基于 v3 模板",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="diffusers 格式的 SDXL 模型目录")
    parser.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR,
                        help="SDXL LoRA 专家库目录（20 个类别）")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE,
                        help="提示词文本文件（每行一条，第一个逗号前为类别词）")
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
    parser.add_argument("--lora-weight", type=float, default=LORA_WEIGHT,
                        help="每个 LoRA 挂载权重（默认 1/20 = 0.05）")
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


# ---------------------------------------------------------------------------
# CLIP 文本编码（长提示词分块 + 双编码器 + 池化向量）
# ---------------------------------------------------------------------------
def chunk_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[list[int]]:
    """把任意长度的文本切成若干个 77 token 的 chunk（绕开 CLIP 长度限制）。"""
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
    """只做分词、不过模型，快速估算 chunk 数。"""
    content_len = max(len(_content_token_ids(tokenizer, text)), 1)
    return max(1, (content_len + CLIP_CONTENT_LENGTH - 1) // CLIP_CONTENT_LENGTH)


def _content_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[int]:
    """获取不含特殊 token 的完整 token id 序列，绕过 Transformers 长度提示。"""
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
    """逐 chunk 过一个 CLIP 文本编码器，沿 token 维度拼接 hidden states。"""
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
    """长提示词编码：正/负向都按 chunk 处理，拼接后交给 UNet。"""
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
        negative_pooled_prompt_embeds = (
            neg_pooled if neg_pooled is not None else torch.zeros_like(pooled_prompt_embeds)
        )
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
# 空 latent 与初始噪波
# ---------------------------------------------------------------------------
def create_empty_latent(batch_size: int, height: int, width: int,
                        device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """空 latent 画布（全 0），形状 [B, 4, H/8, W/8]。"""
    latent_h, latent_w = height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR
    return torch.zeros(
        (batch_size, LATENT_CHANNELS, latent_h, latent_w),
        device=device, dtype=dtype,
    )


def create_initial_noise(empty_latent: torch.Tensor, seed: int,
                         init_sigma: float) -> torch.Tensor:
    """按 16 位随机种生成噪波，并按初始 sigma 缩放后叠加到空 latent 上。"""
    generator = torch.Generator(device=empty_latent.device).manual_seed(seed)
    noise = randn_tensor(
        empty_latent.shape,
        generator=generator,
        device=empty_latent.device,
        dtype=empty_latent.dtype,
    )
    return empty_latent + noise * init_sigma


def decode_latents(vae: AutoencoderKL, latents: torch.Tensor) -> list[Image.Image]:
    """VAE 解码潜空间向量 -> 图像（批量返回 PIL 图像列表）。"""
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
        if not (1 <= self.loop_count <= MAX_LOOP_COUNT):
            raise ValueError(f"❌ loop_count={self.loop_count} 超出范围 [1, {MAX_LOOP_COUNT}]")
        if self.dtype not in ("fp16", "bf16", "fp32") or self.vae_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("❌ dtype / vae_dtype 只能是 fp16 / bf16 / fp32")

    def summary(self) -> str:
        seed_text = "随机(16位)" if self.seed is None else str(self.seed)
        return (f"画布 {self.width}x{self.height} | 批次 {self.batch_size} | "
                f"步数 {self.steps} | CFG {self.guidance:g} | 降噪 {self.denoise:g} | "
                f"循环 {self.loop_count} | 种子 {seed_text} | 精度 {self.dtype}/vae-{self.vae_dtype}")

    def next_seed(self) -> int:
        return make_seed(self.seed)


# ---------------------------------------------------------------------------
# 常驻显存的推理引擎（保留 v3 加载/采样逻辑，新增 LoRA 留一激活）
# ---------------------------------------------------------------------------
@dataclass
class LoraEntry:
    adapter_name: str
    category: str
    path: Path


class SDXLKFoldEngine:
    """模型一次性加载后常驻 GPU 显存，供多轮留一交叉验证推理复用。"""

    def __init__(self, model_dir: Path, device: torch.device, dtype: str, vae_dtype: str,
                 variant: Optional[str] = None, lora_dir: Path = DEFAULT_LORA_DIR,
                 lora_weight: float = LORA_WEIGHT, verbose: bool = True):
        self.model_dir = model_dir
        self.device = device
        self.dtype_name = dtype
        self.vae_dtype_name = vae_dtype
        self.variant = variant
        self.lora_dir = Path(lora_dir)
        self.lora_weight = lora_weight
        self.verbose = verbose

        self.components: Dict[str, object] = {}
        self.scheduler: Optional[EulerDiscreteScheduler] = None
        self.loaded = False
        self.load_seconds = 0.0
        self.lora_catalog: List[LoraEntry] = []   # 已加载的所有 LoRA（初始全部禁用）
        self.lora_loaded = False

    # ---------------- LoRA 专家库扫描 ----------------
    def scan_lora_expert_bank(self) -> List[LoraEntry]:
        """列出 LoRA 专家库权重，并从文件名解析类别词。"""
        self.lora_catalog = []
        if not self.lora_dir.is_dir():
            print(f"⚠️  LoRA 专家库目录不存在: {self.lora_dir}")
            return self.lora_catalog

        entries: List[LoraEntry] = []
        for path in sorted(self.lora_dir.glob("*.safetensors")):
            if not path.is_file():
                continue
            # 文件名第一个短横线 '-' 之前的词为类别词
            category = path.stem.split("-", 1)[0].strip()
            if not category:
                print(f"⚠️  跳过无法解析类别的 LoRA 文件: {path.name}")
                continue
            entries.append(LoraEntry(adapter_name=f"lora_{category}", category=category, path=path))

        self.lora_catalog = entries
        print(f"📚 LoRA 专家库: {self.lora_dir}")
        if entries:
            print(f"发现 {len(entries)} 个 LoRA 权重文件（类别词自动解析）：")
            for entry in entries:
                print(f"  - {entry.path.name}  →  类别 [{entry.category}]")
        else:
            print("未发现 .safetensors LoRA 权重文件")
        return self.lora_catalog

    def _load_lora_expert_bank(self) -> None:
        """把专家库中的所有 Kohya SDXL LoRA 挂载到已加载的 SDXL UNet。

        全部以固定权重 lora_weight（默认 1/20 = 0.05）注册；注册后整体禁用，
        留一交叉验证时再按需激活子集（每个启用 LoRA 仍保持 0.05 权重）。
        """
        if not self.lora_catalog:
            return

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
        loader = StableDiffusionXLPipeline(
            **{key: value for key, value in pipeline_args.items() if key in accepted}
        )

        adapter_names: list[str] = []
        for entry in self.lora_catalog:
            try:
                raw_state_dict = load_safetensors(str(entry.path), device="cpu")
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
                        adapter_name=entry.adapter_name,
                    )
            except (TypeError, AttributeError, ValueError, KeyError) as exc:
                raise RuntimeError(
                    f"LoRA {entry.path.name} 的 Kohya SDXL 权重无法映射到当前 UNet: {exc}"
                ) from exc
            adapter_names.append(entry.adapter_name)

        if not hasattr(self.components["unet"], "set_adapters"):
            raise RuntimeError("当前 diffusers 版本不支持多 LoRA 适配器激活，请升级 diffusers")
        # 注册全部 LoRA 并赋予固定权重；随后整体禁用（留一验证时再启用子集）
        self.components["unet"].set_adapters(adapter_names, weights=[self.lora_weight] * len(adapter_names))
        self._disable_all_loras()
        self.lora_loaded = True
        if self.verbose:
            print(f"🧩 已挂载 LoRA 专家库: {len(adapter_names)} 个 | "
                  f"每个权重 {self.lora_weight:g} | 总权重 {self.lora_weight * len(adapter_names):g} | "
                  f"初始状态: 全部禁用 (disable)")

    def _disable_all_loras(self) -> None:
        """将所有 LoRA 适配器设为禁用状态。"""
        unet = self.components["unet"]
        try:
            if hasattr(unet, "set_adapters"):
                unet.set_adapters([], weights=[])
            if hasattr(unet, "disable_lora"):
                unet.disable_lora()
        except Exception:
            if hasattr(unet, "disable_lora"):
                try:
                    unet.disable_lora()
                except Exception:
                    pass

    def set_active_loras_by_category(self, exclude_category: Optional[str]) -> Tuple[List[str], int]:
        """留一交叉验证：启用除 exclude_category 之外所有已加载 LoRA。

        返回 (实际启用的 adapter 名列表, 启用数量)。
        """
        unet = self.components["unet"]
        if not self.lora_loaded:
            return [], 0

        enabled: List[str] = []
        matched = 0
        for entry in self.lora_catalog:
            if exclude_category is not None and entry.category == exclude_category:
                matched += 1
                continue  # 匹配的 LoRA 该轮禁用
            enabled.append(entry.adapter_name)

        if not hasattr(unet, "set_adapters"):
            raise RuntimeError("当前 diffusers 版本不支持多 LoRA 适配器激活")
        if hasattr(unet, "enable_lora"):
            unet.enable_lora()
        unet.set_adapters(enabled, weights=[self.lora_weight] * len(enabled))
        return enabled, matched

    # ---------------- 加载 ----------------
    def load(self) -> None:
        """逐个加载部件并搬到 GPU。"""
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

            # LoRA 专家库：全部加载并初始化为禁用
            if self.lora_catalog:
                bar.set_description("🧩 挂载 LoRA 专家库（全部禁用）")
                self._load_lora_expert_bank()
            elif self.verbose:
                print("🧩 未扫描到 LoRA，仅使用 SDXL 底模")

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
        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            module = self.components.pop(key, None)
            try:
                del module
            except Exception:
                pass
        self.components.clear()
        self.scheduler = None
        self.lora_catalog.clear()
        self.lora_loaded = False
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def _free_cache(self) -> None:
        """推理异常后释放冗余显存缓存，便于继续后续轮次。"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_loaded(self) -> None:
        if not self.loaded or not self.components:
            raise RuntimeError("❌ 模型尚未加载，请先调用 load()")

    def memory_text(self) -> str:
        if not torch.cuda.is_available():
            return "显存: 无 CUDA"
        allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        total = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
        return f"显存 {allocated:.2f}GB / 预留 {reserved:.2f}GB / 共 {total:.2f}GB"

    # ---------------- 采样 ----------------
    def _run_sampler(self, latents: torch.Tensor, cond_hidden: torch.Tensor,
                     cond_pooled: torch.Tensor, timesteps: torch.Tensor,
                     width: int, height: int, guidance_scale: float,
                     progress: InferenceProgress) -> torch.Tensor:
        """Euler + simple 采样（基础 CFG 引导）。"""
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

    # ---------------- 一轮完整推理 ----------------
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

    # ---------------- 预热 ----------------
    def warmup(self, cfg: GenConfig) -> None:
        if not self.loaded:
            return
        try:
            with torch.inference_mode():
                warm_cfg = GenConfig(
                    width=min(cfg.width, 512), height=min(cfg.height, 512),
                    batch_size=1, steps=1, guidance=cfg.guidance, denoise=1.0,
                    seed=0, negative_prompt=cfg.negative_prompt or "",
                    dtype=cfg.dtype, vae_dtype=cfg.vae_dtype,
                )
                self.generate("warmup", warm_cfg, 0)
        except Exception as exc:
            print(f"⚠️  预热跳过（{type(exc).__name__}: {exc}）")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 提示词解析与结果保存
# ---------------------------------------------------------------------------
def parse_prompt_line(line: str) -> Tuple[str, str]:
    """解析一行提示词。

    返回 (类别词, 完整提示词)。
    规则：第一个英文逗号 `,` 之前为类别词；整行（含类别词）作为推理提示词。
    若没有逗号，则整行视为类别词与提示词一致（类别词取首个空白分隔词）。
    """
    text = line.strip()
    if "," in text:
        category = text.split(",", 1)[0].strip()
    else:
        category = text.split(maxsplit=1)[0].strip() if text else ""
    return category, text


def read_prompt_lines(prompt_file: Path) -> List[str]:
    """读取提示词文件，按行返回非空行（去除首尾空白）。"""
    if not prompt_file.is_file():
        raise FileNotFoundError(f"❌ 提示词文件不存在: {prompt_file}")
    lines: List[str] = []
    try:
        with open(prompt_file, "r", encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                stripped = raw.strip()
                if stripped:
                    lines.append(stripped)
    except OSError as exc:
        raise RuntimeError(f"❌ 读取提示词文件失败: {exc}") from exc
    return lines


def build_output_path(output_root: Path, category: str, infer_index: int) -> Path:
    """构造输出路径：output/<类别词>/<类别词>_YYYYMMDD_HHMMSS_推理序号.png"""
    category_dir = output_root / category
    try:
        category_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"❌ 无法创建类别输出目录 {category_dir}: {exc}") from exc
    now = datetime.now()
    date_part = now.strftime("%Y%m%d")   # 8 位年月日
    time_part = now.strftime("%H%M%S")   # 时分秒
    name = f"{category}_{date_part}_{time_part}_{infer_index:04d}.png"
    return category_dir / name


def save_images(images: Sequence[Image.Image], output_path: Path) -> List[Path]:
    """保存图片，单图直接存，多图追加后缀。"""
    paths: List[Path] = []
    try:
        if len(images) == 1:
            images[0].save(output_path)
            paths.append(output_path)
        else:
            stem = output_path.stem
            parent = output_path.parent
            suffix = output_path.suffix
            for offset, image in enumerate(images):
                path = parent / f"{stem}_{offset:02d}{suffix}"
                image.save(path)
                paths.append(path)
    except OSError as exc:
        raise RuntimeError(f"❌ 图像保存失败: {exc}") from exc
    return paths


# ---------------------------------------------------------------------------
# 留一交叉验证主流程
# ---------------------------------------------------------------------------
def print_banner(cfg: GenConfig, engine: SDXLKFoldEngine, prompt_file: Path,
                 num_prompts: int) -> None:
    print("=" * 78)
    print("🚀 SDXL K 折留一交叉验证推理 (Euler + simple) —— 模型常驻显存")
    if torch.cuda.is_available():
        print(f"🖥️  {torch.cuda.get_device_name(engine.device)} | {CUDA_VISIBLE_NOTE}")
    print(f"⚙️  {cfg.summary()}")
    print(f"📂 模型: {engine.model_dir}")
    print(f"🧩 LoRA 专家库: {engine.lora_dir} | {len(engine.lora_catalog)} 个（初始全部禁用）")
    print(f"📝 提示词文件: {prompt_file} | 有效提示词 {num_prompts} 条")
    print(f"📁 输出目录: {cfg.output_dir}（按类别创建子文件夹）")
    print("💡 留一验证：每轮启用除「提示词类别」之外所有 LoRA（各 0.05 权重）")
    print("=" * 78)


def run_kfold_inference(engine: SDXLKFoldEngine, cfg: GenConfig,
                        prompt_file: Path, quiet: bool = False) -> int:
    """执行留一交叉验证推理主循环。"""
    prompt_lines = read_prompt_lines(prompt_file)
    if not prompt_lines:
        print("⚠️  提示词文件为空，没有可推理的内容。")
        return 0

    print_banner(cfg, engine, prompt_file, len(prompt_lines))

    # 预扫描每个提示词类别在 LoRA 库中是否存在匹配
    lora_categories = {entry.category for entry in engine.lora_catalog}

    infer_index = 0          # 全局推理序号（跨循环、跨提示词递增）
    total_saved = 0
    total_failed = 0
    round_no = 0

    try:
        for loop in range(1, cfg.loop_count + 1):
            if cfg.loop_count > 1:
                print(f"\n🔁 外层循环 第 {loop}/{cfg.loop_count} 轮")
            for line_no, line in enumerate(prompt_lines, start=1):
                category, prompt = parse_prompt_line(line)
                round_no += 1
                infer_index += 1

                # 留一：启用除匹配类别之外所有 LoRA
                exclude = category if category in lora_categories else None
                enabled, matched = engine.set_active_loras_by_category(exclude)
                if exclude is None:
                    print(f"\n🟡 第 {round_no} 条 | 行 {line_no} | 类别 [{category}] "
                          f"⚠️  未在 LoRA 库中匹配 → 启用全部 {len(enabled)} 个 LoRA")
                else:
                    print(f"\n🟢 第 {round_no} 条 | 行 {line_no} | 类别 [{category}] "
                          f"🔒 禁用 {matched} 个匹配 LoRA，启用 {len(enabled)} 个其余 LoRA")

                seed = cfg.next_seed()
                if not quiet:
                    print(f"🎲 种子 {seed} ({SEED_BITS}位) | {cfg.summary()}")
                    print(f"📝 提示词: {prompt[:90]}…" if len(prompt) > 90 else f"📝 提示词: {prompt}")

                try:
                    images, meta = engine.generate(prompt, cfg, seed)
                except KeyboardInterrupt:
                    print("\n⏹️  已中断本轮生成，准备继续下一条…")
                    engine._free_cache()
                    infer_index -= 1
                    round_no -= 1
                    continue
                except torch.cuda.OutOfMemoryError as exc:
                    print(f"\n🔥 显存不足: {exc}")
                    print("💡 建议：调小 --width/--height、或 --dtype fp16 后重试")
                    engine._free_cache()
                    infer_index -= 1
                    round_no -= 1
                    total_failed += 1
                    continue
                except RuntimeError as exc:
                    msg = str(exc)
                    if "out of memory" in msg.lower():
                        print(f"\n🔥 显存不足: {msg}")
                        engine._free_cache()
                        infer_index -= 1
                        round_no -= 1
                        total_failed += 1
                        continue
                    print(f"\n❌ 推理失败: {type(exc).__name__}: {msg}")
                    engine._free_cache()
                    infer_index -= 1
                    round_no -= 1
                    total_failed += 1
                    continue
                except Exception as exc:
                    print(f"\n❌ 推理失败: {type(exc).__name__}: {exc}")
                    engine._free_cache()
                    infer_index -= 1
                    round_no -= 1
                    total_failed += 1
                    continue

                # 保存结果到 output/<类别>/ 子目录
                try:
                    out_path = build_output_path(cfg.output_dir, category or "unknown", infer_index)
                    paths = save_images(images, out_path)
                except RuntimeError as exc:
                    print(str(exc))
                    infer_index -= 1
                    round_no -= 1
                    total_failed += 1
                    continue

                total_saved += len(paths)
                for path in paths:
                    print(f"   ✅ 已保存: {path}")
                if not quiet:
                    print(f"⏱️  {meta['steps']} 步 / {meta['seconds']:.1f}s | "
                          f"正向 token {meta['pos_tokens']} | sigma {meta['init_sigma']:.4f}")
                    print(f"📊 {engine.memory_text()}")
    except KeyboardInterrupt:
        print("\n👋 收到中断信号，收尾中…")

    # 汇总
    print("\n" + "=" * 78)
    print(f"📊 推理汇总：成功保存 {total_saved} 张 | 失败 {total_failed} 条 | "
          f"共处理 {round_no} 条提示词")
    print(f"📁 输出根目录: {cfg.output_dir}")
    print("=" * 78)
    return total_failed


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

    cfg = GenConfig(
        width=int(args.width), height=int(args.height), batch_size=int(args.batch_size),
        steps=int(args.steps), guidance=float(args.guidance), denoise=float(args.denoise),
        seed=args.seed, negative_prompt=args.negative_prompt or "",
        output_dir=Path(args.output_dir).expanduser(),
        dtype=args.dtype, vae_dtype=args.vae_dtype,
        model_dir=Path(args.model_dir), variant=args.variant,
        loop_count=int(args.loop_count),
    )
    try:
        cfg.validate()
    except ValueError as exc:
        print(str(exc))
        return 2

    if not args.prompt_file.is_file():
        print(f"❌ 提示词文件不存在: {args.prompt_file}")
        return 2
    if not args.lora_dir.is_dir():
        print(f"⚠️  LoRA 专家库目录不存在: {args.lora_dir}（将以纯底模推理）")

    engine = SDXLKFoldEngine(
        model_dir=cfg.model_dir, device=device, dtype=cfg.dtype,
        vae_dtype=cfg.vae_dtype, variant=cfg.variant,
        lora_dir=Path(args.lora_dir).expanduser(),
        lora_weight=float(args.lora_weight), verbose=not args.quiet,
    )
    engine.scan_lora_expert_bank()

    # 启动确认（除非 --yes）
    if not args.yes:
        try:
            answer = input(
                f"\n🤖 即将开始 K 折留一交叉验证推理：\n"
                f"   提示词 {args.prompt_file.name} | LoRA {len(engine.lora_catalog)} 个 "
                f"| 循环 {cfg.loop_count} 次 | 批次 {cfg.batch_size}\n"
                f"   确认开始？[y/N]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
            print("\n未收到确认，已取消。")
            return 0
        if answer not in {"y", "yes"}:
            print("👋 已取消，未做任何推理。")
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
        engine.warmup(cfg)

    failed = run_kfold_inference(engine, cfg, Path(args.prompt_file), quiet=args.quiet)

    print("🧹 正在释放显存…")
    try:
        engine.unload()
    except Exception as exc:
        print(f"⚠️  释放显存时出错: {exc}")
    print("👋 推理结束，感谢使用！")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
