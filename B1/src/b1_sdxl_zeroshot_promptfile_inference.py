#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 B1 · SDXL 零样本基线推理程序（基于 v3 模板 · 非交互批处理版）
================================================================

任务定位
--------
本程序是「零样本基线（zero-shot baseline）」：完全不加载任何 LoRA，仅使用
预训练 SDXL 底模进行推理。它基于 tools/v3_sdxl_euler_simple_interactive_inference.py
的 **模型加载 / 编码 / 采样 / 解码** 流程开发，保留 SDXL 的 Euler + simple 采样配置，
并删除了 v3 中与 LoRA 专家库相关的逻辑。

B1 专属需求（非交互批处理）
--------------------------
 1. 程序启动后 **直接读取** 提示词文件并逐行推理，不再进入交互模式。
 2. 模型位置固定为本地 diffusers 格式：/mnt/LData/SDXL_Model/model/stable-diffusion-xl-base-1.0
 3. 提示词逐行读取 txt 文本文件：
    /mnt/LData/SDXL_Model/config/VesselsExperience_prompt_100.txt
    每一行 = 一轮推理的一个提示词；每行第一个英文逗号 `,` 之前的内容为「类别词」，
    类别词本身也参与推理（即整行作为提示词）。
 4. 推理轮次 rounds：默认（省略 / 0）处理整个提示词文件，即逐行推理全部内容；
    --rounds N 可只处理前 N 行；每轮 batch_size 默认 1（一轮产出 batch_size 张图）。
    --run-all 同样表示处理整个提示词文件。
 4.1 整体循环轮次 loop_rounds：把「选定提示词整体」重复推理的次数（外层循环），
    默认 1（即只整体跑一遍提示词文件）；--loop-rounds K 可整体重复 K 次。
 5. 推理结果保存到 output 文件夹下，每个提示词类别都会创建独立子文件夹
    （output/<类别词>/），推理图片归入对应子文件夹；命名规则：
    类别词_时间戳(8位年月日)_时间戳(时分秒)_推理序号.png
    例：output/AircraftCarriers/AircraftCarriers_20261103_143025_01.png
 6. 零样本基线：不加载 LoRA，仅用预训练 SDXL。
 7. 健壮性：参数校验、OOM 捕获与显存回收、单行失败不影响后续、Ctrl+C 安全退出。

运行示例
--------
    # 默认逐行处理整个提示词文件（全量推理）
    python3 src/b1_sdxl_zeroshot_promptfile_inference.py

    # 一次性处理整个提示词文件后退出
    python3 src/b1_sdxl_zeroshot_promptfile_inference.py --run-all

    # 指定轮次 / 批次
    python3 src/b1_sdxl_zeroshot_promptfile_inference.py --rounds 10 --batch-size 4
"""

from __future__ import annotations

import argparse
import inspect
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
# CUDA 设备可见性预配置（必须在 import torch 之前执行）—— 与 v3 逻辑一致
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
    UNet2DConditionModel,
)
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# 默认配置（B1 任务专属）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# SDXL 本地 diffusers 格式模型（零样本基线，仅用底模）
DEFAULT_MODEL_DIR = Path("/mnt/LData/SDXL_Model/model/stable-diffusion-xl-base-1.0")

# 提示词文本文件：逐行读取，每行第一个英文逗号前为类别词
DEFAULT_PROMPT_FILE = Path("/mnt/LData/ShipLoraHub/Data_Prompt/VesselsExperience_prompt_1000.txt")

# 推理结果保存目录（output 文件夹）
DEFAULT_OUTPUT_DIR = Path("/mnt/WDData/ShipLoraHub/B1/output")

# 推理轮次（每行 = 一轮）与每轮批次
# 默认 None / 0 表示处理整个提示词文件（全量逐行推理）
DEFAULT_ROUNDS = None
DEFAULT_BATCH_SIZE = 1
# 整体循环轮次：把「选定提示词整体」重复推理的次数（外层循环），默认 1
DEFAULT_LOOP_ROUNDS = 1

# 画布与批次
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024

# 默认负向提示词（通用画质/畸形类负向词）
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

# 参数合法区间（用于校验）
MIN_SIDE, MAX_SIDE = 256, 2048
MIN_STEPS, MAX_STEPS = 1, 150
MIN_GUIDANCE, MAX_GUIDANCE = 1.0, 30.0
MAX_BATCH_SIZE = 8
MIN_ROUNDS = 1

# 模型加载进度条的总粒度（按权重体积加权）
LOAD_PROGRESS_UNITS = 1000

WEIGHT_PREFIXES = ("diffusion_pytorch_model", "model")

# 文件名非法字符（用于类别词清洗）
_INVALID_FILENAME_CHARS = set('/\\:*?"<>|\t\n\r')


# ---------------------------------------------------------------------------
# 进度条工具（加载进度 / 推理进度）—— 与 v3 一致，零硬依赖回退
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
# 通用工具函数（与 v3 一致）
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B1 · SDXL 零样本基线推理（逐行读取提示词文件，非交互批处理，Euler + simple）",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="diffusers 格式的 SDXL 模型目录")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE,
                        help="逐行读取的提示词文本文件")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help="自动处理的提示词行数（每行 = 一轮）；默认 None/0 = 处理整个文件")
    parser.add_argument("--run-all", action="store_true",
                        help="处理整个提示词文件（忽略 --rounds）")
    parser.add_argument("--loop-rounds", type=int, default=DEFAULT_LOOP_ROUNDS,
                        help="整体循环轮次：把选定提示词整体重复推理的次数（默认 1）")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE_SCALE,
                        help="引导系数 CFG")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--denoise", type=float, default=DEFAULT_DENOISE,
                        help="降噪强度 0~1，1 表示完整 100% 去噪")
    parser.add_argument("--seed", type=int, default=None,
                        help=f"固定噪波随机种；不指定则每轮随机取 {SEED_BITS} 位")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="目标 GPU（如 cuda:0）；脚本会自动屏蔽算力不足的旧卡")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"],
                        help="UNet / 文本编码器计算精度")
    parser.add_argument("--vae-dtype", type=str, default="fp32", choices=["fp16", "bf16", "fp32"],
                        help="VAE 解码精度（fp32 更稳，避免 fp16 溢出）")
    parser.add_argument("--variant", type=str, default=None,
                        help="权重文件变体（如 fp16）；默认按文件名自动探测，'none' 表示标准命名")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="推理图片保存目录")
    parser.add_argument("--no-warmup", action="store_true",
                        help="跳过启动预热")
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
    """Euler 采样器 + simple 调度器（timestep_spacing="trailing"）。"""
    scheduler = EulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
    scheduler.config.timestep_spacing = "trailing"   # simple
    scheduler.config.use_karras_sigmas = False
    scheduler.config.steps_offset = 0
    return scheduler


# ---------------------------------------------------------------------------
# CLIP 文本编码（长提示词分块 + 双编码器 + 池化向量）—— 与 v3 一致
# ---------------------------------------------------------------------------
def chunk_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[list[int]]:
    """把任意长度的文本切成若干个 77 token 的 chunk（沿 75 内容 token 分块）。"""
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
    """长提示词编码：正/负向都按 chunk 处理，拼接后一次性交给 UNet 做同一次扩散。"""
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
    rounds: Optional[int] = DEFAULT_ROUNDS
    loop_rounds: int = DEFAULT_LOOP_ROUNDS
    steps: int = DEFAULT_STEPS
    guidance: float = DEFAULT_GUIDANCE_SCALE
    denoise: float = DEFAULT_DENOISE
    seed: Optional[int] = None            # None → 每轮随机 16 位种子
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    prompt_file: Path = DEFAULT_PROMPT_FILE
    dtype: str = "fp16"
    vae_dtype: str = "fp32"
    model_dir: Path = DEFAULT_MODEL_DIR
    variant: Optional[str] = None

    def validate(self) -> None:
        """参数统一校验，错误以通俗信息抛出。"""
        for name, value in (("width", self.width), ("height", self.height)):
            if value % VAE_SCALE_FACTOR:
                raise ValueError(f"❌ {name}={value} 必须是 {VAE_SCALE_FACTOR} 的倍数")
            if not (MIN_SIDE <= value <= MAX_SIDE):
                raise ValueError(f"❌ {name}={value} 超出范围 [{MIN_SIDE}, {MAX_SIDE}]")
        if not (1 <= self.batch_size <= MAX_BATCH_SIZE):
            raise ValueError(f"❌ batch_size={self.batch_size} 超出范围 [1, {MAX_BATCH_SIZE}]")
        # None / 0 表示处理整个提示词文件，不需要校验下界
        if self.rounds and self.rounds < MIN_ROUNDS:
            raise ValueError(f"❌ rounds={self.rounds} 必须 >= {MIN_ROUNDS}（0 或省略表示处理全部）")
        if self.loop_rounds < 1:
            raise ValueError(f"❌ loop_rounds={self.loop_rounds} 必须 >= 1")
        if not (MIN_STEPS <= self.steps <= MAX_STEPS):
            raise ValueError(f"❌ steps={self.steps} 超出范围 [{MIN_STEPS}, {MAX_STEPS}]")
        if not (MIN_GUIDANCE <= self.guidance <= MAX_GUIDANCE):
            raise ValueError(f"❌ guidance={self.guidance} 超出范围 [{MIN_GUIDANCE}, {MAX_GUIDANCE}]")
        if not (0.0 < self.denoise <= 1.0):
            raise ValueError(f"❌ denoise={self.denoise} 必须在 (0, 1] 之间")
        if self.dtype not in ("fp16", "bf16", "fp32") or self.vae_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("❌ dtype / vae_dtype 只能是 fp16 / bf16 / fp32")

    def summary(self) -> str:
        seed_text = "随机(16位)" if self.seed is None else str(self.seed)
        rounds_text = "全部" if not self.rounds else str(self.rounds)
        return (f"画布 {self.width}x{self.height} | 轮次 {rounds_text} | 整体循环 {self.loop_rounds} | "
                f"批次 {self.batch_size} | "
                f"步数 {self.steps} | CFG {self.guidance:g} | 降噪 {self.denoise:g} | "
                f"种子 {seed_text} | 精度 {self.dtype}/vae-{self.vae_dtype}")

    def next_seed(self) -> int:
        return make_seed(self.seed)


@dataclass
class HistoryItem:
    index: int
    line_no: int
    category: str
    prompt: str
    seed: int
    paths: List[Path] = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# 常驻显存的零样本推理引擎（基于 v3，移除 LoRA）
# ---------------------------------------------------------------------------
class SDXLZeroShotEngine:
    """模型一次性加载后常驻 GPU 显存，供多轮推理复用。零样本基线：不加载 LoRA。"""

    def __init__(self, model_dir: Path, device: torch.device, dtype: str, vae_dtype: str,
                 variant: Optional[str] = None, verbose: bool = True):
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype_name = dtype
        self.vae_dtype_name = vae_dtype
        self.variant = variant
        self.verbose = verbose

        self.components: Dict[str, object] = {}
        self.scheduler: Optional[EulerDiscreteScheduler] = None
        self.loaded = False
        self.load_seconds = 0.0

    # ---------------- 加载 ----------------
    def load(self) -> None:
        """逐个加载部件并搬到 GPU，用进度条显示加载进度（权重按体积加权）。"""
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
            print("🧩 零样本基线模式：不加载任何 LoRA，仅使用预训练 SDXL 底模")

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
        """释放模型与显存。"""
        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            module = self.components.pop(key, None)
            try:
                del module
            except Exception:
                pass
        self.components.clear()
        self.scheduler = None
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def reload(self) -> None:
        self.unload()
        self.load()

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

    def print_memory(self) -> None:
        print(f"📊 {self.memory_text()}")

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
        """用极小代价走一遍完整链路，触发 cuDNN 自动调优。"""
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
# 类别词提取与图片命名（B1 专属）
# ---------------------------------------------------------------------------
def sanitize_category(raw: str) -> str:
    """清洗类别词，去除文件名非法字符，空白转下划线。"""
    cat = (raw or "").strip()
    if not cat:
        return "unknown"
    out: list[str] = []
    for ch in cat:
        out.append("_" if (ch in _INVALID_FILENAME_CHARS or ch == "," or ch == " ") else ch)
    cleaned = "".join(out).strip("_")
    return cleaned or "unknown"


def extract_category(line: str) -> str:
    """取第一个英文逗号前的内容作为类别词（清洗后用于命名）。"""
    return sanitize_category(line.split(",", 1)[0])


def _ensure_output_dir(output_dir: Path) -> Path:
    out = Path(output_dir).expanduser()
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"❌ 无法创建输出目录 {out}: {exc}") from exc
    if not os.access(out, os.W_OK):
        raise RuntimeError(f"❌ 输出目录不可写: {out}")
    return out


def save_round_images(images: Sequence[Image.Image], output_dir: Path,
                      category: str) -> List[Path]:
    """按命名规则保存一轮 batch 图片到「output/类别子文件夹/」下：
    类别词_YYYYMMDD_HHMMSS_序号.png。"""
    base = _ensure_output_dir(output_dir)
    # 为每个提示词类别创建独立子文件夹，便于按类别归集推理结果
    out = base / category
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"❌ 无法创建类别子目录 {out}: {exc}") from exc
    now = datetime.now()
    date_str = now.strftime("%Y%m%d")   # 8 位年月日
    time_str = now.strftime("%H%M%S")   # 时分秒
    paths: List[Path] = []
    try:
        for offset, image in enumerate(images, start=1):
            name = f"{category}_{date_str}_{time_str}_{offset:02d}.png"
            path = out / name
            # 健壮性：避免同名覆盖
            guard = 1
            while path.exists():
                name = f"{category}_{date_str}_{time_str}_{offset:02d}_{guard}.png"
                path = out / name
                guard += 1
            image.save(path)
            paths.append(path)
    except OSError as exc:
        raise RuntimeError(f"❌ 图像保存失败: {exc}") from exc
    return paths


def load_prompt_lines(prompt_file: Path) -> List[str]:
    """读取提示词文件，返回所有行（不含行尾换行符）。"""
    path = Path(prompt_file).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"❌ 提示词文件不存在: {path}")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError as exc:
        raise RuntimeError(f"❌ 读取提示词文件失败: {exc}") from exc


# ---------------------------------------------------------------------------
# 非交互批处理运行器
# ---------------------------------------------------------------------------
class ZeroShotRunner:
    """直接逐行读取提示词文件并执行推理（无交互）。"""

    def __init__(self, engine: SDXLZeroShotEngine, cfg: GenConfig):
        self.engine = engine
        self.cfg = cfg
        self.history: List[HistoryItem] = []
        self.round = 0
        self.ok_count = 0
        self.fail_count = 0

    def _free_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _shorten(text: str, limit: int) -> str:
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit] + " …"

    def run_line(self, line: str, line_no: int) -> bool:
        raw = line.rstrip("\r")
        if not raw.strip():
            return False

        category = extract_category(raw)
        prompt = raw  # 整行作为提示词，类别词天然参与推理
        cfg = self.cfg

        try:
            cfg.validate()
        except ValueError as exc:
            print(f"{exc}（已跳过本行）")
            return False

        seed = cfg.next_seed()
        self.round += 1
        print(f"\n🟢 第 {self.round} 轮 | 文件行 #{line_no + 1} | 类别「{category}」"
              f"| 种子 {seed} ({SEED_BITS}位) | {cfg.summary()}")
        print(f"📝 提示词: {self._shorten(prompt, 90)}")

        started = time.time()
        try:
            images, meta = self.engine.generate(prompt, cfg, seed)
        except KeyboardInterrupt:
            print("\n⏹️  收到中断信号，已停止后续推理。")
            self._free_cache()
            self.round -= 1
            raise
        except torch.cuda.OutOfMemoryError as exc:
            print(f"\n🔥 显存不足: {exc}")
            print("💡 建议：调小 --width/--height、将 --batch-size 设为 1、或 --dtype fp16 后重试")
            self._free_cache()
            self.round -= 1
            self.fail_count += 1
            return False
        except RuntimeError as exc:
            message = str(exc)
            if "out of memory" in message.lower():
                print(f"\n🔥 显存不足: {message}")
                self._free_cache()
                self.round -= 1
                self.fail_count += 1
                return False
            print(f"\n❌ 推理失败: {type(exc).__name__}: {message}")
            self._free_cache()
            self.round -= 1
            self.fail_count += 1
            return False
        except Exception as exc:
            print(f"\n❌ 推理失败: {type(exc).__name__}: {exc}")
            self._free_cache()
            self.round -= 1
            self.fail_count += 1
            return False

        try:
            paths = save_round_images(images, cfg.output_dir, category)
        except RuntimeError as exc:
            print(str(exc))
            self.round -= 1
            self.fail_count += 1
            return False

        total = time.time() - started
        self.history.append(HistoryItem(self.round, line_no + 1, category, prompt, seed, paths, total))
        self.ok_count += 1

        print(f"💾 已保存 {len(paths)} 张:")
        for path in paths:
            print(f"   ✅ {path}")
        print(f"⏱️  采样 {meta['steps']} 步 / 总耗时 {total:.1f}s "
              f"({meta['steps'] / max(total, 1e-6):.2f} it/s) | 正向 token {meta['pos_tokens']} | "
              f"初始 sigma {meta['init_sigma']:.4f}")
        print(f"📊 {self.engine.memory_text()}")
        return True

    def run(self, lines: List[str], count: int, loop_rounds: int = 1) -> None:
        """从提示词文件的前 `count` 行（或全部）依次推理，并整体循环 `loop_rounds` 轮。"""
        if not lines:
            print("📭 提示词文件为空，无内容可推理")
            return
        total = min(count, len(lines))
        print(f"🚦 开始批处理：提示词共 {len(lines)} 行，本轮处理前 {total} 行，"
              f"整体循环 {loop_rounds} 轮")
        for epoch in range(1, max(int(loop_rounds), 1) + 1):
            print(f"\n🔁 整体循环第 {epoch}/{loop_rounds} 轮")
            for i in range(total):
                try:
                    self.run_line(lines[i], i)
                except KeyboardInterrupt:
                    print("\n⏹️  用户中断，退出批处理。")
                    return
        print(f"\n🏁 批处理结束：成功 {self.ok_count} 轮，失败 {self.fail_count} 轮")

    def finish(self) -> None:
        if self.history:
            print(f"\n📜 本批次共生成 {len(self.history)} 轮、"
                  f"{sum(len(item.paths) for item in self.history)} 张图像")
        print("🧹 正在释放显存…")
        try:
            self.engine.unload()
        except Exception as exc:
            print(f"⚠️  释放显存时出错: {exc}")
        print("👋 已退出，感谢使用！")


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
        rounds=args.rounds, loop_rounds=args.loop_rounds, steps=int(args.steps),
        guidance=float(args.guidance),
        denoise=float(args.denoise), seed=args.seed, negative_prompt=args.negative_prompt or "",
        output_dir=Path(args.output_dir).expanduser(),
        prompt_file=Path(args.prompt_file).expanduser(),
        dtype=args.dtype, vae_dtype=args.vae_dtype,
        model_dir=Path(args.model_dir), variant=args.variant,
    )
    try:
        cfg.validate()
    except ValueError as exc:
        print(str(exc))
        return 2

    engine = SDXLZeroShotEngine(
        model_dir=cfg.model_dir, device=device, dtype=cfg.dtype,
        vae_dtype=cfg.vae_dtype, variant=cfg.variant, verbose=not args.quiet,
    )

    # 加载提示词文件（在加载模型之前先确认文件可用，失败早退出）
    try:
        prompt_lines = load_prompt_lines(cfg.prompt_file)
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc))
        return 2

    non_empty = sum(1 for ln in prompt_lines if ln.strip())
    print(f"📄 已加载提示词文件: {cfg.prompt_file} | 共 {len(prompt_lines)} 行（非空 {non_empty} 行）")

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

    runner = ZeroShotRunner(engine, cfg)
    # 默认（rounds=None/0）或显式 --run-all 时处理整个提示词文件；
    # 仅当明确指定正整数 --rounds N 时才只处理前 N 行。
    count = len(prompt_lines) if (args.run_all or not cfg.rounds) else cfg.rounds
    try:
        runner.run(prompt_lines, count, cfg.loop_rounds)
    except KeyboardInterrupt:
        print("\n👋 已退出")
    finally:
        runner.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
