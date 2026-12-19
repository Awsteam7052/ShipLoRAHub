#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 Stable Diffusion XL (diffusers 格式) 推理脚本 —— v3 交互式常驻版 + LoRA 专家库
================================================================

在 v1 (v1_sdxl_euler_simple_inference.py) 基础上迭代，**完全保留**原有的
加载 / 编码 / 采样 / 解码 逻辑，仅在外层做工程化增强：

 v1 既有能力（全部保留）：
  1. 读取 diffusers 格式模型目录 model/stable-diffusion-xl-base-1.0
  2. 逐个加载部件（tokenizer / tokenizer_2 / text_encoder / text_encoder_2 /
     unet / vae / scheduler），全部送到 GPU
  3. 画布 768x1024、批大小 1，创建空 latent 交给采样器
  4. 双 CLIP 文本编码器，超长提示词按 75 token/chunk 分块编码后沿 token 维拼接，
     不做任何截断；正负向均支持长文本
  5. 引导系数 CFG = 5.5
  6. 噪波随机种：16 位随机种子（0 ~ 65535）
  7. 基本引导器：Classifier-Free Guidance（uncond + cond 双路）
  8. 采样器：Euler（EulerDiscreteScheduler）
  9. 调度器：simple（timestep_spacing="trailing"），步数 25，降噪强度 1.0
 10. VAE 解码还原图像
 11. 结果保存为 PNG，控制台只输出路径与参数摘要

 v2 新增：
  A. 模型常驻 GPU 显存：加载一次，后续多轮推理复用同一份权重（不再反复加载）
  B. 交互式多轮对话推理：REPL 循环，随时改参数 / 改提示词 / 连续出图
  C. 双进度条：模型加载进度条（按权重体积加权）+ 推理进度条
     （文本编码 → Euler 采样 → VAE 解码 三段连续推进）
  D. 健壮性：参数校验、OOM 捕获与显存回收、Ctrl+C 只中断当前轮次、
     加载失败/保存失败可恢复、退出时安全释放资源
  E. 交互性：emoji 提示、/help 命令体系、显存与历史查询

 v3 新增：启动时自动扫描 model/expert_bank_lora 下的 Kohya SDXL
 LoRA 权重，全部以 0.5 强度挂载到同一 SDXL UNet（保持 v2 的手写采样流程）。

运行示例：
    python3 inference_code/v3_sdxl_euler_simple_interactive_inference.py
    python3 inference_code/v3_sdxl_euler_simple_interactive_inference.py \
        --prompt "a cute cat" --steps 30 --width 768 --height 1024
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
# CUDA 设备可见性预配置（必须在 import torch 之前执行）—— 逻辑与 v1 完全一致
# ---------------------------------------------------------------------------
# 本机混插了 GTX 950(sm_52) 与 A10G(sm_86)。PyTorch 初始化时会枚举所有 GPU，
# 并对算力低于最低支持版本(7.5) 的旧卡发出 UserWarning：
#   "Found GPU1 NVIDIA GeForce GTX 950 which is of cuda capability 5.2..."
#   "... is not compatible with the current PyTorch installation."
# 这里在 CUDA 运行时初始化前，只把"算力达标"的 GPU 暴露给本进程，
# 让 PyTorch 根本看不到旧卡，从而从源头消除告警（而不是事后屏蔽日志）。
MIN_CUDA_CAPABILITY = (7, 5)

# 兜底：万一无法按算力筛选（如 nvidia-smi 不可用），仍屏蔽这两条特定告警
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
        # 环境变量已由外部指定，尊重之
        return _requested_gpu_index() or 0, os.environ["CUDA_VISIBLE_DEVICES"]

    requested = _requested_gpu_index()
    supported = _query_supported_gpus()

    if supported is None:
        # 无法按算力筛选：保持 CUDA 默认的"算力优先"序号，直接用请求的 GPU
        visible = [requested if requested is not None else 0]
        note = "按 CUDA 默认序号"
    else:
        # nvidia-smi 的 index 为 PCI 总线序，需让 CUDA 采用同一套序号
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        visible = [requested] if requested in supported else [supported[0]]
        note = f"按算力 >= {MIN_CUDA_CAPABILITY[0]}.{MIN_CUDA_CAPABILITY[1]} 筛选"

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in visible)
    # 只剩一张可见 GPU，进程内序号固定为 0（即任务要求的 GPU 0）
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
# 默认配置（与 v1 保持一致）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "model" / "stable-diffusion-xl-base-1.0"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_LORA_DIR = PROJECT_ROOT / "model" / "expert_bank_lora"
LORA_WEIGHT = 0.5

# 画布与批次
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_BATCH_SIZE = 1

# CLIP 文本内容（正向提示词，交互模式下可用 /prompt 直接调用）
DEFAULT_PROMPT = (
    "A photorealistic portrait of an adult East Asian woman standing on a quiet urban street in bright afternoon sunlight. "
    "She has long chestnut-brown hair styled in twin ponytails, soft bangs, delicate facial features, large expressive brown eyes, "
    "and natural makeup. She is looking directly at the camera with a slightly shy,"
    "She wears a white off-shoulder long-sleeve cropped top with loose gathered sleeves and a high-waisted white pleated skirt. "
    "One arm is raised behind her head, creating a relaxed fashion pose. Warm sunlight illuminates her face and upper body, "
    "with strong rim light and soft overexposure on the white clothing. The background is a city street with parked cars, trees, "
    "building facades, and circular bokeh highlights, heavily blurred by shallow depth of field."
    "Vertical composition, medium shot, centered subject, eye-level camera, 50mm portrait lens, f/1.8, creamy bokeh, "
    "natural skin texture, realistic hair strands, cinematic street photography, warm color grading, soft film grain, "
    "high detail, sharp focus on the eyes."
)
# 负向提示词（默认给出通用的画质/畸形类负向词）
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

# CLIP 长提示词分块参数：CLIP 位置编码只有 77 个（含 BOS/EOS），
# 超长提示词按 75 个文本 token 切成多个 chunk，每块独立编码后再沿 token 维度拼接
CLIP_MAX_LENGTH = 77
CLIP_CONTENT_LENGTH = CLIP_MAX_LENGTH - 2

# v2：参数合法区间（用于交互式输入的健壮性校验）
MIN_SIDE, MAX_SIDE = 256, 2048
MIN_STEPS, MAX_STEPS = 1, 150
MIN_GUIDANCE, MAX_GUIDANCE = 1.0, 30.0
MAX_BATCH_SIZE = 8

# v2：模型加载进度条的总粒度（按权重体积加权分配）
LOAD_PROGRESS_UNITS = 1000

WEIGHT_PREFIXES = ("diffusion_pytorch_model", "model")


# ---------------------------------------------------------------------------
# 进度条工具（加载进度 / 推理进度）
# ---------------------------------------------------------------------------
try:  # 优先使用 tqdm；缺失时回退到自带实现，保证脚本零硬依赖
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover - 环境未安装 tqdm
    _tqdm = None


class _SimpleBar:
    """纯标准库进度条：tqdm 不可用时的回退实现（接口与 tqdm 子集兼容）。"""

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
        self.total = self.encode_units + self.sample_steps + 1  # +1：VAE 解码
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
# 通用工具函数（与 v1 保持一致）
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SDXL (diffusers) Euler/simple 推理 —— v3 常驻 + LoRA 专家库 + 交互式多轮",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="diffusers 格式的 SDXL 模型目录")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--prompt", type=str, default=None,
                        help="首轮自动生成用的提示词；不给则直接进入交互")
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
                        help="交互模式下图像的保存目录")
    parser.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR,
                        help="SDXL LoRA 专家库目录（启动时列出权重并询问是否全部挂载）")
    parser.add_argument("--no-warmup", action="store_true",
                        help="跳过启动预热（预热可让首轮推理不被 cudnn 自动调优拖慢）")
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

    # 标准命名（含分片）优先，此时不需要 variant
    for prefix in WEIGHT_PREFIXES:
        for ext in (".safetensors", ".bin"):
            if (folder / f"{prefix}{ext}").exists():
                return None
            if any(folder.glob(f"{prefix}-*{ext}")):
                return None

    # 变体命名：<prefix>.<variant>.safetensors（分片时为 <prefix>.<variant>-00001-of-00002）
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
    """Euler 采样器 + simple 调度器。

    ComfyUI 的 `simple` 调度器等价于在模型自带的离散 sigma 表上等间隔取样，
    在 diffusers 中对应 EulerDiscreteScheduler 的 timestep_spacing="trailing"。
    """
    scheduler = EulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
    scheduler.config.timestep_spacing = "trailing"   # simple
    scheduler.config.use_karras_sigmas = False
    scheduler.config.steps_offset = 0
    return scheduler


# ---------------------------------------------------------------------------
# CLIP 文本编码（长提示词分块 + 双编码器 + 池化向量）—— 与 v1 完全一致
# ---------------------------------------------------------------------------
def chunk_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[list[int]]:
    """把任意长度的文本切成若干个 77 token 的 chunk。

    CLIP 的位置编码只有 77 个槽位（BOS + 75 + EOS），直接送整段长文本会被静默截断。
    这里先完整分词（truncation=False），再按 75 个文本 token 切块，每块各自补 BOS/EOS
    并 pad 到 77；全文 token 一个都不会丢。
    """
    # 不调用 tokenizer(...) 处理整段文本：Transformers 会在这里针对超过
    # model_max_length 的序列打印警告。tokenize/convert_tokens_to_ids 不触发
    # 该检查，随后由本函数按 75 个内容 token 手工分块。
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
    """只做分词、不过模型，快速估算 chunk 数（用于推理进度条的分段权重）。"""
    content_len = max(len(_content_token_ids(tokenizer, text)), 1)
    return max(1, (content_len + CLIP_CONTENT_LENGTH - 1) // CLIP_CONTENT_LENGTH)


def _content_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[int]:
    """获取不含特殊 token 的完整 token id 序列，绕过 Transformers 长度提示。"""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None:
        return list(backend.encode(text, add_special_tokens=False).ids)
    # 兼容没有 fast tokenizer backend 的旧版本；此路径只屏蔽已知的长度日志。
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
    """逐 chunk 过一个 CLIP 文本编码器，沿 token 维度拼接 hidden states。

    SDXL 取倒数第二层输出（等价于 diffusers 的 clip_skip=None → hidden_states[-2]）。
    """
    hidden_states_list: list[torch.Tensor] = []
    pooled_output: torch.Tensor | None = None
    for ids in chunk_ids:
        input_ids = torch.tensor([ids], device=device)
        output = text_encoder(input_ids, output_hidden_states=True)
        hidden_states_list.append(output.hidden_states[-2])
        # 只有第二个编码器（CLIPTextModelWithProjection）给出投影后的 2 维池化向量
        if pooled_output is None and output[0].ndim == 2:
            pooled_output = output[0]
        if on_chunk is not None:
            on_chunk()
    # 沿 token 维度（dim=1）拼接： [1, n*77, hidden_dim]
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

    # 两个 CLIP 的分词结果长度不同，统一块数后正/负向的 token 数才能对齐
    num_chunks = max(len(pos_chunks_1), len(pos_chunks_2), len(neg_chunks_1), len(neg_chunks_2))

    def pad_chunks(chunks: list[list[int]], tokenizer: CLIPTokenizer) -> list[list[int]]:
        empty_chunk = chunk_token_ids(tokenizer, "")[0]
        return chunks + [empty_chunk] * (num_chunks - len(chunks))

    # 正向：两个编码器各自逐 chunk 编码 → 通道维拼接 → token 维已是完整长度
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

    # 负向：同样支持长文本；为空时按 SDXL 约定补零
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

    # 按批次复制：正向/负向各 [B, seq, dim]
    seq_len = prompt_embeds.shape[1]
    neg_seq_len = negative_prompt_embeds.shape[1]
    prompt_embeds = prompt_embeds.repeat(1, batch_size, 1).view(batch_size, seq_len, -1)
    negative_prompt_embeds = negative_prompt_embeds.repeat(1, batch_size, 1).view(batch_size, neg_seq_len, -1)
    pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, batch_size).view(batch_size, -1)
    negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, batch_size).view(batch_size, -1)

    # 拼接为 [2B, seq, dim]：前 B 份无条件、后 B 份文本条件，供一次前向完成 CFG
    cond_hidden = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0).to(device=device, dtype=dtype)
    cond_pooled = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0).to(device=device, dtype=dtype)
    return cond_hidden, cond_pooled


# ---------------------------------------------------------------------------
# 空 latent 与初始噪波（与 v1 一致）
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
# 生成参数（交互式可调）
# ---------------------------------------------------------------------------
@dataclass
class GenConfig:
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    batch_size: int = DEFAULT_BATCH_SIZE
    steps: int = DEFAULT_STEPS
    guidance: float = DEFAULT_GUIDANCE_SCALE
    denoise: float = DEFAULT_DENOISE
    seed: Optional[int] = None            # None → 每轮随机 16 位种子
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    dtype: str = "fp16"
    vae_dtype: str = "fp32"
    model_dir: Path = DEFAULT_MODEL_DIR
    variant: Optional[str] = None

    def validate(self) -> None:
        """交互式修改参数后的统一校验，错误以通俗信息抛出。"""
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
        if self.dtype not in ("fp16", "bf16", "fp32") or self.vae_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("❌ dtype / vae_dtype 只能是 fp16 / bf16 / fp32")

    def summary(self) -> str:
        seed_text = "随机(16位)" if self.seed is None else str(self.seed)
        return (f"画布 {self.width}x{self.height} | 批次 {self.batch_size} | "
                f"步数 {self.steps} | CFG {self.guidance:g} | 降噪 {self.denoise:g} | "
                f"种子 {seed_text} | 精度 {self.dtype}/vae-{self.vae_dtype}")

    def next_seed(self) -> int:
        return make_seed(self.seed)


@dataclass
class HistoryItem:
    index: int
    prompt: str
    seed: int
    paths: List[Path] = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# 常驻显存的推理引擎
# ---------------------------------------------------------------------------
class SDXLEulerEngine:
    """模型一次性加载后常驻 GPU 显存，供多轮推理复用。"""

    def __init__(self, model_dir: Path, device: torch.device, dtype: str, vae_dtype: str,
                 variant: Optional[str] = None, lora_dir: Path = DEFAULT_LORA_DIR,
                 load_lora: bool = False, verbose: bool = True):
        self.model_dir = model_dir
        self.device = device
        self.dtype_name = dtype
        self.vae_dtype_name = vae_dtype
        self.variant = variant
        self.lora_dir = Path(lora_dir)
        self.load_lora = load_lora
        self.verbose = verbose

        self.components: Dict[str, object] = {}
        self.scheduler: Optional[EulerDiscreteScheduler] = None
        self.loaded = False
        self.load_seconds = 0.0
        self.loaded_loras: list[Path] = []
        self.lora_files: list[Path] = []

    def scan_lora_expert_bank(self) -> list[Path]:
        """列出 LoRA 专家库权重，在模型加载前供用户确认。"""
        self.lora_files = sorted(
            path for path in self.lora_dir.glob("*.safetensors")
            if path.is_file()
        ) if self.lora_dir.is_dir() else []
        print(f"📚 LoRA 专家库: {self.lora_dir}")
        if self.lora_files:
            print(f"发现 {len(self.lora_files)} 个 LoRA 权重文件:")
            for lora_file in self.lora_files:
                print(f"  - {lora_file.name}")
        else:
            print("未发现 .safetensors LoRA 权重文件")
        return self.lora_files

    def _load_lora_expert_bank(self, lora_files: Sequence[Path]) -> None:
        """把专家库中的所有 Kohya SDXL LoRA 挂载到已加载的 SDXL 组件。

        StableDiffusionXLPipeline 这里只作为 diffusers 的 LoRA 适配器入口，
        推理仍然走本文件原有的 UNet/Euler 手写循环。每个适配器均固定为 0.5。
        """
        if not lora_files:
            return

        # 复用当前已加载组件，避免再次加载底模；pipeline 不承担实际推理。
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
        # SDXL pipeline 的可选构造参数在 diffusers 版本间有变化。
        accepted = inspect.signature(StableDiffusionXLPipeline.__init__).parameters
        loader = StableDiffusionXLPipeline(
            **{key: value for key, value in pipeline_args.items() if key in accepted}
        )
        adapter_names: list[str] = []
        for index, lora_file in enumerate(lora_files):
            adapter_name = f"expert_{index:03d}_{lora_file.stem}"
            try:
                # 这些专家权重只包含 UNet LoRA。先转换 state dict，再只注入
                # UNet，避免通用 load_lora_weights 对两个 CLIP 产生误导性提示。
                # 不调用 pipeline.lora_state_dict：部分 diffusers 版本会把
                # Kohya SDXL 错误识别为 Flux，导致 `7.1.transformer_blocks...`
                # 目标名。这里显式使用 SDXL 的通用 Kohya 转换器。
                raw_state_dict = load_safetensors(str(lora_file), device="cpu")
                # Kohya SDXL 使用 SGM/LDM 的 input/middle/output_blocks 编号，
                # 先按底模 UNet 配置映射到 diffusers 的 down/mid/up_blocks。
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
            except (TypeError, AttributeError, ValueError, KeyError) as exc:
                raise RuntimeError(
                    f"LoRA {lora_file.name} 的 Kohya SDXL 权重无法映射到当前 UNet: {exc}"
                ) from exc
            adapter_names.append(adapter_name)

        adapter_target = self.components["unet"]
        if not hasattr(adapter_target, "set_adapters") and hasattr(loader, "set_adapters"):
            adapter_target = loader
        if not hasattr(adapter_target, "set_adapters"):
            raise RuntimeError("当前 diffusers 版本不支持多 LoRA 适配器激活，请升级 diffusers")
        adapter_target.set_adapters(
            adapter_names, weights=[LORA_WEIGHT] * len(adapter_names)
        )
        self.loaded_loras = lora_files
        if self.verbose:
            print(f"🧩 已挂载 LoRA 专家库: {len(lora_files)} 个 | 每个权重 {LORA_WEIGHT:g}")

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

        # variant=None 表示按权重文件名自动探测；"none" 表示强制使用标准命名
        if self.variant is None:
            v_te = detect_weight_variant(self.model_dir, "text_encoder")
            v_te2 = detect_weight_variant(self.model_dir, "text_encoder_2")
            v_unet = detect_weight_variant(self.model_dir, "unet")
            v_vae = detect_weight_variant(self.model_dir, "vae")
        else:
            v_te = v_te2 = v_unet = v_vae = None if self.variant.lower() == "none" else self.variant
        if self.verbose:
            print(f"🔎 权重变体: te={v_te}, te2={v_te2}, unet={v_unet}, vae={v_vae}")

        # 按权重体积给各加载阶段分配进度权重，使进度条贴近真实耗时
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

            if self.load_lora and self.lora_files:
                bar.set_description("🧩 挂载 LoRA 专家库")
                self._load_lora_expert_bank(self.lora_files)
            elif self.verbose:
                bar.set_description("🧩 LoRA 已关闭")
                print("🧩 本次不挂载 LoRA，仅使用 SDXL 底模")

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
        """释放模型与显存（切换模型 / 精度 / 退出时使用）。"""
        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            module = self.components.pop(key, None)
            try:
                del module
            except Exception:
                pass
        self.components.clear()
        self.scheduler = None
        self.loaded_loras.clear()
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
        """Euler + simple 采样（基础 CFG 引导），逻辑与 v1 一致，仅加上进度推进。"""
        unet = self.components["unet"]
        scheduler = self.scheduler

        # SDXL 附加条件：text_embeds（池化向量）+ time_ids（原始尺寸/裁剪/目标尺寸）
        batch_size = latents.shape[0]
        add_time_ids = torch.tensor(
            [[width, height, 0, 0, width, height]], device=self.device, dtype=cond_pooled.dtype
        ).repeat(batch_size * 2, 1)
        added_cond_kwargs = {"text_embeds": cond_pooled, "time_ids": add_time_ids}

        do_cfg = guidance_scale > 1.0
        total = len(timesteps)
        for i, t in enumerate(timesteps):
            # 基本引导器：无条件 + 文本条件 双路拼接一次前向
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

        # 步数安排：降噪 1.0 -> 走满 steps 步；<1 -> 取更长调度表末尾的 steps 步
        total_steps = (cfg.steps if cfg.denoise >= 1.0
                       else max(cfg.steps + 1, int(round(cfg.steps / max(cfg.denoise, 1e-6)))))
        scheduler = self.scheduler
        scheduler.set_timesteps(total_steps, device=self.device)
        timesteps = scheduler.timesteps if cfg.denoise >= 1.0 else scheduler.timesteps[-cfg.steps:]

        # 起始 timestep 对应的 sigma，作为初始噪波的缩放系数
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
        """用极小代价走一遍完整链路，触发 cuDNN 自动调优，避免首轮偏慢。"""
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
        except Exception as exc:  # 预热失败不影响主流程
            print(f"⚠️  预热跳过（{type(exc).__name__}: {exc}）")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 交互式会话
# ---------------------------------------------------------------------------
HELP_TEXT = """
🖼️  SDXL 交互式推理 —— 命令一览
┌────────────────────────────────────────────────────────────────────┐
│ 直接输入提示词                     立即生成一张图（支持超长提示词） │
│ 行尾加 \\                           续行输入多行提示词               │
│ /prompt                            用内置默认提示词生成             │
│ /show                              显示当前生成参数                 │
│ /set <键> <值>                     修改参数（见下方键名）           │
│ /size 768x1024                     快速设置画布                     │
│ /steps 30                          快速设置步数                     │
│ /cfg 6.5                           快速设置引导系数                 │
│ /seed 1234 | random                固定种子 / 每轮随机 16 位种子     │
│ /neg <文本>                        设置负向提示词（留空则清空）      │
│ /negreset                          恢复默认负向提示词               │
│ /out <目录>                        设置图像保存目录                 │
│ /dtype fp16|bf16|fp32              切换精度并自动重载模型           │
│ /save <路径>                       把最近一张图另存为               │
│ /mem                               查看显存占用                     │
│ /history                           查看本会话生成记录               │
│ /reload                            重新加载模型                     │
│ /clear                             清屏                             │
│ /help                              显示本帮助                       │
│ /quit | /exit | /q                 退出程序                         │
└────────────────────────────────────────────────────────────────────┘
/set 可用键: width height batch steps cfg denoise seed neg out model dtype vae_dtype
"""

SET_KEYS = {
    "width": "width", "w": "width",
    "height": "height", "h": "height",
    "batch": "batch_size", "batch_size": "batch_size", "bs": "batch_size",
    "steps": "steps", "step": "steps",
    "cfg": "guidance", "guidance": "guidance", "scale": "guidance",
    "denoise": "denoise",
    "seed": "seed",
    "neg": "negative_prompt", "negative": "negative_prompt", "negative_prompt": "negative_prompt",
    "out": "output_dir", "output": "output_dir", "output_dir": "output_dir",
    "model": "model_dir", "model_dir": "model_dir",
    "dtype": "dtype", "vae_dtype": "vae_dtype", "vaedtype": "vae_dtype",
}
INT_KEYS = {"width", "height", "batch_size", "steps"}
FLOAT_KEYS = {"guidance", "denoise"}


class InteractiveSession:
    """交互式多轮推理会话：模型常驻显存，逐轮出图。"""

    def __init__(self, engine: SDXLEulerEngine, cfg: GenConfig):
        self.engine = engine
        self.cfg = cfg
        self.history: List[HistoryItem] = []
        self.last_images: List[Image.Image] = []
        self.round = 0

    # ---------------- 保存 ----------------
    def _ensure_output_dir(self) -> Path:
        out = Path(self.cfg.output_dir).expanduser()
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"❌ 无法创建输出目录 {out}: {exc}") from exc
        if not os.access(out, os.W_OK):
            raise RuntimeError(f"❌ 输出目录不可写: {out}")
        return out

    def _save_images(self, images: Sequence[Image.Image], seed: int) -> List[Path]:
        out = self._ensure_output_dir()
        paths: List[Path] = []
        try:
            for offset, image in enumerate(images):
                if len(images) == 1:
                    name = f"sdxl_{self.round:03d}_{image.width}x{image.height}_seed{seed}.png"
                else:
                    name = f"sdxl_{self.round:03d}_{image.width}x{image.height}_seed{seed}_{offset:02d}.png"
                path = out / name
                image.save(path)
                paths.append(path)
        except OSError as exc:
            raise RuntimeError(f"❌ 图像保存失败: {exc}") from exc
        return paths

    # ---------------- 单轮生成 ----------------
    def run_generation(self, prompt: str) -> bool:
        cfg = self.cfg
        try:
            cfg.validate()
        except ValueError as exc:
            print(f"{exc}（可用 /set 修改）")
            return False

        seed = cfg.next_seed()
        self.round += 1
        print(f"\n🟢 第 {self.round} 轮 | 种子 {seed} ({SEED_BITS}位) | {cfg.summary()}")
        print(f"📝 提示词: {self._shorten(prompt, 90)}")

        started = time.time()
        try:
            images, meta = self.engine.generate(prompt, cfg, seed)
        except KeyboardInterrupt:
            print("\n⏹️  已中断本轮生成，模型仍在显存中，可继续输入。")
            self._free_cache()
            self.round -= 1
            return False
        except torch.cuda.OutOfMemoryError as exc:
            print(f"\n🔥 显存不足: {exc}")
            print("💡 建议：调小 /size、把 /set batch 1、或 /dtype fp16 后重试")
            self._free_cache()
            self.round -= 1
            return False
        except RuntimeError as exc:
            message = str(exc)
            if "out of memory" in message.lower():
                print(f"\n🔥 显存不足: {message}")
                print("💡 建议：调小 /size、把 /set batch 1、或 /dtype fp16 后重试")
                self._free_cache()
                self.round -= 1
                return False
            print(f"\n❌ 推理失败: {type(exc).__name__}: {message}")
            self._free_cache()
            self.round -= 1
            return False
        except Exception as exc:  # 兜底：任何异常都不允许打断会话
            print(f"\n❌ 推理失败: {type(exc).__name__}: {exc}")
            self._free_cache()
            self.round -= 1
            return False

        try:
            paths = self._save_images(images, seed)
        except RuntimeError as exc:
            print(str(exc))
            self.round -= 1
            return False

        self.last_images = list(images)
        total = time.time() - started
        self.history.append(HistoryItem(self.round, prompt, seed, paths, total))

        print(f"💾 已保存 {len(paths)} 张:")
        for path in paths:
            print(f"   ✅ {path}")
        print(f"⏱️  采样 {meta['steps']} 步 / 总耗时 {total:.1f}s "
              f"({meta['steps'] / max(total, 1e-6):.2f} it/s) | 正向 token {meta['pos_tokens']} | "
              f"初始 sigma {meta['init_sigma']:.4f}")
        print(f"📊 {self.engine.memory_text()}")
        return True

    def _free_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _shorten(text: str, limit: int) -> str:
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit] + " …"

    # ---------------- 命令处理 ----------------
    def handle_command(self, raw: str) -> Tuple[bool, str | None]:
        """返回 (是否继续会话, 待生成的提示词或 None)。"""
        parts = raw[1:].strip().split(maxsplit=1)
        name = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if name in ("quit", "exit", "q"):
            return False, None
        if name in ("help", "h", "?"):
            print(HELP_TEXT)
            return True, None
        if name == "show":
            self.show_config()
            return True, None
        if name == "prompt":
            return True, DEFAULT_PROMPT
        if name == "clear":
            os.system("cls" if os.name == "nt" else "clear")
            return True, None
        if name == "mem":
            self.engine.print_memory()
            return True, None
        if name == "history":
            self.show_history()
            return True, None
        if name == "reload":
            self.do_reload()
            return True, None
        if name == "save":
            self.do_save(arg)
            return True, None
        if name == "set":
            self.do_set(arg)
            return True, None
        if name == "size":
            self.do_size(arg)
            return True, None
        if name == "steps":
            self.do_assign("steps", arg, int)
            return True, None
        if name == "cfg":
            self.do_assign("guidance", arg, float)
            return True, None
        if name in ("seed",):
            self.do_seed(arg)
            return True, None
        if name == "neg":
            self.cfg.negative_prompt = arg
            print(f"🙅 负向提示词已更新（{len(arg)} 字符）" if arg else "🙅 负向提示词已清空")
            return True, None
        if name == "negreset":
            self.cfg.negative_prompt = DEFAULT_NEGATIVE_PROMPT
            print("🙅 已恢复默认负向提示词")
            return True, None
        if name == "out":
            self.do_set(f"out {arg}")
            return True, None
        if name == "dtype":
            self.do_dtype(arg, "dtype")
            return True, None
        if name == "vaedtype":
            self.do_dtype(arg, "vae_dtype")
            return True, None

        print(f"⚠️  未知命令: {raw}（输入 /help 查看可用命令）")
        return True, None

    def show_config(self) -> None:
        cfg = self.cfg
        print("\n⚙️  当前参数")
        print(f"   画布        : {cfg.width} x {cfg.height}")
        print(f"   批次        : {cfg.batch_size}")
        print(f"   步数        : {cfg.steps}")
        print(f"   引导系数 CFG: {cfg.guidance:g}")
        print(f"   降噪强度    : {cfg.denoise:g}")
        print(f"   随机种子    : {'每轮随机 16 位' if cfg.seed is None else cfg.seed}")
        print(f"   负向提示词  : {self._shorten(cfg.negative_prompt, 60) or '(空)'}")
        print(f"   输出目录    : {cfg.output_dir}")
        print(f"   精度        : {cfg.dtype} / vae-{cfg.vae_dtype}")
        print(f"   模型目录    : {cfg.model_dir}")

    def show_history(self) -> None:
        if not self.history:
            print("📭 本会话还没有生成记录")
            return
        print(f"\n📜 生成记录（共 {len(self.history)} 条）")
        for item in self.history:
            print(f"   #{item.index:03d} seed={item.seed:<6} {item.seconds:5.1f}s  "
                  f"{self._shorten(item.prompt, 48)}")
            for path in item.paths:
                print(f"        -> {path}")

    def do_save(self, arg: str) -> None:
        if not arg:
            print("⚠️  用法: /save <路径.png>")
            return
        if not self.last_images:
            print("⚠️  还没有可保存的图像，请先生成")
            return
        try:
            target = Path(arg).expanduser()
            if target.is_dir():
                target = target / f"sdxl_{datetime.now().strftime('%Y%m%d-%H%M%S')}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            self.last_images[0].save(target)
            print(f"💾 已另存为: {target}")
        except (OSError, ValueError) as exc:
            print(f"❌ 另存失败: {exc}")

    def do_set(self, arg: str) -> None:
        if not arg:
            print("⚠️  用法: /set <键> <值>；可用键: " + " ".join(sorted(set(SET_KEYS.values()))))
            return
        key_raw, _, value = arg.partition(" ")
        key = SET_KEYS.get(key_raw.lower())
        if key is None:
            print(f"⚠️  未知参数键: {key_raw}（可用: " + " ".join(sorted(set(SET_KEYS.values()))) + "）")
            return
        if key in INT_KEYS:
            self.do_assign(key, value.strip(), int)
        elif key in FLOAT_KEYS:
            self.do_assign(key, value.strip(), float)
        elif key == "seed":
            self.do_seed(value.strip())
        elif key == "output_dir":
            self.do_output_dir(value.strip())
        elif key == "model_dir":
            self.do_model_dir(value.strip())
        elif key in ("dtype", "vae_dtype"):
            self.do_dtype(value.strip(), key)
        else:
            self.cfg.negative_prompt = value.strip()
            print(f"🙅 负向提示词已更新（{len(value.strip())} 字符）")

    def do_assign(self, key: str, value: str, caster) -> None:
        try:
            parsed = caster(value)
        except (TypeError, ValueError):
            print(f"⚠️  {key} 需要数值，收到: {value!r}")
            return
        old = getattr(self.cfg, key)
        setattr(self.cfg, key, parsed)
        try:
            self.cfg.validate()
        except ValueError as exc:
            setattr(self.cfg, key, old)
            print(f"{exc}（已回滚）")
            return
        print(f"✅ {key}: {old} -> {parsed}")

    def do_size(self, arg: str) -> None:
        text = arg.lower().replace("*", "x").replace(",", "x")
        for sep in ("x", " ", "×"):
            if sep in text:
                left, _, right = text.partition(sep)
                try:
                    width, height = int(left.strip()), int(right.strip())
                except ValueError:
                    print("⚠️  用法: /size 768x1024")
                    return
                self.do_assign("width", str(width), int)
                self.do_assign("height", str(height), int)
                return
        print("⚠️  用法: /size 768x1024")

    def do_seed(self, arg: str) -> None:
        text = (arg or "").strip().lower()
        if text in ("", "random", "rand", "none", "-1"):
            self.cfg.seed = None
            print("🎲 种子模式: 每轮随机 16 位")
            return
        try:
            value = int(text)
        except ValueError:
            print(f"⚠️  种子需为整数或 random，收到: {arg!r}")
            return
        if not (0 <= value < 2 ** 32):
            print("⚠️  种子需在 [0, 2^32) 范围内（推荐 16 位 0~65535）")
            return
        self.cfg.seed = value
        print(f"🎯 种子固定为: {value}")

    def do_output_dir(self, value: str) -> None:
        if not value:
            print("⚠️  用法: /set out <目录>")
            return
        try:
            old = self.cfg.output_dir
            self.cfg.output_dir = Path(value).expanduser()
            self._ensure_output_dir()
            print(f"📁 输出目录: {old} -> {self.cfg.output_dir}")
        except RuntimeError as exc:
            self.cfg.output_dir = old
            print(str(exc))

    def do_model_dir(self, value: str) -> None:
        if not value:
            print("⚠️  用法: /set model <目录>")
            return
        target = Path(value).expanduser()
        if not target.exists():
            print(f"❌ 模型目录不存在: {target}")
            return
        self.cfg.model_dir = target
        self.engine.model_dir = target
        self.do_reload()

    def do_dtype(self, value: str, key: str) -> None:
        text = (value or "").strip().lower()
        if text not in ("fp16", "bf16", "fp32"):
            print("⚠️  精度只能是 fp16 / bf16 / fp32")
            return
        setattr(self.cfg, key, text)
        setattr(self.engine, "dtype_name" if key == "dtype" else "vae_dtype_name", text)
        print(f"🔧 {key} -> {text}，正在重载模型…")
        self.do_reload()

    def do_reload(self) -> None:
        try:
            self.engine.reload()
            print("♻️  模型已重新加载并常驻显存")
            self.engine.print_memory()
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            print(f"❌ 重载失败: {exc}（模型当前不可用，请 /set model <正确目录> 后重试）")

    # ---------------- 主循环 ----------------
    def run(self, first_prompt: str | None = None) -> None:
        self.print_banner()
        if first_prompt:
            self.run_generation(first_prompt)

        while True:
            try:
                line = input("\n🎨 提示词 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 收到退出信号，正在收尾…")
                break

            if not line:
                continue

            if line.startswith("/"):
                try:
                    keep_going, prompt = self.handle_command(line)
                except Exception as exc:  # 命令处理出错也绝不退出会话
                    print(f"❌ 命令执行出错: {type(exc).__name__}: {exc}")
                    continue
                if not keep_going:
                    break
                if prompt:
                    self.run_generation(prompt)
                continue

            # 多行提示词：行尾以 \ 结束则继续读取
            prompt = line
            while prompt.endswith("\\"):
                try:
                    more = input("   … > ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n👋 已取消本轮输入")
                    prompt = ""
                    break
                prompt = prompt[:-1].rstrip() + "\n" + more
            if not prompt.strip():
                continue

            self.run_generation(prompt)

        self.finish()

    def print_banner(self) -> None:
        print("=" * 78)
        print("🚀 SDXL 交互式推理 (Euler + simple) —— 模型常驻显存 · 多轮连续出图")
        print(f"🖥️  {torch.cuda.get_device_name(self.engine.device)} | {CUDA_VISIBLE_NOTE}")
        print(f"⚙️  {self.cfg.summary()}")
        print(f"📁 输出目录: {self.cfg.output_dir}")
        lora_status = "开启" if self.engine.load_lora and self.engine.loaded_loras else "关闭"
        print(f"🧩 LoRA: {lora_status} | 专家库 {self.engine.lora_dir} | "
              f"已挂载 {len(self.engine.loaded_loras)} 个 | 权重 {LORA_WEIGHT:g}")
        print("💡 直接输入提示词即可出图；输入 /help 查看命令，/quit 退出")
        print("=" * 78)

    def finish(self) -> None:
        if self.history:
            print(f"\n📜 本会话共生成 {len(self.history)} 轮、"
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
    # 启动前已用 CUDA_VISIBLE_DEVICES 屏蔽掉不支持的旧卡，进程内 GPU 0 即目标卡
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
    )
    try:
        cfg.validate()
    except ValueError as exc:
        print(str(exc))
        return 2

    engine = SDXLEulerEngine(
        model_dir=cfg.model_dir, device=device, dtype=cfg.dtype,
        vae_dtype=cfg.vae_dtype, variant=cfg.variant, lora_dir=Path(args.lora_dir).expanduser(),
        load_lora=False, verbose=not args.quiet,
    )
    engine.scan_lora_expert_bank()

    try:
        answer = input("是否全部加载以上 LoRA 权重？[y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""
        print("\n未收到确认，按默认选择：不加载 LoRA")
    engine.load_lora = answer in {"y", "yes"}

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

    session = InteractiveSession(engine, cfg)
    try:
        session.run(first_prompt=args.prompt)
    except KeyboardInterrupt:
        print("\n👋 已退出")
        session.finish()
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
