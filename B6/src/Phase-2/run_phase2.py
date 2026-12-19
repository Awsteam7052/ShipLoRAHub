#!/root/miniconda3/envs/flux-moe/bin/python
# -*- coding: utf-8 -*-
"""
B6 阶段二：SDXL Euler/simple 推理 —— 按 weights.json 挂载 LoRA 出图

基于 tools/v3_sdxl_euler_simple_interactive_inference.py：
  保留双 CLIP 长文本、Euler + simple、VAE FP32、CFG、16 位种子。
  底模常驻显存；每条提示词只读取 weights.json 的 selected_files / best_seen_w 挂载 LoRA，
  忽略 status=fallback_b4 与 fallback 字段。推理时预读下一行列别词：
  同类则保持挂载，换类才卸载并按新 JSON 挂载。

解释器:
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-2/run_phase2.py --dry-run
    /root/miniconda3/envs/flux-moe/bin/python src/Phase-2/run_phase2.py --yes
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# CUDA 设备可见性预配置（必须在 import torch 之前）—— 逻辑与 v3 完全一致
# ---------------------------------------------------------------------------
MIN_CUDA_CAPABILITY = (7, 5)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"(?s).*(which is of cuda capability|is not compatible with the current PyTorch installation).*",
)


def _parse_gpu_index(value: str) -> int | None:
    value = (value or "").strip()
    if value.lower().startswith("cuda:"):
        value = value.split(":", 1)[1]
    return int(value) if value.isdigit() else None


def _requested_gpu_index() -> int | None:
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--device" and i + 1 < len(argv):
            return _parse_gpu_index(argv[i + 1])
        if arg.startswith("--device="):
            return _parse_gpu_index(arg.split("=", 1)[1])
    return None


def _query_supported_gpus() -> list[int] | None:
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

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from diffusers import (  # noqa: E402
    AutoencoderKL,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.loaders.lora_conversion_utils import (  # noqa: E402
    _convert_non_diffusers_lora_to_diffusers,
    _maybe_map_sgm_blocks_to_diffusers,
)
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402
from safetensors.torch import load_file as load_safetensors  # noqa: E402
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# 默认路径与 v3 推理配置
# ---------------------------------------------------------------------------
PHASE2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE2_DIR.parent.parent
DEFAULT_CONFIG_PATH = PHASE2_DIR / "config.yaml"

DEFAULT_MODEL_DIR = Path("/mnt/LData/SDXL_Model/model/stable-diffusion-xl-base-1.0")
DEFAULT_LORA_DIR = Path("/mnt/LData/SDXL_Model/model/expert_bank_lora")
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "output" / "weight"
DEFAULT_PROMPT_FILE = Path("/mnt/LData/ShipLoraHub/Data_Prompt/VesselsExperience_prompt_1000.txt")
DEFAULT_OUTPUT_DIR = Path("/mnt/WDData/ShipLoraHub/B6/output")

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_BATCH_SIZE = 1
DEFAULT_LOOPS = 1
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
LOAD_PROGRESS_UNITS = 1000
WEIGHT_PREFIXES = ("diffusion_pytorch_model", "model")
DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, missing fingers, extra fingers, extra digits, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, "
    "username, blurry, deformed, disfigured, mutated, ugly, duplicate, morbid, mutilated, "
    "poorly drawn face, gross proportions, out of frame, text, error, bad composition, "
    "cloned face, cartoon, 3d render, painting, drawing, sketch, unnatural skin, plastic skin"
)


# ---------------------------------------------------------------------------
# 进度条
# ---------------------------------------------------------------------------
try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None


class _SimpleBar:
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
# v3 通用工具
# ---------------------------------------------------------------------------
def to_torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def make_seed(seed: int | None) -> int:
    if seed is not None:
        return int(seed)
    return random.getrandbits(SEED_BITS)


def detect_weight_variant(model_dir: Path, subfolder: str) -> str | None:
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
    scheduler = EulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
    scheduler.config.timestep_spacing = "trailing"
    scheduler.config.use_karras_sigmas = False
    scheduler.config.steps_offset = 0
    return scheduler


def say(message: str) -> None:
    print(message, flush=True)


def shorten(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " …"


def trigger_word_from_name(name: str) -> str:
    """LoRA / weights 文件名第一个词为类别词，也是 LoRA 触发词。"""
    stem = Path(str(name)).name
    if stem.lower().endswith(".safetensors"):
        stem = stem[: -len(".safetensors")]
    elif stem.lower().endswith(".json"):
        stem = stem[: -len(".json")]
    return stem.split("-", 1)[0].strip()


# ---------------------------------------------------------------------------
# CLIP 长文本编码（与 v3 完全一致）
# ---------------------------------------------------------------------------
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


def unload_all_adapters(unet: UNet2DConditionModel) -> None:
    """卸载当前 UNet 上全部 LoRA 适配器。"""
    peft_config = getattr(unet, "peft_config", None)
    names = list(peft_config.keys()) if isinstance(peft_config, dict) else []
    if not names:
        if hasattr(unet, "disable_lora"):
            try:
                unet.disable_lora()
            except Exception:
                pass
        return
    if hasattr(unet, "disable_lora"):
        try:
            unet.disable_lora()
        except Exception:
            pass
    for setter_name in ("set_adapter", "set_adapters"):
        setter = getattr(unet, setter_name, None)
        if setter is None:
            continue
        try:
            setter([])
        except Exception:
            continue
        break
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message=r"Adapter .* was active which is now deleted.*",
        )
        if hasattr(unet, "delete_adapters"):
            try:
                unet.delete_adapters(names)
            except TypeError:
                for name in names:
                    try:
                        unet.delete_adapters(name)
                    except Exception:
                        pass
            return
        if hasattr(unet, "delete_adapter"):
            for name in names:
                try:
                    unet.delete_adapter(name)
                except Exception:
                    pass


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
    extra_global_scale: float = 1.0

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
        if self.dtype not in ("fp16", "bf16", "fp32") or self.vae_dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("❌ dtype / vae_dtype 只能是 fp16 / bf16 / fp32")
        if not (0.0 < float(self.extra_global_scale) <= 8.0):
            raise ValueError("❌ extra_global_scale 必须在 (0, 8] 之间")

    def summary(self) -> str:
        seed_text = "随机(16位)" if self.seed is None else str(self.seed)
        return (
            f"画布 {self.width}x{self.height} | 批次 {self.batch_size} | "
            f"步数 {self.steps} | CFG {self.guidance:g} | 降噪 {self.denoise:g} | "
            f"种子 {seed_text} | 精度 {self.dtype}/vae-{self.vae_dtype}"
        )

    def next_seed(self) -> int:
        return make_seed(self.seed)


# ---------------------------------------------------------------------------
# 常驻显存的推理引擎（v3 加载/采样 + 按需挂载 LoRA）
# ---------------------------------------------------------------------------
class SDXLEulerEngine:
    def __init__(self, model_dir: Path, device: torch.device, dtype: str, vae_dtype: str,
                 variant: Optional[str] = None, lora_dir: Path = DEFAULT_LORA_DIR,
                 verbose: bool = True):
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype_name = dtype
        self.vae_dtype_name = vae_dtype
        self.variant = variant
        self.lora_dir = Path(lora_dir)
        self.verbose = verbose
        self.components: Dict[str, object] = {}
        self.scheduler: Optional[EulerDiscreteScheduler] = None
        self.loaded = False
        self.load_seconds = 0.0
        self.active_loras: list[Path] = []
        self.active_adapter_names: list[str] = []
        self.active_weights: list[float] = []
        self.lora_files: list[Path] = []
        self.lora_triggers: Dict[str, str] = {}

    def scan_lora_expert_bank(self) -> list[Path]:
        self.lora_files = []
        self.lora_triggers = {}
        if not self.lora_dir.is_dir():
            say(f"❌ LoRA 专家库不存在: {self.lora_dir}")
            return []
        files = sorted(path for path in self.lora_dir.glob("*.safetensors") if path.is_file())
        self.lora_files = files
        say(f"📚 LoRA 专家库: {self.lora_dir}")
        if not files:
            say("⚠️  未发现 .safetensors LoRA 权重文件")
            return files
        say(f"🧩 发现 {len(files)} 个 LoRA 专家（类别词 = 触发词，短横线 - 分隔）:")
        for lora_file in files:
            trigger = trigger_word_from_name(lora_file.name)
            self.lora_triggers[trigger] = lora_file.name
            say(f"   • {trigger:<24}  触发词={trigger}  文件={lora_file.name}")
        return files

    def load(self) -> None:
        if self.loaded:
            return
        if not self.model_dir.exists():
            raise FileNotFoundError(f"❌ 模型目录不存在: {self.model_dir}")

        started = time.time()
        dtype = to_torch_dtype(self.dtype_name)
        vae_dtype = to_torch_dtype(self.vae_dtype_name)
        if self.verbose:
            say(f"📂 模型目录: {self.model_dir}")
            say(f"🎯 目标设备: {self.device} (unet/clip={self.dtype_name}, vae={self.vae_dtype_name})")

        if self.variant is None:
            v_te = detect_weight_variant(self.model_dir, "text_encoder")
            v_te2 = detect_weight_variant(self.model_dir, "text_encoder_2")
            v_unet = detect_weight_variant(self.model_dir, "unet")
            v_vae = detect_weight_variant(self.model_dir, "vae")
        else:
            v_te = v_te2 = v_unet = v_vae = None if self.variant.lower() == "none" else self.variant
        if self.verbose:
            say(f"🔎 权重变体: te={v_te}, te2={v_te2}, unet={v_unet}, vae={v_vae}")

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
            for module in (
                self.components["text_encoder"],
                self.components["text_encoder_2"],
                self.components["unet"],
                self.components["vae"],
            ):
                module.eval()
                module.requires_grad_(False)
        finally:
            bar.close()

        self.loaded = True
        self.load_seconds = time.time() - started
        if self.verbose:
            say(f"✅ SDXL 底模已常驻显存 ⏱️  {self.load_seconds:.1f}s | {self.memory_text()}")

    def unload(self) -> None:
        try:
            self.unmount_selected_loras()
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
        self.loaded = False
        self._free_cache()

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

    def _free_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def resolve_lora_file(self, filename: str) -> Path:
        name = Path(str(filename)).name
        direct = self.lora_dir / name
        if direct.is_file():
            return direct
        trigger = trigger_word_from_name(name)
        candidates = sorted(self.lora_dir.glob(f"{trigger}-*.safetensors"))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise FileNotFoundError(
                f"LoRA {name} 未精确命中，触发词 {trigger} 对应多个文件: "
                + ", ".join(p.name for p in candidates)
            )
        raise FileNotFoundError(f"LoRA 专家库中找不到: {name} （目录 {self.lora_dir}）")

    def mount_selected_loras(self, lora_files: Sequence[Path], weights: Sequence[float],
                             extra_global_scale: float = 1.0) -> list[str]:
        """按顺序把所选 Kohya SDXL LoRA 挂到 UNet，并设定混合阈值。"""
        self._ensure_loaded()
        if self.active_adapter_names:
            self.unmount_selected_loras()
        files = [Path(p) for p in lora_files]
        scales = [float(w) * float(extra_global_scale) for w in weights]
        if len(files) != len(scales):
            raise ValueError(
                f"selected_files({len(files)}) 与 best_seen_w({len(scales)}) 数量不一致"
            )
        if not files:
            raise ValueError("没有可挂载的 LoRA")
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f"❌ LoRA 文件不存在: {path}")

        unet = self.components["unet"]
        adapter_names: list[str] = []
        used_names: set[str] = set()
        for index, lora_file in enumerate(files):
            trigger = trigger_word_from_name(lora_file.name)
            adapter_name = f"expert_{index:03d}_{trigger}"
            suffix = 1
            while adapter_name in used_names:
                suffix += 1
                adapter_name = f"expert_{index:03d}_{trigger}_{suffix}"
            used_names.add(adapter_name)
            try:
                raw_state_dict = load_safetensors(str(lora_file), device="cpu")
                raw_state_dict = _maybe_map_sgm_blocks_to_diffusers(
                    raw_state_dict,
                    unet.config,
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
                        unet=unet,
                        adapter_name=adapter_name,
                    )
            except (TypeError, AttributeError, ValueError, KeyError, OSError, RuntimeError) as exc:
                self.unmount_selected_loras()
                raise RuntimeError(
                    f"LoRA {lora_file.name} 的 Kohya SDXL 权重无法映射到当前 UNet: {exc}"
                ) from exc
            adapter_names.append(adapter_name)

        if not hasattr(unet, "set_adapters"):
            pipeline_args = {
                "vae": self.components["vae"],
                "text_encoder": self.components["text_encoder"],
                "text_encoder_2": self.components["text_encoder_2"],
                "tokenizer": self.components["tokenizer"],
                "tokenizer_2": self.components["tokenizer_2"],
                "unet": unet,
                "scheduler": self.scheduler,
                "feature_extractor": None,
                "image_encoder": None,
            }
            accepted = inspect.signature(StableDiffusionXLPipeline.__init__).parameters
            loader = StableDiffusionXLPipeline(
                **{key: value for key, value in pipeline_args.items() if key in accepted}
            )
            if not hasattr(loader, "set_adapters"):
                raise RuntimeError("当前 diffusers 版本不支持多 LoRA 适配器激活，请升级 diffusers")
            adapter_target = loader
        else:
            adapter_target = unet
        if hasattr(adapter_target, "enable_lora"):
            try:
                adapter_target.enable_lora()
            except Exception:
                pass
        adapter_target.set_adapters(adapter_names, weights=scales)
        self.active_loras = files
        self.active_adapter_names = adapter_names
        self.active_weights = scales
        if self.verbose:
            pairs = ", ".join(
                f"{path.name}×{scale:.4f}" for path, scale in zip(files, scales)
            )
            say(f"🧩 已挂载 {len(files)} 个 LoRA | {pairs}")
        return adapter_names

    def unmount_selected_loras(self) -> None:
        unet = self.components.get("unet")
        if unet is not None:
            unload_all_adapters(unet)
        n = len(self.active_adapter_names)
        self.active_loras = []
        self.active_adapter_names = []
        self.active_weights = []
        self._free_cache()
        if self.verbose and n:
            say(f"🧹 已卸载 {n} 个所选 LoRA，UNet 回到底模")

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
        total_steps = (
            cfg.steps if cfg.denoise >= 1.0
            else max(cfg.steps + 1, int(round(cfg.steps / max(cfg.denoise, 1e-6))))
        )
        scheduler = self.scheduler
        scheduler.set_timesteps(total_steps, device=self.device)
        timesteps = scheduler.timesteps if cfg.denoise >= 1.0 else scheduler.timesteps[-cfg.steps:]
        first_index = len(scheduler.timesteps) - len(timesteps)
        init_sigma = float(scheduler.sigmas[first_index])

        encode_units = 2 * (
            count_chunks(self.components["tokenizer"], prompt)
            + count_chunks(self.components["tokenizer_2"], prompt)
        )
        if negative_prompt.strip():
            encode_units += 2 * (
                count_chunks(self.components["tokenizer"], negative_prompt)
                + count_chunks(self.components["tokenizer_2"], negative_prompt)
            )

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
            say(f"⚠️  预热跳过（{type(exc).__name__}: {exc}）")
        finally:
            self._free_cache()


# ---------------------------------------------------------------------------
# 阶段二数据：提示词 / weights.json / LoRA
# ---------------------------------------------------------------------------
@dataclass
class PromptJob:
    line_no: int
    category: str
    prompt: str


@dataclass
class WeightPlan:
    category: str
    json_path: Path
    selected_files: list[str]
    best_seen_w: list[float]
    status: str = ""
    extra_global_scale: float = 1.0
    payload: dict = field(default_factory=dict)


def load_yaml_config(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore
    except Exception:
        say(f"⚠️  未安装 PyYAML，跳过配置文件 {path}")
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        say(f"⚠️  读取配置失败 {path}: {exc}，改用内置默认值")
        return {}
    return data if isinstance(data, dict) else {}


def index_weight_jsons(weight_dir: Path) -> Dict[str, Path]:
    if not weight_dir.is_dir():
        raise FileNotFoundError(f"❌ weights.json 目录不存在: {weight_dir}")
    mapping: Dict[str, Path] = {}
    duplicates: Dict[str, list[str]] = {}
    for path in sorted(weight_dir.glob("*.json")):
        if not path.is_file():
            continue
        category = trigger_word_from_name(path.name)
        if not category:
            continue
        if category in mapping:
            duplicates.setdefault(category, [mapping[category].name]).append(path.name)
            continue
        mapping[category] = path
    if duplicates:
        detail = "; ".join(f"{k}: {v}" for k, v in duplicates.items())
        raise RuntimeError(f"❌ weights 目录存在重复类别词: {detail}")
    if not mapping:
        raise FileNotFoundError(f"❌ {weight_dir} 中没有 JSON 权重文件")
    return mapping


def load_weight_plan(json_path: Path, category: str) -> WeightPlan:
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"❌ 无法解析 {json_path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"❌ {json_path.name} 根节点必须是对象")
    files = payload.get("selected_files")
    weights = payload.get("best_seen_w")
    if not isinstance(files, list) or not files:
        raise ValueError(f"❌ {json_path.name} 缺少非空 selected_files")
    if not isinstance(weights, list) or not weights:
        raise ValueError(f"❌ {json_path.name} 缺少非空 best_seen_w")
    if len(files) != len(weights):
        raise ValueError(
            f"❌ {json_path.name} selected_files({len(files)}) 与 "
            f"best_seen_w({len(weights)}) 长度不一致"
        )
    selected: list[str] = []
    for item in files:
        name = Path(str(item)).name.strip()
        if not name:
            raise ValueError(f"❌ {json_path.name} selected_files 含空文件名")
        selected.append(name)
    parsed_w: list[float] = []
    for item in weights:
        try:
            value = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"❌ {json_path.name} best_seen_w 含非法数值: {item!r}") from exc
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"❌ {json_path.name} best_seen_w 含 NaN/Inf: {item!r}")
        parsed_w.append(value)
    extra = payload.get("extra_global_scale", 1.0)
    try:
        extra_scale = float(extra)
    except (TypeError, ValueError):
        extra_scale = 1.0
    # 阶段二固定读取 CMA 结果：selected_files + best_seen_w。
    # 不读取 fallback.selected_lora / fallback.scale，也不按 status 改挂载。
    return WeightPlan(
        category=category,
        json_path=json_path,
        selected_files=selected,
        best_seen_w=parsed_w,
        status=str(payload.get("status") or ""),
        extra_global_scale=extra_scale,
        payload=payload,
    )


def load_prompt_jobs(prompt_file: Path) -> list[PromptJob]:
    if not prompt_file.is_file():
        raise FileNotFoundError(f"❌ 提示词文件不存在: {prompt_file}")
    try:
        text = prompt_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = prompt_file.read_text(encoding="utf-8-sig")
    jobs: list[PromptJob] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if "," not in line:
            raise ValueError(f"❌ 提示词第 {line_no} 行缺少英文逗号分隔符: {shorten(line, 80)}")
        category, _rest = line.split(",", 1)
        category = category.strip()
        if not category:
            raise ValueError(f"❌ 提示词第 {line_no} 行类别词为空")
        if category in seen:
            say(f"⚠️  提示词第 {line_no} 行类别 {category} 重复，仍会按行推理")
        seen.add(category)
        jobs.append(PromptJob(line_no=line_no, category=category, prompt=line))
    if not jobs:
        raise ValueError(f"❌ 提示词文件没有有效行: {prompt_file}")
    return jobs


def ensure_output_dir(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"❌ 无法创建输出目录 {path}: {exc}") from exc
    if not os.access(path, os.W_OK):
        raise RuntimeError(f"❌ 输出目录不可写: {path}")
    return path


def save_images(images: Sequence[Image.Image], class_dir: Path,
                category: str, start_index: int) -> list[Path]:
    ensure_output_dir(class_dir)
    now = datetime.now()
    date_stamp = now.strftime("%Y%m%d")
    time_stamp = now.strftime("%H%M%S")
    paths: list[Path] = []
    for offset, image in enumerate(images):
        index = start_index + offset
        name = f"{category}_{date_stamp}_{time_stamp}_{index:03d}.png"
        path = class_dir / name
        try:
            image.save(path)
        except OSError as exc:
            raise RuntimeError(f"❌ 图像保存失败 {path}: {exc}") from exc
        paths.append(path)
    return paths


def confirm_start(skip: bool, n_jobs: int, loops: int) -> bool:
    if skip:
        say("✅ --yes：跳过确认，直接开始推理")
        return True
    total = n_jobs * max(int(loops), 1)
    try:
        answer = input(
            f"❓ 即将推理 {n_jobs} 条提示词 × {loops} 轮 = {total} 次，是否继续？[y/N]: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        say("\n⏹️  未收到确认，已取消")
        return False
    if answer in {"y", "yes"}:
        return True
    say("👋 已取消")
    return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B6 阶段二：按 weights.json 挂载 LoRA，SDXL Euler/simple 推理出图",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML 配置路径")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="每轮 batch_size，默认 1")
    parser.add_argument("--loops", type=int, default=None, help="整体循环次数，默认 1")
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--denoise", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None, help=f"固定噪波随机种；默认每轮随机 {SEED_BITS} 位")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--vae-dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--folds", type=str, default="", help="逗号分隔的类别词；默认提示词文件中的全部行")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认")
    parser.add_argument("--dry-run", action="store_true", help="只校验提示词 / weights / LoRA，不加载底模")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def merge_runtime(args: argparse.Namespace) -> tuple[GenConfig, dict]:
    yaml_cfg = load_yaml_config(Path(args.config).expanduser()) if args.config else {}
    paths = yaml_cfg.get("paths") if isinstance(yaml_cfg.get("paths"), dict) else {}
    infer = yaml_cfg.get("inference") if isinstance(yaml_cfg.get("inference"), dict) else {}
    negative = yaml_cfg.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT
    if isinstance(negative, str):
        negative = " ".join(negative.split())

    def pick(cli_value, yaml_map, yaml_key, default):
        if cli_value is not None:
            return cli_value
        if yaml_key in yaml_map and yaml_map[yaml_key] is not None:
            return yaml_map[yaml_key]
        return default

    model_dir = Path(pick(args.model_dir, paths, "model_dir", DEFAULT_MODEL_DIR)).expanduser()
    lora_dir = Path(pick(args.lora_dir, paths, "lora_dir", DEFAULT_LORA_DIR)).expanduser()
    weights_dir = Path(pick(args.weights_dir, paths, "weights_dir", DEFAULT_WEIGHTS_DIR)).expanduser()
    prompt_file = Path(pick(args.prompt_file, paths, "prompt_file", DEFAULT_PROMPT_FILE)).expanduser()
    output_dir = Path(pick(args.output_dir, paths, "output_dir", DEFAULT_OUTPUT_DIR)).expanduser()

    cfg = GenConfig(
        width=int(pick(args.width, infer, "width", DEFAULT_WIDTH)),
        height=int(pick(args.height, infer, "height", DEFAULT_HEIGHT)),
        batch_size=int(pick(args.batch_size, infer, "batch_size", DEFAULT_BATCH_SIZE)),
        steps=int(pick(args.steps, infer, "steps", DEFAULT_STEPS)),
        guidance=float(pick(args.guidance, infer, "guidance", DEFAULT_GUIDANCE_SCALE)),
        denoise=float(pick(args.denoise, infer, "denoise", DEFAULT_DENOISE)),
        seed=args.seed,
        negative_prompt=negative,
        output_dir=output_dir,
        dtype=str(pick(args.dtype, infer, "dtype", "fp16")),
        vae_dtype=str(pick(args.vae_dtype, infer, "vae_dtype", "fp32")),
        model_dir=model_dir,
        variant=args.variant,
        extra_global_scale=float(infer.get("extra_global_scale", 1.0)),
    )
    runtime = {
        "lora_dir": lora_dir,
        "weights_dir": weights_dir,
        "prompt_file": prompt_file,
        "loops": int(pick(args.loops, infer, "loops", DEFAULT_LOOPS)),
        "yaml_cfg": yaml_cfg,
    }
    return cfg, runtime


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def print_banner(cfg: GenConfig, runtime: dict) -> None:
    say("=" * 78)
    say("🚢  B6 阶段二  ShipLoraHub  Retrieve-then-Compose  ·  SDXL 推理出图")
    say("=" * 78)
    gpu_name = torch.cuda.get_device_name(CUDA_LOCAL_INDEX) if torch.cuda.is_available() else "无 CUDA"
    say(f"🖥️  {gpu_name} | {CUDA_VISIBLE_NOTE}")
    say(f"⚙️  {cfg.summary()}")
    say(f"📂 SDXL 底模     : {cfg.model_dir}")
    say(f"📚 LoRA 专家库   : {runtime['lora_dir']}")
    say(f"⚖️  weights.json  : {runtime['weights_dir']}")
    say(f"📝 提示词文件    : {runtime['prompt_file']}")
    say(f"💾 出图目录      : {cfg.output_dir}")
    say(f"🔁 整体循环次数  : {runtime['loops']}  | batch_size={cfg.batch_size}")
    say("🚫 本程序只推理出图，不算 CLIP / DINOv2 / FID")
    say("📌 挂载口径：一律 selected_files + best_seen_w；忽略 fallback_b4")
    say("🔗 预读下一行列别：同类保持 LoRA，换类才卸载并重新挂载")
    say("💡 提示词原文整行参与推理（含逗号前的类别词）；LoRA 只靠 set_adapters 挂载")


def validate_jobs(
    jobs: list[PromptJob],
    weight_map: Dict[str, Path],
    engine: SDXLEulerEngine,
    extra_global_scale: float,
) -> list[tuple[PromptJob, WeightPlan, list[Path]]]:
    prepared: list[tuple[PromptJob, WeightPlan, list[Path]]] = []
    errors: list[str] = []
    for job in jobs:
        if job.category not in weight_map:
            errors.append(f"第 {job.line_no} 行类别 {job.category} 在 weights 目录中没有匹配的 JSON")
            continue
        try:
            plan = load_weight_plan(weight_map[job.category], job.category)
            lora_paths = [engine.resolve_lora_file(name) for name in plan.selected_files]
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            errors.append(f"第 {job.line_no} 行 {job.category}: {exc}")
            continue
        if abs(plan.extra_global_scale - extra_global_scale) > 1e-9:
            say(
                f"⚠️  {job.category}: weights.json extra_global_scale="
                f"{plan.extra_global_scale:g}（将按 JSON 值使用）"
            )
        prepared.append((job, plan, lora_paths))
        w_text = ", ".join(f"{w:.4f}" for w in plan.best_seen_w)
        files_text = ", ".join(p.name for p in lora_paths)
        status_note = plan.status or "-"
        if status_note == "fallback_b4":
            status_note = "fallback_b4(忽略,按CMA挂载)"
        say(
            f"   ✅ {job.category:<24} status={status_note:<28} "
            f"LoRA=[{files_text}]  w=[{w_text}]"
        )
    if errors:
        for item in errors:
            say(f"   ❌ {item}")
        raise RuntimeError(f"预校验失败 {len(errors)} 条，已中止（未加载底模推理）")
    return prepared


def _safe_unmount(engine: SDXLEulerEngine) -> None:
    try:
        engine.unmount_selected_loras()
    except Exception as exc:
        say(f"⚠️  卸载 LoRA 时出错: {type(exc).__name__}: {exc}")
        engine._free_cache()


def run_pipeline(
    engine: SDXLEulerEngine,
    cfg: GenConfig,
    prepared: list[tuple[PromptJob, WeightPlan, list[Path]]],
    loops: int,
) -> tuple[int, int]:
    ok = 0
    failed = 0
    class_counters: Dict[str, int] = {}
    sequence: list[tuple[int, PromptJob, WeightPlan, list[Path]]] = []
    for loop_i in range(1, max(int(loops), 1) + 1):
        for job, plan, lora_paths in prepared:
            sequence.append((loop_i, job, plan, lora_paths))
    total = len(sequence)
    mounted_category: str | None = None
    current_loop = 0
    for idx, (loop_i, job, plan, lora_paths) in enumerate(sequence):
        if loop_i != current_loop:
            current_loop = loop_i
            say(f"\n🔁 整体循环 {loop_i}/{loops}")
        next_item = sequence[idx + 1] if idx + 1 < total else None
        next_category = next_item[1].category if next_item is not None else None
        keep_lora = next_category == job.category
        round_id = idx + 1
        say("-" * 78)
        say(
            f"🟢 [{round_id}/{total}] 第 {job.line_no} 行 | 类别 {job.category} | "
            f"{engine.memory_text()}"
        )
        say(f"📝 提示词: {shorten(job.prompt, 100)}")
        if next_item is None:
            say("👀 预读下一行: （已是最后一条）")
        else:
            say(
                f"👀 预读下一行: 第 {next_item[1].line_no} 行 | 类别 {next_category}"
                f"{' | 同类，推理后保持挂载' if keep_lora else ' | 换类，推理后卸载再挂载'}"
            )
        triggers = [trigger_word_from_name(p.name) for p in lora_paths]
        say(f"🔑 所选 LoRA 触发词: {', '.join(triggers)}")
        seed = cfg.next_seed()
        success = False
        try:
            if mounted_category == job.category and engine.active_adapter_names:
                say(f"♻️  类别未变，沿用已挂载 LoRA（不卸载 / 不重挂）")
            else:
                if engine.active_adapter_names:
                    say(f"🧹 当前挂载类别 {mounted_category} 与本行 {job.category} 不同，先卸载")
                    _safe_unmount(engine)
                    mounted_category = None
                say(
                    f"⚖️  挂载 selected_files × best_seen_w"
                    f"{'（JSON status=fallback_b4 已忽略）' if plan.status == 'fallback_b4' else ''}"
                )
                scale = plan.extra_global_scale if plan.extra_global_scale else cfg.extra_global_scale
                engine.mount_selected_loras(lora_paths, plan.best_seen_w, extra_global_scale=scale)
                mounted_category = job.category
            images, meta = engine.generate(job.prompt, cfg, seed)
            class_dir = Path(cfg.output_dir) / job.category
            start_index = class_counters.get(job.category, 0) + 1
            paths = save_images(images, class_dir, job.category, start_index)
            class_counters[job.category] = start_index + len(paths) - 1
            ok += 1
            success = True
            say(f"💾 已保存 {len(paths)} 张:")
            for path in paths:
                say(f"   ✅ {path}")
            say(
                f"⏱️  采样 {meta['steps']} 步 / 耗时 {meta['seconds']:.1f}s | "
                f"种子 {seed} | 正向 token {meta['pos_tokens']} | "
                f"{engine.memory_text()}"
            )
        except KeyboardInterrupt:
            say("\n⏹️  本条被中断")
            failed += 1
            _safe_unmount(engine)
            mounted_category = None
            raise
        except torch.cuda.OutOfMemoryError as exc:
            say(f"🔥 显存不足: {exc}")
            failed += 1
            engine._free_cache()
        except Exception as exc:
            say(f"❌ 本条失败: {type(exc).__name__}: {exc}")
            failed += 1
            engine._free_cache()

        if success and keep_lora:
            say(f"🔗 下一行仍是 {job.category}，LoRA 保持挂载")
            continue
        if engine.active_adapter_names or mounted_category is not None:
            if success and next_category is not None:
                say(f"🧹 下一行类别改为 {next_category}，卸载当前 LoRA")
            elif success:
                say("🧹 队列结束，卸载当前 LoRA")
            else:
                say("🧹 本条失败，卸载当前 LoRA，下一行将重新挂载")
            _safe_unmount(engine)
            mounted_category = None
    if engine.active_adapter_names:
        _safe_unmount(engine)
    return ok, failed


def main() -> int:
    args = parse_args()
    cfg, runtime = merge_runtime(args)
    try:
        cfg.validate()
    except ValueError as exc:
        say(str(exc))
        return 2
    if runtime["loops"] < 1:
        say("❌ --loops 必须 ≥ 1")
        return 2

    if not torch.cuda.is_available():
        say("❌ 未检测到可用的 CUDA 设备，任务要求加载到 GPU 上推理")
        return 2
    device = torch.device("cuda", CUDA_LOCAL_INDEX)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print_banner(cfg, runtime)

    engine = SDXLEulerEngine(
        model_dir=cfg.model_dir,
        device=device,
        dtype=cfg.dtype,
        vae_dtype=cfg.vae_dtype,
        variant=cfg.variant,
        lora_dir=runtime["lora_dir"],
        verbose=not args.quiet,
    )

    try:
        engine.scan_lora_expert_bank()
        if not engine.lora_files:
            say("❌ LoRA 专家库为空，无法挂载")
            return 2
        weight_map = index_weight_jsons(runtime["weights_dir"])
        say(f"⚖️  已索引 {len(weight_map)} 个 weights.json:")
        for category, path in weight_map.items():
            say(f"   • {category:<24} → {path.name}")
        jobs = load_prompt_jobs(runtime["prompt_file"])
        if args.folds.strip():
            wanted = {item.strip() for item in args.folds.split(",") if item.strip()}
            jobs = [job for job in jobs if job.category in wanted]
            missing = wanted - {job.category for job in jobs}
            if missing:
                say(f"⚠️  --folds 中未出现在提示词文件的类别: {sorted(missing)}")
            if not jobs:
                say("❌ --folds 过滤后没有可推理的提示词")
                return 2
        say(f"📝 将推理 {len(jobs)} 条提示词（空行已跳过）")
        prepared = validate_jobs(jobs, weight_map, engine, cfg.extra_global_scale)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        say(f"❌ 预校验失败: {exc}")
        return 2

    if args.dry_run:
        say(f"🧪 dry-run 通过：{len(prepared)} 条提示词均可匹配 weights.json 与 LoRA，未加载底模")
        return 0

    if not confirm_start(args.yes, len(prepared), runtime["loops"]):
        return 0

    try:
        engine.load()
    except KeyboardInterrupt:
        say("\n⏹️  加载被中断")
        return 130
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        say(f"❌ 模型加载失败: {exc}")
        return 2

    if not args.no_warmup:
        say("🔥 预热采样链路…")
        engine.warmup(cfg)

    started = time.time()
    try:
        ok, failed = run_pipeline(engine, cfg, prepared, runtime["loops"])
    except KeyboardInterrupt:
        say("\n👋 收到中断，正在释放显存…")
        try:
            engine.unload()
        except Exception:
            pass
        return 130

    elapsed = time.time() - started
    say("=" * 78)
    say(f"🏁 推理结束：成功 {ok} 张批次 / 失败 {failed} | 耗时 {elapsed:.1f}s")
    say(f"📁 图片目录: {cfg.output_dir}/{{类别词}}/")
    say("🧹 正在释放显存…")
    try:
        engine.unload()
    except Exception as exc:
        say(f"⚠️  释放显存时出错: {exc}")
    say("👋 阶段二程序退出")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
