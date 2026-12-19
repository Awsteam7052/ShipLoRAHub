from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from diffusers.loaders.lora_conversion_utils import (
    _convert_non_diffusers_lora_to_diffusers,
    _maybe_map_sgm_blocks_to_diffusers,
)
import numpy as np
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from .config import Phase1Config
from .data import LoRAExpert, SupportPair, fit_canvas
from .text_encode import encode_conditional_prompt

WEIGHT_PREFIXES = ("diffusion_pytorch_model", "model")


def to_torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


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
        raise RuntimeError(f"{folder} 中存在多个权重变体 {sorted(variants)}，请指定 variant")
    return None


def build_retrieval_scheduler(
    cfg: Phase1Config,
    device: torch.device,
    extra_timesteps: Sequence[int] | None = None,
) -> EulerDiscreteScheduler:
    scheduler = EulerDiscreteScheduler.from_pretrained(cfg.base_model_dir, subfolder="scheduler")
    scheduler.config.timestep_spacing = cfg.timestep_spacing
    scheduler.config.use_karras_sigmas = cfg.use_karras_sigmas
    scheduler.config.steps_offset = cfg.steps_offset
    scheduler.set_timesteps(cfg.scheduler_num_train_timesteps, device=device)
    needed = list(cfg.timesteps) + list(extra_timesteps or [])
    missing = [t for t in needed if not bool((scheduler.timesteps == t).any())]
    if missing:
        raise RuntimeError(
            f"检索时间步 {missing} 不在 Euler 离散表中。"
            f"前 8 个 timesteps={scheduler.timesteps[:8].tolist()}"
        )
    return scheduler


def sigma_for_timestep(
    scheduler: EulerDiscreteScheduler,
    timestep: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    matches = (scheduler.timesteps == timestep).nonzero()
    if matches.numel() == 0:
        raise KeyError(f"timestep {timestep} 不在 scheduler.timesteps 中")
    index = int(matches[0].item())
    return scheduler.sigmas[index].to(device=device, dtype=dtype)


def convert_kohya_lora(path: Path, unet: UNet2DConditionModel) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    raw_state_dict = load_safetensors(str(path), device="cpu")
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
    return state_dict, network_alphas


def unload_all_adapters(unet: UNet2DConditionModel) -> None:
    peft_config = getattr(unet, "peft_config", None)
    names = list(peft_config.keys()) if isinstance(peft_config, dict) else []
    if not names:
        return
    if hasattr(unet, "delete_adapters"):
        try:
            unet.delete_adapters(names)
        except TypeError:
            for name in names:
                unet.delete_adapters(name)
        return
    if hasattr(unet, "delete_adapter"):
        for name in names:
            unet.delete_adapter(name)


class RetrievalEngine:
    def __init__(self, cfg: Phase1Config, device: torch.device, verbose: bool = True):
        self.cfg = cfg
        self.device = device
        self.verbose = verbose
        self.components: dict[str, Any] = {}
        self.scheduler: EulerDiscreteScheduler | None = None
        self.lora_cache: dict[str, tuple[dict[str, torch.Tensor], Any]] = {}
        self.adapter_by_class: dict[str, str] = {}
        self.resident_mounted = False
        self.active_adapter: str | None = None
        self.load_seconds = 0.0
        self.mount_seconds = 0.0
        self.dtype = to_torch_dtype(cfg.dtype)
        self.vae_dtype = to_torch_dtype(cfg.vae_dtype)

    def load_base(self) -> None:
        started = time.time()
        model_dir = self.cfg.base_model_dir
        if self.cfg.variant is None:
            v_te = detect_weight_variant(model_dir, "text_encoder")
            v_te2 = detect_weight_variant(model_dir, "text_encoder_2")
            v_unet = detect_weight_variant(model_dir, "unet")
            v_vae = detect_weight_variant(model_dir, "vae")
        else:
            forced = None if str(self.cfg.variant).lower() == "none" else self.cfg.variant
            v_te = v_te2 = v_unet = v_vae = forced

        if self.verbose:
            print(f"📂 底模: {model_dir}")
            print(f"🎯 设备: {self.device} (unet/clip={self.cfg.dtype}, vae={self.cfg.vae_dtype})")
            print(f"🔎 权重变体: te={v_te}, te2={v_te2}, unet={v_unet}, vae={v_vae}")

        self.components["tokenizer"] = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
        self.components["tokenizer_2"] = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer_2")
        self.components["text_encoder"] = CLIPTextModel.from_pretrained(
            model_dir, subfolder="text_encoder", torch_dtype=self.dtype, variant=v_te
        ).to(self.device)
        self.components["text_encoder_2"] = CLIPTextModelWithProjection.from_pretrained(
            model_dir, subfolder="text_encoder_2", torch_dtype=self.dtype, variant=v_te2
        ).to(self.device)
        self.components["unet"] = UNet2DConditionModel.from_pretrained(
            model_dir, subfolder="unet", torch_dtype=self.dtype, variant=v_unet
        ).to(self.device)
        self.components["vae"] = AutoencoderKL.from_pretrained(
            model_dir, subfolder="vae", torch_dtype=self.vae_dtype, variant=v_vae
        ).to(self.device)
        extra = tuple(int(t) for t in (getattr(self.cfg, "sensitivity_union_timesteps", ()) or ()))
        self.scheduler = build_retrieval_scheduler(self.cfg, self.device, extra_timesteps=extra)

        for module in (
            self.components["text_encoder"],
            self.components["text_encoder_2"],
            self.components["unet"],
            self.components["vae"],
        ):
            module.eval()
            module.requires_grad_(False)

        self.load_seconds = time.time() - started
        if self.verbose:
            print(f"✅ 底模已常驻显存 ⏱️ {self.load_seconds:.1f}s | {self.memory_text()}")

    def _converted_lora(self, expert: LoRAExpert) -> tuple[dict[str, torch.Tensor], Any]:
        cached = self.lora_cache.get(expert.class_name)
        if cached is None:
            cached = convert_kohya_lora(expert.path, self.components["unet"])
            self.lora_cache[expert.class_name] = cached
        return cached

    def adapter_name(self, class_name: str) -> str:
        return f"b4_{class_name}"

    def _inject_adapter(self, expert: LoRAExpert) -> str:
        adapter_name = self.adapter_name(expert.class_name)
        if adapter_name in self.adapter_by_class.values():
            return adapter_name
        state_dict, network_alphas = self._converted_lora(expert)
        unet = self.components["unet"]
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
        self.adapter_by_class[expert.class_name] = adapter_name
        return adapter_name

    def mount_all_loras(self, experts: list[LoRAExpert]) -> None:
        """20 个 LoRA 全部注入 UNet 并立即 disable，后续只切换 adapter。"""
        if self.resident_mounted and len(self.adapter_by_class) == len(experts):
            self.disable_all_loras()
            return
        started = time.time()
        for expert in experts:
            if self.verbose:
                print(f"🧩 常驻挂载 LoRA {expert.file_name}")
            self._inject_adapter(expert)
        self.disable_all_loras()
        self.resident_mounted = True
        self.mount_seconds = time.time() - started
        if self.verbose:
            print(
                f"✅ 已常驻 {len(self.adapter_by_class)} 个 LoRA（全部 disable）"
                f" ⏱️ {self.mount_seconds:.1f}s | {self.memory_text()}"
            )

    def disable_all_loras(self) -> None:
        unet = self.components["unet"]
        if hasattr(unet, "disable_lora"):
            unet.disable_lora()
        self.active_adapter = None

    def activate_lora(self, expert: LoRAExpert, scale: float) -> str:
        """只激活这一个候选；留一目标必须从未传入。"""
        if expert.class_name not in self.adapter_by_class:
            self._inject_adapter(expert)
        adapter_name = self.adapter_by_class[expert.class_name]
        unet = self.components["unet"]
        if hasattr(unet, "enable_lora"):
            unet.enable_lora()
        if not hasattr(unet, "set_adapters"):
            raise RuntimeError("当前 UNet 不支持 set_adapters，无法切换常驻 LoRA")
        unet.set_adapters([adapter_name], weights=[float(scale)])
        self.active_adapter = adapter_name
        return adapter_name

    def encode_support_image(self, pair: SupportPair) -> torch.Tensor:
        vae = self.components["vae"]
        with Image.open(pair.image_path) as raw:
            raw.load()
            image, _ = fit_canvas(
                raw,
                width=self.cfg.canvas_width,
                height=self.cfg.canvas_height,
                pad_color=self.cfg.pad_color,
                crop_mode=self.cfg.crop_mode,
            )
        array = np.asarray(image, dtype="float32") / 255.0
        pixel = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        pixel = pixel * 2.0 - 1.0
        pixel = pixel.to(device=self.device, dtype=self.vae_dtype)

        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))
        shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
        with torch.no_grad():
            encoded = vae.encode(pixel)
            posterior = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded[0]
            latents = posterior.mode() if hasattr(posterior, "mode") else posterior.mean
            latents = (latents - shift_factor) * scaling_factor
        expected_h = self.cfg.canvas_height // self.cfg.vae_scale_factor
        expected_w = self.cfg.canvas_width // self.cfg.vae_scale_factor
        if tuple(latents.shape) != (1, self.cfg.latent_channels, expected_h, expected_w):
            raise RuntimeError(
                f"VAE latent 形状异常: {tuple(latents.shape)}, "
                f"期望 (1, {self.cfg.latent_channels}, {expected_h}, {expected_w})"
            )
        return latents.float().cpu()

    def encode_support_text(self, prompt: str, num_chunks: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
        with torch.no_grad():
            hidden, pooled, used = encode_conditional_prompt(
                self.components,
                prompt,
                device=self.device,
                dtype=self.dtype,
                num_chunks=num_chunks,
            )
        return hidden.cpu(), pooled.cpu(), used

    def time_ids(self) -> torch.Tensor:
        width, height = self.cfg.canvas_width, self.cfg.canvas_height
        return torch.tensor([[width, height, 0, 0, width, height]], dtype=torch.float32)

    def predict_eps(
        self,
        latents_in: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        pooled_embeds: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:
        unet = self.components["unet"]
        added = {"text_embeds": pooled_embeds, "time_ids": time_ids}
        noise_pred = unet(
            latents_in,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added,
            return_dict=False,
        )[0]
        return noise_pred

    def memory_text(self) -> str:
        if not torch.cuda.is_available():
            return "显存: 无 CUDA"
        allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        total = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
        return f"显存 {allocated:.2f}GB / 预留 {reserved:.2f}GB / 共 {total:.2f}GB"

    def peak_vram_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3))

    def reset_peak_vram(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def unload(self) -> None:
        try:
            self.disable_all_loras()
            if "unet" in self.components:
                unload_all_adapters(self.components["unet"])
        except Exception:
            pass
        for key in ("text_encoder", "text_encoder_2", "unet", "vae"):
            module = self.components.pop(key, None)
            del module
        self.components.clear()
        self.scheduler = None
        self.lora_cache.clear()
        self.adapter_by_class.clear()
        self.resident_mounted = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
