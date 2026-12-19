"""CLIP 长文本分块编码，算法对齐 v3_sdxl_euler_simple_interactive_inference.py。"""

from __future__ import annotations

from typing import Any

import torch
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

CLIP_MAX_LENGTH = 77
CLIP_CONTENT_LENGTH = CLIP_MAX_LENGTH - 2


def content_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[int]:
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None:
        return list(backend.encode(text, add_special_tokens=False).ids)
    import logging as logging_mod

    token_logger = logging_mod.getLogger("transformers.tokenization_utils_base")
    previous_level = token_logger.level
    token_logger.setLevel(logging_mod.ERROR)
    try:
        tokens = tokenizer.tokenize(text, add_special_tokens=False)
        return list(tokenizer.convert_tokens_to_ids(tokens))
    finally:
        token_logger.setLevel(previous_level)


def chunk_token_ids(tokenizer: CLIPTokenizer, text: str) -> list[list[int]]:
    content_ids = content_token_ids(tokenizer, text)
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


def encode_clip_chunks(
    text_encoder: CLIPTextModel | CLIPTextModelWithProjection,
    chunk_ids: list[list[int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden_states_list: list[torch.Tensor] = []
    pooled_output: torch.Tensor | None = None
    for ids in chunk_ids:
        input_ids = torch.tensor([ids], device=device)
        output = text_encoder(input_ids, output_hidden_states=True)
        hidden_states_list.append(output.hidden_states[-2])
        if pooled_output is None and output[0].ndim == 2:
            pooled_output = output[0]
    return torch.cat(hidden_states_list, dim=1), pooled_output


def pad_chunks(chunks: list[list[int]], tokenizer: CLIPTokenizer, num_chunks: int) -> list[list[int]]:
    empty_chunk = chunk_token_ids(tokenizer, "")[0]
    return chunks + [empty_chunk] * (num_chunks - len(chunks))


def encode_conditional_prompt(
    components: dict[str, Any],
    prompt: str,
    device: torch.device,
    dtype: torch.dtype,
    num_chunks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """只编码正向条件，返回 [1, seq, dim] hidden 与 [1, dim] pooled。"""
    tokenizer = components["tokenizer"]
    tokenizer_2 = components["tokenizer_2"]
    chunks_1 = chunk_token_ids(tokenizer, prompt)
    chunks_2 = chunk_token_ids(tokenizer_2, prompt)
    used_chunks = max(len(chunks_1), len(chunks_2), int(num_chunks or 1))

    hidden_1, _ = encode_clip_chunks(
        components["text_encoder"],
        pad_chunks(chunks_1, tokenizer, used_chunks),
        device,
    )
    hidden_2, pooled = encode_clip_chunks(
        components["text_encoder_2"],
        pad_chunks(chunks_2, tokenizer_2, used_chunks),
        device,
    )
    if pooled is None:
        raise RuntimeError("text_encoder_2 未返回池化向量，无法构造 SDXL added_cond_kwargs")
    prompt_embeds = torch.cat([hidden_1, hidden_2], dim=-1).to(device=device, dtype=dtype)
    pooled_embeds = pooled.to(device=device, dtype=dtype)
    return prompt_embeds, pooled_embeds, used_chunks
