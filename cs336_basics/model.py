from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Float, Int
from torch import Tensor

from cs336_basics.nn import RotaryPositionalEmbedding

# Primitives available in cs336_basics.nn:
# Embedding, Linear, MultiHeadSelfAttention, RMSNorm, RotaryPositionalEmbedding, SwiGLU


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block.

    Forward:
        y = x + attn(ln1(x), token_positions)
        z = y + ffn(ln2(y))

    Submodules should be named `ln1`, `attn`, `ln2`, `ffn` to match reference `state_dict` keys.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        x: Float[Tensor, " ... seq_len d_model"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len d_model"]:
        raise NotImplementedError


class TransformerLM(nn.Module):
    """Pre-norm decoder-only Transformer language model with RoPE and untied `lm_head`.

    Forward:
        token_embeddings -> num_layers x TransformerBlock -> ln_final -> lm_head (raw logits).

    Submodules should be named `token_embeddings`, `layers` (`nn.ModuleList`), `ln_final`,
    and `lm_head` to match reference `state_dict` keys.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        in_indices: Int[Tensor, " ... seq_len"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len vocab_size"]:
        raise NotImplementedError
