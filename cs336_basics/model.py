from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from jaxtyping import Float, Int
from torch import Tensor

from cs336_basics.nn import (
    Embedding,
    Linear,
    MultiHeadSelfAttention,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
)

# Primitives available in cs336_basics.nn:
# Embedding, Linear, MultiHeadSelfAttention, RMSNorm, RotaryPositionalEmbedding, SwiGLU


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block.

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

        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device, dtype)

        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(
        self,
        x: Float[Tensor, " ... seq_len d_model"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len d_model"]:

        x = x + self.attn(self.ln1(x), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x

    if TYPE_CHECKING:
        __call__ = forward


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

        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)

        rope = RotaryPositionalEmbedding(
            theta=rope_theta,
            d_k=d_model // num_heads,
            max_seq_len=context_length,
            device=device
        )
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, rope, device, dtype)
            for _ in range(num_layers)
        ])

        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(
        self,
        in_indices: Int[Tensor, " ... seq_len"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len vocab_size"]:

        x = self.token_embeddings(token_ids=in_indices)
        for layer in self.layers:
            x = layer(x, token_positions)
        x = self.lm_head(self.ln_final(x))
        return x

    if TYPE_CHECKING:
        __call__ = forward
