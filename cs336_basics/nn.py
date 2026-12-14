from __future__ import annotations

import math
from typing import TYPE_CHECKING

import einops
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int
from torch import Tensor

# Torch restrictions (PDF Sec. 1):
# - Do NOT use torch.nn, torch.nn.functional, or torch.optim EXCEPT:
#   nn.Parameter, nn containers (Module, ModuleList, Sequential, ...),
#   nn.init.trunc_normal_, and torch.optim.Optimizer.
# - All other torch.* ops and einops / einx are allowed.

# Architectural differences from standard Transformer:
#
# - LayerNorm is in the front of the block (pre-norm; now the dominant strategy)
# - Rotary position embeddings (RoPE) instead of sin / cos embeddings
# - SwiGLU vs ReLU
# - No bias in linear layers or LayerNorm (RMSNorm)
#
# Copied from Llama:
# - (Many many) different papers present different architectural choices
# - What do all these models have in common? What parts vary? What lessons available?
# - Heavily decided by *stability tricks* and decisions are based on tradeoffs


class Linear(nn.Module):
    """Bias-free linear transformation: y = x @ W^T.

    Stores weight as an nn.Parameter of shape (out_features, in_features),
    initialized with trunc_normal_(mean=0, std=sqrt(2 / (in + out)), a=-3*std, b=3*std).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        std = math.sqrt(2 / (in_features + out_features))
        data = torch.empty((out_features, in_features), device=device, dtype=dtype)
        nn.init.trunc_normal_(tensor=data, mean=0, std=std, a=-3 * std, b=3 * std)
        self.weight: nn.Parameter = nn.Parameter(data)

    def forward(self, x: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return einops.einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")

    if TYPE_CHECKING:
        __call__ = forward


class Embedding(nn.Module):
    """Token embedding lookup table.

    Stores weight as an nn.Parameter of shape (num_embeddings, embedding_dim),
    initialized with trunc_normal_(mean=0, std=1, a=-3, b=3).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        data = torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        nn.init.trunc_normal_(tensor=data, mean=0, std=1, a=-3, b=3)
        self.weight: nn.Parameter = nn.Parameter(data)

    def forward(self, token_ids: Int[Tensor, " ..."]) -> Float[Tensor, " ... d_model"]:
        return self.weight[token_ids]

    if TYPE_CHECKING:
        __call__ = forward


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization over the last dimension.

    Stores learnable gain `weight` of shape (d_model,) initialized to ones.
    Upcasts input to float32 for variance / rsqrt computation, then casts back to input dtype.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.eps = eps
        self.weight: nn.Parameter = nn.Parameter(torch.ones((d_model,), device=device, dtype=dtype))

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        dtype = x.dtype
        x = x.to(torch.float32)
        inv_rms = torch.rsqrt(einops.reduce(x**2, "... d -> ... 1", "mean") + self.eps)
        return (x * self.weight * inv_rms).to(dtype)

    if TYPE_CHECKING:
        __call__ = forward


def silu(x: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """SiLU (Swish) activation: x * sigmoid(x)."""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """Position-wise SwiGLU feed-forward network: W2(SiLU(W1 x) * (W3 x)).

    Submodules should be named `w1`, `w2`, `w3` (using `Linear`) to match reference state_dict keys.
    If `d_ff` is None, defaults to ~8/3 * d_model rounded to a multiple of 64.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        if d_ff is None:
            d_ff = max(round((8 / 3 * d_model) / 64), 1) * 64

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # gate
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # down
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)  # up

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        return self.w2(silu(self.w1(x)) * self.w3(x))

    if TYPE_CHECKING:
        __call__ = forward


def softmax(x: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """Numerically stable softmax along `dim`.

    Subtracts max along `dim` before exponentiating to avoid overflow.
    """
    x = x - x.amax(dim=dim, keepdim=True)
    exps = x.exp()
    return exps / exps.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """Scaled dot-product attention over arbitrary leading batch / head dimensions.

    `mask` is an optional boolean tensor where True = attend and False = mask out (-inf).
    """
    QK = einops.einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys")
    QK = QK / math.sqrt(Q.shape[-1])
    if mask is not None:
        QK = QK.masked_fill(~mask, -torch.inf)
    QK = softmax(QK, dim=-1)
    return einops.einsum(QK, V, "... queries keys, ... keys d_v -> ... queries d_v")


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) over adjacent feature pairs (x_{2k}, x_{2k+1}).

    Precomputes cos / sin tables up to `max_seq_len` and stores them as non-persistent buffers
    (`register_buffer(..., persistent=False)`) so they do not appear in `state_dict`.
    """

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()

        assert d_k % 2 == 0, f"RoPE is only defined for even d_k ({d_k})"
        positions = torch.arange(0, max_seq_len, device=device, dtype=torch.float32)
        ks: Tensor = torch.arange(0, d_k // 2, device=device, dtype=torch.float32)
        thetas = einops.einsum(positions, 1 / theta ** (2 * ks / d_k), "seq_len, ks -> seq_len ks")
        self.cos: Tensor  # ... seq_len ks
        self.sin: Tensor
        self.register_buffer("cos", thetas.cos(), persistent=False)
        self.register_buffer("sin", thetas.sin(), persistent=False)

    def forward(
        self,
        x: Float[Tensor, " ... seq_len d_k"],
        token_positions: Int[Tensor, " ... seq_len"],
    ) -> Float[Tensor, " ... seq_len d_k"]:

        # arrange into pairs
        x = einops.rearrange(x, "... seq_len (ks two) -> ... seq_len ks two", two=2)

        # create rotation matrices:  ... seq_len ks r c
        cos = self.cos[token_positions]  # ... seq_len ks
        sin = self.sin[token_positions]
        R = einops.rearrange([cos, -sin, sin, cos], "(r c) ... -> ... r c", r=2, c=2)

        # apply rotation matrices and stack
        x = einops.einsum(x, R, "... c, ... r c -> ... r")
        x = einops.rearrange(x, "... ks two -> ... (ks two)")

        return x

    if TYPE_CHECKING:
        __call__ = forward


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional RoPE.

    Submodules should be named `q_proj`, `k_proj`, `v_proj`, `output_proj` (using `Linear`)
    to match reference `state_dict` keys.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.rope = rope

        # ... d_model -> ... (h d)
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be a multiple of num_heads ({num_heads})"
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        # mixture of heads ... (h d) -> (d_model)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[Tensor, " ... seq_len d_model"],
        token_positions: Int[Tensor, " ... seq_len"] | None = None,
    ) -> Float[Tensor, " ... seq_len d_model"]:

        Qs = einops.rearrange(self.q_proj(x), "... (h d) -> h ... d", h=self.num_heads)
        Ks = einops.rearrange(self.k_proj(x), "... (h d) -> h ... d", h=self.num_heads)
        Vs = einops.rearrange(self.v_proj(x), "... (h d) -> h ... d", h=self.num_heads)

        seq_len = x.shape[-2]
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            Qs = self.rope(Qs, token_positions)
            Ks = self.rope(Ks, token_positions)

        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device))
        As = scaled_dot_product_attention(Qs, Ks, Vs, mask)  # h ... seq_len d

        return self.output_proj(einops.rearrange(As, "h ... d -> ... (h d)"))

    if TYPE_CHECKING:
        __call__ = forward
