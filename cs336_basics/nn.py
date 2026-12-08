from __future__ import annotations

import math

import einops
import torch
import torch.nn as nn
from jaxtyping import Float, Int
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
        self.weight: nn.Parameter = nn.Parameter(
            torch.ones((d_model,), device=device, dtype=dtype)
        )

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        dtype = x.dtype
        x = x.to(torch.float32)
        inv_rms = torch.rsqrt(einops.reduce(x**2, "... d -> ... 1" , "mean") + self.eps)
        return (x * self.weight * inv_rms).to(dtype)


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
            d_ff =  max(round((8 / 3 * d_model) / 64), 1) * 64

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # gate
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # down
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)  # up

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        return self.w2(silu(self.w1(x)) * self.w3(x))
