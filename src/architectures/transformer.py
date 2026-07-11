"""Lightweight Physics-Informed Transformer backbone for APEX-PINN.

Key design choices
------------------
* **Fourier positional encoding** reuses the same idea as the MLP
  backbone to inject multi-scale spatial awareness.
* **Cross-attention between physics channels**: the raw input is split
  into spatial (x, y, t) and parameter (Ha, Ra, Rem) groups; a
  cross-attention block lets the parameter context modulate the spatial
  representation.
* **Compact size** (4 heads, 64-dim) keeps parameters comparable to the
  MLP / KAN backbones so comparisons are fair.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.architectures.base import PINNBackbone


# =====================================================================
# Building blocks
# =====================================================================

class FourierPositionalEncoding(nn.Module):
    """Deterministic sinusoidal encoding identical in spirit to the MLP's
    Fourier features but with *learned* frequency scales.

    Parameters
    ----------
    input_dim : int
        Number of raw input features.
    embed_dim : int
        Target embedding dimensionality (must be even).
    """

    def __init__(self, input_dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        assert embed_dim % 2 == 0, "embed_dim must be even"
        self.linear = nn.Linear(input_dim, embed_dim // 2)
        self.output_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = self.linear(x)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head self-attention over a *set* of tokens.

    Parameters
    ----------
    embed_dim : int
        Total embedding dimension.
    num_heads : int
        Number of attention heads.
    dropout : float
        Dropout on attention weights.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, S, D) or (S, D)  — a set of *S* tokens.
        """
        needs_batch = x.dim() == 2
        if needs_batch:
            x = x.unsqueeze(0)  # (1, S, D)

        B, S, D = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, S, d)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) / self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, S, D)
        out = self.proj(out)

        if needs_batch:
            out = out.squeeze(0)
        return out


class CrossAttention(nn.Module):
    """Cross-attention: *query* tokens attend to *context* tokens.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension for both query and context.
    num_heads : int
        Number of attention heads.
    """

    def __init__(self, embed_dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.wq = nn.Linear(embed_dim, embed_dim)
        self.wk = nn.Linear(embed_dim, embed_dim)
        self.wv = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self, query: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        needs_batch = query.dim() == 2
        if needs_batch:
            query = query.unsqueeze(0)
            context = context.unsqueeze(0)

        B, Sq, D = query.shape
        Sc = context.shape[1]

        q = self.wq(query).reshape(B, Sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(context).reshape(B, Sc, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(context).reshape(B, Sc, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.softmax((q @ k.transpose(-2, -1)) / self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Sq, D)
        out = self.proj(out)

        if needs_batch:
            out = out.squeeze(0)
        return out


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: LayerNorm → Attention → residual → FFN.

    Parameters
    ----------
    embed_dim : int
        Hidden dimension.
    num_heads : int
        Number of attention heads.
    ffn_mult : int
        FFN hidden dimension = ``embed_dim * ffn_mult``.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * ffn_mult),
            nn.GELU(),
            nn.Linear(embed_dim * ffn_mult, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# =====================================================================
# Full Transformer backbone
# =====================================================================

class PhysicsTransformer(PINNBackbone):
    """Lightweight Transformer backbone for physics-informed learning.

    The architecture treats each collocation point as a *single-token
    sequence* (no spatial tokenisation needed since PINNs evaluate
    point-wise).  Spatial and parameter inputs receive separate Fourier
    encodings, then cross-attention lets parameter context modulate
    the spatial representation before self-attention blocks refine it.

    Parameters
    ----------
    input_dim : int
        Raw input dimensionality.
    output_dim : int
        Raw output dimensionality.
    embed_dim : int
        Internal hidden dimension.
    num_heads : int
        Number of attention heads.
    num_layers : int
        Number of self-attention blocks.
    spatial_dim : int
        How many of the leading input features are spatial (x, y, t).
    """

    def __init__(
        self,
        input_dim: int = 6,
        output_dim: int = 6,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        spatial_dim: int = 3,
    ) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim)

        self.spatial_dim = spatial_dim
        param_dim = input_dim - spatial_dim

        # Separate Fourier encodings
        self.spatial_enc = FourierPositionalEncoding(spatial_dim, embed_dim)
        self.param_enc = FourierPositionalEncoding(
            max(param_dim, 1), embed_dim
        )

        # Cross-attention: spatial queries attend to parameter context
        self.cross_attn = CrossAttention(embed_dim, num_heads)
        self.cross_norm = nn.LayerNorm(embed_dim)

        # Self-attention blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)]
        )

        # Output head
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, output_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Small output-layer init for stable start."""
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (N, input_dim)

        Returns
        -------
        (N, output_dim)
        """
        # Split into spatial & parameter
        x_spatial = x[:, : self.spatial_dim]
        x_param = x[:, self.spatial_dim :]
        if x_param.shape[1] == 0:
            # If no parameters, use a dummy zero
            x_param = torch.zeros(x.shape[0], 1, device=x.device)

        # Encode  → (N, embed_dim) each
        h_spatial = self.spatial_enc(x_spatial)  # (N, D)
        h_param = self.param_enc(x_param)  # (N, D)

        # Reshape to (N, 1, D) for attention (each point is its own sequence)
        h_s = h_spatial.unsqueeze(1)  # (N, 1, D)
        h_p = h_param.unsqueeze(1)  # (N, 1, D)

        # Cross-attention: spatial ← parameter context
        h = h_s + self.cross_attn(self.cross_norm(h_s), h_p)

        # Self-attention refinement
        for block in self.blocks:
            h = block(h)

        # Collapse token dim and project to output
        h = h.squeeze(1)  # (N, D)
        return self.head(h)
