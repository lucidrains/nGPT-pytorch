from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn, Tensor
from torch.nn import Module, ModuleList, Parameter
import torch.nn.functional as F

from einops import rearrange, reduce, einsum
from einops.layers.torch import Rearrange

from rotary_embedding_torch import RotaryEmbedding

from nGPT_pytorch.nGPT import exists, default, cast_tuple, Scale

# euclidean distance helpers

def safe_sqrt(t: Tensor, eps = 1e-6) -> Tensor:
    return (t.clamp(min = 0.) + eps).sqrt()

def linear_norm_and_dot(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    x_sq = reduce(x.square(), '... d -> ... 1', 'sum')
    w_sq = reduce(w.square(), 'm d -> m', 'sum')
    return x_sq + w_sq, F.linear(x, w)

def pairwise_norm_and_dot(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    q_sq = reduce(q.square(), '... i d -> ... i 1', 'sum')
    k_sq = reduce(k.square(), '... j d -> ... 1 j', 'sum')
    return q_sq + k_sq, einsum(q, k, '... i d, ... j d -> ... i j')

def l2_dist_squared(x: Tensor, w: Tensor) -> Tensor:
    sum_sq, dot = linear_norm_and_dot(x, w)
    return (sum_sq - 2. * dot).clamp(min = 0.)

def pairwise_l2_dist_squared(q: Tensor, k: Tensor) -> Tensor:
    sum_sq, dot = pairwise_norm_and_dot(q, k)
    return (sum_sq - 2. * dot).clamp(min = 0.)

def antipodal_l2_sim(x: Tensor, w: Tensor, eps = 1e-6) -> Tensor:
    sum_sq, dot = linear_norm_and_dot(x, w)
    two_dot = 2. * dot
    return safe_sqrt(sum_sq + two_dot, eps) - safe_sqrt(sum_sq - two_dot, eps)

def pairwise_antipodal_l2_sim(q: Tensor, k: Tensor, eps = 1e-6) -> Tensor:
    sum_sq, dot = pairwise_norm_and_dot(q, k)
    two_dot = 2. * dot
    return safe_sqrt(sum_sq + two_dot, eps) - safe_sqrt(sum_sq - two_dot, eps)

# CenterNorm from LipsFormer (Qi et al., 2023) - https://arxiv.org/abs/2304.09856

class CenterNorm(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim / (dim - 1) if dim > 1 else 1.
        self.gamma = Parameter(torch.ones(dim))
        self.beta = Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        x = x - x.mean(dim = -1, keepdim = True)
        return x * (self.scale * self.gamma) + self.beta

# euclidean linear

class EuclideanLinear(Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        *,
        antipodal = True,
        bias = True,
        eps = 1e-6
    ):
        super().__init__()
        self.antipodal = antipodal
        self.eps = eps
        self.out_scale = math.sqrt(dim / ((2. if antipodal else 1.) * dim_out))

        self.weight = Parameter(torch.randn(dim_out, dim) * (dim ** -0.5))
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if self.antipodal:
            out = antipodal_l2_sim(x, self.weight, eps = self.eps)
        else:
            out = -safe_sqrt(l2_dist_squared(x, self.weight), self.eps)
            out = out - out.mean(dim = -1, keepdim = True)

        out = out * self.out_scale

        if exists(self.bias):
            out = out + self.bias

        return out

# euclidean residual (geodesic LERP or LipsFormer weighted residual)

class EuclideanResidual(Module):
    def __init__(
        self,
        fn: Module,
        dim: int,
        init: float,
        scale: float | None = None,
        use_center_norm = True,
        use_lerp = True
    ):
        super().__init__()
        self.norm = CenterNorm(dim) if use_center_norm else nn.Identity()
        self.fn = fn
        self.use_lerp = use_lerp
        self.branch_scale = Scale(dim, init, default(scale, dim ** -0.5))

    def forward(self, x: Tensor, **kwargs):
        residual = x

        out = self.fn(self.norm(x), **kwargs)

        tuple_output = isinstance(out, tuple)

        if tuple_output:
            out, *rest = out

        alpha = self.branch_scale()

        out = residual.lerp(out, alpha) if self.use_lerp else (residual + alpha * out)

        if tuple_output:
            out = (out, *rest)

        return out

# L2 self-attention (Kim, Papamakarios, & Mnih, ICML 2021) - https://arxiv.org/abs/2006.04710

class EuclideanAttention(Module):
    def __init__(
        self,
        dim: int,
        *,
        dim_head = 64,
        heads = 8,
        causal = True,
        tie_qk = False,
        antipodal = True,
        attn_antipodal = False,
        s_attn_init: float | None = None,
        s_attn_scale: float | None = None,
        eps = 1e-6
    ):
        super().__init__()
        self.causal = causal
        self.tie_qk = tie_qk
        self.attn_antipodal = attn_antipodal
        self.eps = eps

        dim_inner = dim_head * heads
        Linear_ = partial(EuclideanLinear, antipodal = antipodal, eps = eps)

        self.to_q = Linear_(dim, dim_inner)
        self.to_k = self.to_q if tie_qk else Linear_(dim, dim_inner)
        self.to_v = Linear_(dim, dim_inner)

        default_attn_init = math.sqrt(dim_inner / 2.) if attn_antipodal else (heads * math.sqrt(dim_head))
        self.attn_scale = Scale(heads, default(s_attn_init, default_attn_init), default(s_attn_scale, dim ** -0.5))

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.to_out = Linear_(dim_inner, dim)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        rotary_embed: Module | None = None,
        value_residual: Tensor | None = None,
        return_values = False
    ):
        q = self.to_q(x)
        k = q if self.tie_qk else self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(self.split_heads, (q, k, v))

        if exists(value_residual):
            v = 0.5 * (v + value_residual)

        # rotary rotations are orthogonal isometries in Euclidean space

        if exists(rotary_embed):
            q = rotary_embed.rotate_queries_or_keys(q)
            k = rotary_embed.rotate_queries_or_keys(k)

        sim = pairwise_antipodal_l2_sim(q, k, eps = self.eps) if self.attn_antipodal else -pairwise_l2_dist_squared(q, k)
        sim = sim * rearrange(self.attn_scale().abs(), 'h -> 1 h 1 1')

        mask_value = -torch.finfo(sim.dtype).max

        if exists(mask):
            row_all_masked_out = ~mask.any(dim = -1)
            sim = sim.masked_fill(~rearrange(mask, 'b j -> b 1 1 j'), mask_value)

        if self.causal:
            i, j = sim.shape[-2:]
            causal_mask = torch.ones((i, j), device = x.device, dtype = torch.bool).triu(j - i + 1)
            sim = sim.masked_fill(causal_mask, mask_value)

        attn = sim.softmax(dim = -1)

        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        out = self.merge_heads(out)
        out = self.to_out(out)

        if exists(mask) and row_all_masked_out.any():
            out = out.masked_fill(rearrange(row_all_masked_out, 'b -> b 1 1'), 0.)

        if not return_values:
            return out

        return out, v

# euclidean feedforward

class EuclideanFeedForward(Module):
    def __init__(
        self,
        dim: int,
        *,
        expand_factor = 4.,
        antipodal = True,
        eps = 1e-6
    ):
        super().__init__()
        dim_inner = int(dim * expand_factor * 2 / 3)
        self.gate_scale = math.sqrt(dim_inner)

        Linear_ = partial(EuclideanLinear, antipodal = antipodal, eps = eps)

        self.to_hidden = Linear_(dim, dim_inner)
        self.to_gate = Linear_(dim, dim_inner)
        self.to_out = Linear_(dim_inner, dim)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.to_hidden(x)
        gate = self.to_gate(x) * self.gate_scale
        return self.to_out(F.silu(gate) * hidden)

# pure euclidean GPT

class eGPT(Module):
    def __init__(
        self,
        *,
        num_tokens: int,
        dim: int,
        depth: int,
        dim_head = 64,
        heads = 8,
        ff_expand_factor = 4.,
        ce_ignore_index = -1,
        tied_embedding = False,
        causal = True,
        add_value_residual = True,
        use_center_norm = True,
        use_lerp = True,
        tie_qk = False,
        antipodal = True,
        attn_antipodal = False,
        logit_antipodal = False,
        alpha_init: float | None = None,
        s_logit_init: float | None = None,
        s_logit_scale: float | None = None,
        alpha_attn_init: float | tuple[float, ...] | None = None,
        alpha_attn_scale: float | tuple[float, ...] | None = None,
        alpha_ff_init: float | tuple[float, ...] | None = None,
        alpha_ff_scale: float | tuple[float, ...] | None = None,
        s_attn_init: float | tuple[float, ...] | None = None,
        s_attn_scale: float | tuple[float, ...] | None = None,
        eps = 1e-6
    ):
        super().__init__()
        self.causal = causal
        self.add_value_residual = add_value_residual
        self.logit_antipodal = logit_antipodal
        self.eps = eps

        alpha_init = default(alpha_init, 1. / depth)

        self.token_embed = nn.Embedding(num_tokens, dim)
        nn.init.normal_(self.token_embed.weight, std = dim ** -0.5)

        self.rotary_embed = RotaryEmbedding(dim_head)

        self.layers = ModuleList([])

        scale_hparams = (
            alpha_attn_init,
            alpha_attn_scale,
            alpha_ff_init,
            alpha_ff_scale,
            s_attn_init,
            s_attn_scale
        )

        scale_hparams = tuple(cast_tuple(hparam, depth) for hparam in scale_hparams)

        for (
            alpha_attn_init_,
            alpha_attn_scale_,
            alpha_ff_init_,
            alpha_ff_scale_,
            s_attn_init_,
            s_attn_scale_
        ) in zip(*scale_hparams):

            attn = EuclideanAttention(
                dim,
                dim_head = dim_head,
                heads = heads,
                causal = causal,
                tie_qk = tie_qk,
                antipodal = antipodal,
                attn_antipodal = attn_antipodal,
                s_attn_init = s_attn_init_,
                s_attn_scale = s_attn_scale_,
                eps = eps
            )

            ff = EuclideanFeedForward(
                dim,
                expand_factor = ff_expand_factor,
                antipodal = antipodal,
                eps = eps
            )

            attn_with_residual = EuclideanResidual(
                attn,
                dim,
                default(alpha_attn_init_, alpha_init),
                default(alpha_attn_scale_, dim ** -0.5),
                use_center_norm = use_center_norm,
                use_lerp = use_lerp
            )

            ff_with_residual = EuclideanResidual(
                ff,
                dim,
                default(alpha_ff_init_, alpha_init),
                default(alpha_ff_scale_, dim ** -0.5),
                use_center_norm = use_center_norm,
                use_lerp = use_lerp
            )

            self.layers.append(ModuleList([attn_with_residual, ff_with_residual]))

        self.final_norm = CenterNorm(dim) if use_center_norm else nn.Identity()

        self.logit_prototypes = Parameter(torch.randn(num_tokens, dim) * (dim ** -0.5)) if not tied_embedding else None

        default_logit_init = math.sqrt(dim / 2.) if logit_antipodal else (0.5 * math.sqrt(dim))
        self.logit_scale = Scale(num_tokens, default(s_logit_init, default_logit_init), default(s_logit_scale, dim ** -0.5))

        self.ignore_index = ce_ignore_index

    def forward(
        self,
        ids: Tensor,
        mask: Tensor | None = None,
        return_loss = False
    ) -> Tensor:
        if return_loss:
            assert self.causal
            ids, labels = ids[:, :-1], ids[:, 1:]

        tokens = self.token_embed(ids)

        first_values = None

        for attn, ff in self.layers:
            tokens, values = attn(
                tokens,
                mask = mask,
                rotary_embed = self.rotary_embed,
                return_values = True,
                value_residual = first_values if self.add_value_residual else None
            )

            first_values = default(first_values, values)

            tokens = ff(tokens)

        tokens = self.final_norm(tokens)

        prototypes = default(self.logit_prototypes, self.token_embed.weight)

        logits = antipodal_l2_sim(tokens, prototypes, eps = self.eps) if self.logit_antipodal else -l2_dist_squared(tokens, prototypes)
        logits = logits * self.logit_scale().abs()

        if not return_loss:
            return logits

        return F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            labels,
            ignore_index = self.ignore_index
        )
