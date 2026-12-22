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
from nGPT_pytorch.eGPT import CenterNorm, safe_sqrt
from nGPT_pytorch.mps_minkowski import (
    can_use_mps_minkowski,
    mps_minkowski,
    MODE_MINKOWSKI_SIM,
    MODE_MINKOWSKI_GEOD,
    MODE_ANTIPODAL_GEOD
)

# helpers

def inv_softplus(x: float) -> float:
    assert x > 0., f'initial curvature must be positive for softplus, got {x}'
    return x + math.log(-math.expm1(-x)) if x < 20. else float(x)

def as_sqrt(val: float | Tensor) -> float | Tensor:
    return val.sqrt() if torch.is_tensor(val) else math.sqrt(val)

def compute_dtype_for(t: Tensor) -> torch.dtype:
    return torch.float32 if t.dtype in (torch.float16, torch.bfloat16) else t.dtype

def asinh_over_x(x: Tensor) -> Tensor:
    near_zero = x.abs() < 1e-3
    safe_x = torch.where(near_zero, torch.ones_like(x), x)
    x_sq = x.square()
    taylor = 1. - x_sq / 6. + (3. / 40.) * x_sq.square()
    return torch.where(near_zero, taylor, safe_x.asinh() / safe_x)

# learnable or fixed curvature c > 0 for hyperboloid H^d_c

class Curvature(Module):
    def __init__(
        self,
        init: float = 1.,
        *,
        learned: bool = False,
        dim: int | None = None,
        eps: float = 1e-6
    ):
        super().__init__()
        assert init >= 0., f'curvature must be non-negative, got {init}'
        self.init_value = float(init)
        self.learned = learned
        self.eps = eps

        if learned:
            assert init > eps, f'learned curvature ({init}) must exceed eps ({eps})'
            shape = (dim,) if exists(dim) else ()
            self.raw_curvature = Parameter(torch.full(shape, inv_softplus(float(init) - eps)))

    def forward(self) -> float | Tensor:
        return F.softplus(self.raw_curvature) + self.eps if self.learned else self.init_value

def resolve_curvature(c: float | Tensor | Curvature) -> float | Tensor:
    return c() if isinstance(c, Curvature) else c

# minkowski / lorentz hyperboloid distance helpers
# X = (sqrt(1/c + ||x||^2), x) in H^d_c; hyp(x, y; c) = x_0 y_0 - 1/c -> 0.5 (||x||^2 + ||y||^2) as c -> 0+

def minkowski_hyp_term(x_sq: Tensor, y_sq: Tensor, c: float | Tensor) -> Tensor:
    u_x = (1. + c * x_sq).sqrt()
    u_y = (1. + c * y_sq).sqrt()
    return (x_sq + y_sq + c * x_sq * y_sq) / (1. + u_x * u_y)

def lorentz_sq_to_geodesic(dist_sq: Tensor, c: float | Tensor, eps = 1e-6) -> Tensor:
    d_l = safe_sqrt(dist_sq, eps)
    return d_l * asinh_over_x(0.5 * as_sqrt(c) * d_l)

def _minkowski_terms(x: Tensor, y: Tensor, c: float | Tensor):
    orig_dtype = x.dtype
    dtype = compute_dtype_for(x)
    x, y = x.to(dtype), y.to(dtype)
    c = c.to(dtype) if torch.is_tensor(c) else float(c)

    if y.ndim == 2:
        x_sq = reduce(x.square(), '... d -> ... 1', 'sum')
        y_sq = reduce(y.square(), 'm d -> m', 'sum')
        dot = F.linear(x, y)
    else:
        x_sq = reduce(x.square(), '... i d -> ... i 1', 'sum')
        y_sq = reduce(y.square(), '... j d -> ... 1 j', 'sum')
        dot = einsum(x, y, '... i d, ... j d -> ... i j')

    return minkowski_hyp_term(x_sq, y_sq, c), dot, orig_dtype, c

def minkowski_sim(x: Tensor, y: Tensor, curvature: float | Tensor = 1., *, use_mps_kernel = True) -> Tensor:
    if use_mps_kernel and can_use_mps_minkowski(x, y, curvature):
        return mps_minkowski(x, y, curvature, MODE_MINKOWSKI_SIM)

    hyp, dot, orig_dtype, _ = _minkowski_terms(x, y, curvature)
    return (dot - hyp).to(orig_dtype)

def minkowski_geodesic_dist(x: Tensor, y: Tensor, curvature: float | Tensor = 1., eps = 1e-6, *, use_mps_kernel = True) -> Tensor:
    if use_mps_kernel and can_use_mps_minkowski(x, y, curvature):
        return mps_minkowski(x, y, curvature, MODE_MINKOWSKI_GEOD, eps = eps)

    hyp, dot, orig_dtype, c = _minkowski_terms(x, y, curvature)
    return lorentz_sq_to_geodesic(2. * (hyp - dot), c, eps).to(orig_dtype)

def antipodal_minkowski_sim(x: Tensor, y: Tensor, curvature: float | Tensor = 1., eps = 1e-6, *, use_mps_kernel = True) -> Tensor:
    if use_mps_kernel and can_use_mps_minkowski(x, y, curvature):
        return mps_minkowski(x, y, curvature, MODE_ANTIPODAL_GEOD, eps = eps)

    hyp, dot, orig_dtype, c = _minkowski_terms(x, y, curvature)
    two_hyp, two_dot = 2. * hyp, 2. * dot
    d_plus = lorentz_sq_to_geodesic(two_hyp + two_dot, c, eps)
    d_minus = lorentz_sq_to_geodesic(two_hyp - two_dot, c, eps)
    return (d_plus - d_minus).to(orig_dtype)

# hyperbolic geodesic interpolation (hlerp) & lorentzian interpolation (lorentz_lerp)

def _hlerp_weight(s: float | Tensor, phi: Tensor, phi_sq_small: Tensor, is_small: Tensor) -> Tensor:
    s_sq = s * s
    w_small = s * (1. + ((s_sq - 1.) / 6.) * phi_sq_small + ((3. * s_sq * s_sq - 10. * s_sq + 7.) / 360.) * phi_sq_small.square())
    w_large = (torch.exp((s - 1.) * phi) - torch.exp(-(s + 1.) * phi)) / (-torch.expm1(-2. * phi))
    return torch.where(is_small, w_small, w_large)

def _prep_interp(a: Tensor, b: Tensor, t: float | Tensor, curvature: float | Tensor, dim: int, groups: int):
    orig_dtype = a.dtype
    dtype = compute_dtype_for(a)

    if groups > 1:
        assert dim == -1, 'grouped hyperbolic interpolation only supports dim = -1'
        a, b = (rearrange(x, '... (g d) -> ... g d', g = groups) for x in (a, b))

        if torch.is_tensor(t) and t.ndim == 1:
            if t.shape[0] == groups:
                t = rearrange(t, 'g -> g 1')
            elif t.shape[0] == groups * a.shape[-1]:
                t = rearrange(t, '(g d) -> g d', g = groups)

    a, b = a.to(dtype), b.to(dtype)
    t = t.to(dtype) if torch.is_tensor(t) else float(t)
    c = curvature.to(dtype) if torch.is_tensor(curvature) else float(curvature)
    return a, b, t, c, orig_dtype

def _lorentz_dist_sq(a: Tensor, b: Tensor, c: float | Tensor, dim: int) -> Tensor:
    a_sq = a.square().sum(dim = dim, keepdim = True)
    b_sq = b.square().sum(dim = dim, keepdim = True)
    dot = (a * b).sum(dim = dim, keepdim = True)
    return (2. * (minkowski_hyp_term(a_sq, b_sq, c) - dot)).clamp(min = 0.)

def hlerp(
    a: Tensor,
    b: Tensor,
    t: float | Tensor,
    curvature: float | Tensor = 1.,
    dim = -1,
    groups = 1
) -> Tensor:
    a, b, t, c, orig_dtype = _prep_interp(a, b, t, curvature, dim, groups)
    is_flat = not torch.is_tensor(c) and c == 0.

    if is_flat:
        out = a.lerp(b, t)
    else:
        u = c * _lorentz_dist_sq(a, b, c, dim)
        is_small = u < 1e-5

        safe_u = torch.where(is_small, torch.ones_like(u), u)
        phi = 2. * (0.5 * safe_u.sqrt()).asinh()
        phi_sq_small = u * (1. - u / 12. + u.square() / 90.)

        out = _hlerp_weight(1. - t, phi, phi_sq_small, is_small) * a + _hlerp_weight(t, phi, phi_sq_small, is_small) * b

    if groups > 1:
        out = rearrange(out, '... g d -> ... (g d)')

    return out.to(orig_dtype)

def lorentz_lerp(
    a: Tensor,
    b: Tensor,
    t: float | Tensor,
    curvature: float | Tensor = 1.,
    dim = -1,
    groups = 1
) -> Tensor:
    a, b, t, c, orig_dtype = _prep_interp(a, b, t, curvature, dim, groups)
    out = a.lerp(b, t)

    is_flat = not torch.is_tensor(c) and c == 0.
    if not is_flat:
        d_sq = _lorentz_dist_sq(a, b, c, dim)
        t_prod = t * (1. - t)
        t_prod = t_prod.clamp(min = 0.) if torch.is_tensor(t_prod) else max(t_prod, 0.)
        out = out / (1. + c * t_prod * d_sq).sqrt()

    if groups > 1:
        out = rearrange(out, '... g d -> ... (g d)')

    return out.to(orig_dtype)

# minkowski linear

class MinkowskiLinear(Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        *,
        curvature: float | Curvature = 1.,
        antipodal = True,
        bias = True,
        eps = 1e-6
    ):
        super().__init__()
        self.curvature = curvature
        self.antipodal = antipodal
        self.eps = eps
        self.base_out_scale = math.sqrt(dim / ((2. if antipodal else 1.) * dim_out))

        self.weight = Parameter(torch.randn(dim_out, dim) * (dim ** -0.5))
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        c = resolve_curvature(self.curvature)

        if self.antipodal:
            out = antipodal_minkowski_sim(x, self.weight, c, eps = self.eps)
        else:
            out = -minkowski_geodesic_dist(x, self.weight, c, eps = self.eps)
            out = out - out.mean(dim = -1, keepdim = True)

        out = out * (self.base_out_scale * as_sqrt(1. + 0.5 * c))

        if exists(self.bias):
            out = out + self.bias

        return out

# hyperbolic residual (lorentzian interpolation or geodesic hlerp)

class HyperbolicResidual(Module):
    def __init__(
        self,
        fn: Module,
        dim: int,
        init: float,
        scale: float | None = None,
        curvature: float | Curvature = 1.,
        use_center_norm = True,
        use_hlerp = False,
        groups = 1
    ):
        super().__init__()
        self.norm = CenterNorm(dim) if use_center_norm else nn.Identity()
        self.fn = fn
        self.curvature = curvature
        self.use_hlerp = use_hlerp
        self.groups = groups

        scale_dim = groups if use_hlerp else dim
        self.branch_scale = Scale(scale_dim, init, default(scale, dim ** -0.5))

    def forward(self, x: Tensor, **kwargs):
        out = self.fn(self.norm(x), **kwargs)

        tuple_output = isinstance(out, tuple)
        if tuple_output:
            out, *rest = out

        interp_fn = hlerp if self.use_hlerp else lorentz_lerp
        out = interp_fn(x, out, self.branch_scale(), resolve_curvature(self.curvature), groups = self.groups)

        return (out, *rest) if tuple_output else out

# hyperbolic minkowski self-attention

class HyperbolicAttention(Module):
    def __init__(
        self,
        dim: int,
        *,
        dim_head = 64,
        heads = 8,
        causal = True,
        tie_qk = False,
        curvature: float | Curvature = 1.,
        attn_curvature: float | Curvature | None = None,
        antipodal = True,
        attn_antipodal = True,
        s_attn_init: float | None = None,
        s_attn_scale: float | None = None,
        eps = 1e-6
    ):
        super().__init__()
        self.causal = causal
        self.tie_qk = tie_qk
        self.attn_antipodal = attn_antipodal
        self.head_radius_scale = math.sqrt(heads)
        self.eps = eps

        self.attn_curvature = default(attn_curvature, curvature)
        c_init = self.attn_curvature.init_value if isinstance(self.attn_curvature, Curvature) else float(self.attn_curvature)

        dim_inner = dim_head * heads
        Linear_ = partial(MinkowskiLinear, curvature = curvature, antipodal = antipodal, eps = eps)

        self.to_q = Linear_(dim, dim_inner)
        self.to_k = self.to_q if tie_qk else Linear_(dim, dim_inner)
        self.to_v = Linear_(dim, dim_inner)

        default_attn_init = math.sqrt((1. + 0.5 * c_init) * dim_head / 2.) if attn_antipodal else math.sqrt(dim_head)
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

        q, k, v = (self.split_heads(t) * self.head_radius_scale for t in (q, k, v))

        c = resolve_curvature(self.attn_curvature)
        c_4d = rearrange(c, 'h -> 1 h 1 1') if (torch.is_tensor(c) and c.ndim == 1) else c

        if exists(value_residual):
            v = lorentz_lerp(v, value_residual, 0.5, c_4d)

        # rotary rotations in SO(d_h) are exact Lorentz isometries

        if exists(rotary_embed):
            q = rotary_embed.rotate_queries_or_keys(q)
            k = rotary_embed.rotate_queries_or_keys(k)

        sim = antipodal_minkowski_sim(q, k, c_4d, eps = self.eps) if self.attn_antipodal else minkowski_sim(q, k, c_4d)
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

        out = self.merge_heads(out) / self.head_radius_scale
        out = self.to_out(out)

        if exists(mask) and row_all_masked_out.any():
            out = out.masked_fill(rearrange(row_all_masked_out, 'b -> b 1 1'), 0.)

        return (out, v) if return_values else out

# hyperbolic feedforward

class HyperbolicFeedForward(Module):
    def __init__(
        self,
        dim: int,
        *,
        expand_factor = 4.,
        curvature: float | Curvature = 1.,
        antipodal = True,
        eps = 1e-6
    ):
        super().__init__()
        dim_inner = int(dim * expand_factor * 2 / 3)
        self.gate_scale = math.sqrt(dim_inner)

        Linear_ = partial(MinkowskiLinear, curvature = curvature, antipodal = antipodal, eps = eps)

        self.to_hidden = Linear_(dim, dim_inner)
        self.to_gate = Linear_(dim, dim_inner)
        self.to_out = Linear_(dim_inner, dim)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.to_hidden(x)
        gate = self.to_gate(x) * self.gate_scale
        return self.to_out(F.silu(gate) * hidden)

# pure hyperbolic Minkowski GPT

class hGPT(Module):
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
        curvature = 0.2,
        learned_curvature = True,
        use_center_norm = True,
        use_hlerp = False,
        num_hyperboloids = 1,
        tie_qk = False,
        antipodal = True,
        attn_antipodal = True,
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

        scale_hparams = tuple(cast_tuple(h, depth) for h in (
            alpha_attn_init,
            alpha_attn_scale,
            alpha_ff_init,
            alpha_ff_scale,
            s_attn_init,
            s_attn_scale
        ))

        for (
            alpha_attn_init_,
            alpha_attn_scale_,
            alpha_ff_init_,
            alpha_ff_scale_,
            s_attn_init_,
            s_attn_scale_
        ) in zip(*scale_hparams):

            layer_curv = Curvature(curvature, learned = learned_curvature)
            attn_curv = Curvature(curvature, learned = learned_curvature, dim = heads if learned_curvature else None)

            attn = HyperbolicAttention(
                dim,
                dim_head = dim_head,
                heads = heads,
                causal = causal,
                tie_qk = tie_qk,
                curvature = layer_curv,
                attn_curvature = attn_curv,
                antipodal = antipodal,
                attn_antipodal = attn_antipodal,
                s_attn_init = s_attn_init_,
                s_attn_scale = s_attn_scale_,
                eps = eps
            )

            ff = HyperbolicFeedForward(
                dim,
                expand_factor = ff_expand_factor,
                curvature = layer_curv,
                antipodal = antipodal,
                eps = eps
            )

            Residual_ = partial(
                HyperbolicResidual,
                curvature = layer_curv,
                use_center_norm = use_center_norm,
                use_hlerp = use_hlerp,
                groups = num_hyperboloids
            )

            self.layers.append(ModuleList([
                Residual_(attn, dim, default(alpha_attn_init_, alpha_init), default(alpha_attn_scale_, dim ** -0.5)),
                Residual_(ff, dim, default(alpha_ff_init_, alpha_init), default(alpha_ff_scale_, dim ** -0.5))
            ]))

        self.final_norm = CenterNorm(dim) if use_center_norm else nn.Identity()

        self.logit_curvature = Curvature(curvature, learned = learned_curvature)
        self.logit_prototypes = Parameter(torch.randn(num_tokens, dim) * (dim ** -0.5)) if not tied_embedding else None

        default_logit_init = math.sqrt((1. + 0.5 * curvature) * dim / 2.) if logit_antipodal else math.sqrt(dim)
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
        c = self.logit_curvature()

        logits = antipodal_minkowski_sim(tokens, prototypes, c, eps = self.eps) if self.logit_antipodal else minkowski_sim(tokens, prototypes, c)
        logits = logits * self.logit_scale().abs()

        if not return_loss:
            return logits

        return F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            labels,
            ignore_index = self.ignore_index
        )
