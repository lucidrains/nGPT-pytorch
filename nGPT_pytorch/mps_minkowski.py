from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor
from einops import rearrange, reduce, einsum

from nGPT_pytorch.nGPT import exists

# native apple silicon (metal / mps) fused Minkowski / Lorentz distance kernels

MODE_MINKOWSKI_SIM  = 0
MODE_MINKOWSKI_GEOD = 1
MODE_ANTIPODAL_GEOD = 2

MPS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

def is_mps_minkowski_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def can_use_mps_minkowski(x: Tensor, y: Tensor, c: float | Tensor) -> bool:
    return (
        is_mps_minkowski_available()
        and x.device.type == 'mps'
        and y.device.type == 'mps'
        and x.dtype in MPS_DTYPES
        and y.dtype == x.dtype
        and x.numel() > 0
        and y.numel() > 0
        and (not torch.is_tensor(c) or c.device.type == 'mps')
    )

MPS_MINKOWSKI_SOURCE = """
#include <metal_stdlib>
using namespace metal;

#define MODE_MINKOWSKI_SIM  0u
#define MODE_MINKOWSKI_GEOD 1u
#define MODE_ANTIPODAL_GEOD 2u

inline float asinh_over_x_f(float z) {
    if (z < 1e-3f) {
        float z2 = z * z;
        return 1.0f - z2 * (1.0f / 6.0f) + (z2 * z2) * (3.0f / 40.0f);
    }
    return asinh(z) / z;
}

inline float geod_dd_dc_f(float d_l, float c) {
    float z = 0.5f * sqrt(c) * d_l;
    float psi;
    if (z < 0.1f) {
        float z2 = z * z;
        psi = -1.0f / 3.0f + 0.3f * z2 - (15.0f / 56.0f) * (z2 * z2);
    } else {
        psi = (rsqrt(1.0f + z * z) - asinh(z) / z) / (z * z);
    }
    return (0.125f * d_l * d_l * d_l) * psi;
}

inline float geod_from_sq_f(float raw_sq, float c, float eps) {
    float d_l = sqrt(max(raw_sq, 0.0f) + eps);
    return d_l * asinh_over_x_f(0.5f * sqrt(c) * d_l);
}

inline float geod_slope_f(float raw_sq, float d_l, float c) {
    return (raw_sq > 0.0f) ? (rsqrt(1.0f + 0.25f * c * d_l * d_l) / d_l) : 0.0f;
}

inline float minkowski_hyp_f(float x_sq, float y_sq, float u_x, float u_y, float c) {
    return (x_sq + y_sq + c * x_sq * y_sq) / (1.0f + u_x * u_y);
}

inline float minkowski_dhyp_dc_f(float x_sq, float y_sq, float u_x, float u_y) {
    float diff = x_sq - y_sq;
    float sum_u = u_x + u_y;
    return -(diff * diff) / (2.0f * u_x * u_y * sum_u * sum_u);
}

kernel void minkowski_fwd(
    device const float* dot_buf  [[buffer(0)]],
    device const float* x_sq_buf [[buffer(1)]],
    device const float* y_sq_buf [[buffer(2)]],
    device const float* u_x_buf  [[buffer(3)]],
    device const float* u_y_buf  [[buffer(4)]],
    device const float* c_buf    [[buffer(5)]],
    device float*       out_buf  [[buffer(6)]],
    constant ulong4&    dims     [[buffer(7)]],
    constant float4&    params   [[buffer(8)]],
    uint gid                     [[thread_position_in_grid]]
) {
    ulong B = dims.x, M = dims.y, N = dims.z, mode = dims.w;
    ulong idx = (ulong)gid;
    if (idx >= B * M * N) return;

    ulong mn = M * N;
    ulong b = idx / mn;
    ulong rem = idx - b * mn;
    ulong i = rem / N;
    ulong j = rem - i * N;

    float dot = dot_buf[idx];
    float x_sq = x_sq_buf[b * M + i], y_sq = y_sq_buf[b * N + j];
    float u_x = u_x_buf[b * M + i],   u_y = u_y_buf[b * N + j];
    float eps = params.x;
    float c = (params.w > 0.5f) ? c_buf[b] : params.z;
    float hyp = minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);

    float out;
    if (mode == MODE_MINKOWSKI_SIM) {
        out = dot - hyp;
    } else if (mode == MODE_MINKOWSKI_GEOD) {
        out = geod_from_sq_f(2.0f * (hyp - dot), c, eps);
    } else {
        float two_hyp = 2.0f * hyp, two_dot = 2.0f * dot;
        out = geod_from_sq_f(two_hyp + two_dot, c, eps) - geod_from_sq_f(two_hyp - two_dot, c, eps);
    }

    out_buf[idx] = out;
}

kernel void minkowski_bwd(
    device const float* grad_out_buf [[buffer(0)]],
    device const float* dot_buf      [[buffer(1)]],
    device const float* x_sq_buf     [[buffer(2)]],
    device const float* y_sq_buf     [[buffer(3)]],
    device const float* u_x_buf      [[buffer(4)]],
    device const float* u_y_buf      [[buffer(5)]],
    device const float* c_buf        [[buffer(6)]],
    device float*       grad_dot_buf [[buffer(7)]],
    device float*       grad_hyp_buf [[buffer(8)]],
    device float*       grad_c_buf   [[buffer(9)]],
    constant ulong4&    dims         [[buffer(10)]],
    constant float4&    params       [[buffer(11)]],
    uint gid                         [[thread_position_in_grid]]
) {
    ulong B = dims.x, M = dims.y, N = dims.z, mode = dims.w;
    ulong idx = (ulong)gid;
    if (idx >= B * M * N) return;

    ulong mn = M * N;
    ulong b = idx / mn;
    ulong rem = idx - b * mn;
    ulong i = rem / N;
    ulong j = rem - i * N;

    float g = grad_out_buf[idx];
    float dot = dot_buf[idx];
    float x_sq = x_sq_buf[b * M + i], y_sq = y_sq_buf[b * N + j];
    float u_x = u_x_buf[b * M + i],   u_y = u_y_buf[b * N + j];
    float eps = params.x;
    bool need_c = params.y > 0.5f;
    float c = (params.w > 0.5f) ? c_buf[b] : params.z;
    float hyp = minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);

    float g_dot = 0.0f, g_hyp = 0.0f, g_c_direct = 0.0f;

    if (mode == MODE_MINKOWSKI_SIM) {
        g_dot = g;
        g_hyp = -g;
    } else if (mode == MODE_MINKOWSKI_GEOD) {
        float raw = 2.0f * (hyp - dot);
        float d_l = sqrt(max(raw, 0.0f) + eps);
        float s = g * geod_slope_f(raw, d_l, c);
        g_dot = -s;
        g_hyp = s;
        if (need_c) g_c_direct = g * geod_dd_dc_f(d_l, c);
    } else {
        float two_hyp = 2.0f * hyp, two_dot = 2.0f * dot;
        float raw_p = two_hyp + two_dot, raw_m = two_hyp - two_dot;
        float dp = sqrt(max(raw_p, 0.0f) + eps);
        float dm = sqrt(max(raw_m, 0.0f) + eps);
        float sp = geod_slope_f(raw_p, dp, c);
        float sm = geod_slope_f(raw_m, dm, c);
        g_dot = g * (sp + sm);
        g_hyp = g * (sp - sm);
        if (need_c) g_c_direct = g * (geod_dd_dc_f(dp, c) - geod_dd_dc_f(dm, c));
    }

    grad_dot_buf[idx] = g_dot;
    grad_hyp_buf[idx] = g_hyp;

    if (need_c) {
        grad_c_buf[idx] = g_hyp * minkowski_dhyp_dc_f(x_sq, y_sq, u_x, u_y) + g_c_direct;
    }
}
"""

@lru_cache(maxsize = 1)
def _compile_minkowski_lib():
    return torch.mps.compile_shader(MPS_MINKOWSKI_SOURCE)

@lru_cache(maxsize = 1)
def _dummy_f32_mps() -> Tensor:
    return torch.empty(1, dtype = torch.float32, device = 'mps')

def _batched_mm(a: Tensor, b: Tensor) -> Tensor:
    if a.shape[0] == 1:
        return rearrange(torch.mm(a[0], b[0]), 'm n -> 1 m n')
    return torch.bmm(a, b)

class _MpsMinkowskiFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, y: Tensor, curv: Tensor | None, curv_scalar: float, mode: int, eps: float):
        orig_dtype = x.dtype
        x_f, y_f = x.float().contiguous(), y.float().contiguous()

        dot = _batched_mm(x_f, y_f.mT).contiguous()
        b, m, n = dot.shape

        x_sq = reduce(x_f.square(), 'b m d -> b m', 'sum').contiguous()
        y_sq = reduce(y_f.square(), 'b n d -> b n', 'sum').contiguous()

        c_is_tensor = exists(curv)
        c_buf = curv.float().contiguous() if c_is_tensor else _dummy_f32_mps()
        c_val = 0. if c_is_tensor else curv_scalar
        c_mul = rearrange(c_buf, 'b -> b 1') if c_is_tensor else c_val

        u_x = (1. + c_mul * x_sq).sqrt().contiguous()
        u_y = (1. + c_mul * y_sq).sqrt().contiguous()

        out = torch.empty_like(dot)
        total = b * m * n
        _compile_minkowski_lib().minkowski_fwd(
            dot, x_sq, y_sq, u_x, u_y, c_buf, out,
            (b, m, n, mode),
            (eps, 0., c_val, 1. if c_is_tensor else 0.),
            threads = (total,),
            group_size = (min(256, total),)
        )

        ctx.mode = mode
        ctx.eps = eps
        ctx.c_is_tensor = c_is_tensor
        ctx.curv_scalar = c_val
        ctx.curv_dtype = curv.dtype if c_is_tensor else torch.float32
        ctx.save_for_backward(x_f, y_f, dot, x_sq, y_sq, u_x, u_y, c_buf)
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_f, y_f, dot, x_sq, y_sq, u_x, u_y, c_buf = ctx.saved_tensors
        need_x, need_y, need_c_in = ctx.needs_input_grad[:3]
        need_c = ctx.c_is_tensor and need_c_in

        b, m, n = dot.shape
        total = b * m * n

        grad_dot = torch.empty_like(dot)
        grad_hyp = torch.empty_like(dot)
        grad_c_elem = torch.empty_like(dot) if need_c else _dummy_f32_mps()

        _compile_minkowski_lib().minkowski_bwd(
            grad_out.float().contiguous(), dot, x_sq, y_sq, u_x, u_y, c_buf,
            grad_dot, grad_hyp, grad_c_elem,
            (b, m, n, ctx.mode),
            (ctx.eps, 1. if need_c else 0., ctx.curv_scalar, 1. if ctx.c_is_tensor else 0.),
            threads = (total,),
            group_size = (min(256, total),)
        )

        grad_x = grad_y = grad_c = None

        if need_x:
            coeff_x = einsum(grad_hyp, u_y, 'b m n, b n -> b m') / u_x
            grad_x = (_batched_mm(grad_dot, y_f) + rearrange(coeff_x, 'b m -> b m 1') * x_f).to(grad_out.dtype)

        if need_y:
            coeff_y = einsum(grad_hyp, u_x, 'b m n, b m -> b n') / u_y
            grad_y = (_batched_mm(grad_dot.mT, x_f) + rearrange(coeff_y, 'b n -> b n 1') * y_f).to(grad_out.dtype)

        if need_c:
            grad_c = reduce(grad_c_elem, 'b m n -> b', 'sum').to(ctx.curv_dtype)

        return grad_x, grad_y, grad_c, None, None, None

def _broadcast_curv(c: float | Tensor, prefix: tuple[int, ...], batch: int) -> tuple[Tensor | None, float]:
    if not torch.is_tensor(c):
        return None, float(c)

    if c.numel() == 1:
        return c.reshape(1).expand(batch), 0.

    if len(prefix) >= 2 and c.numel() == prefix[-1]:
        return c.reshape(1, prefix[-1]).expand(batch // prefix[-1], -1).reshape(batch), 0.

    return c.reshape(batch), 0.

def mps_minkowski(x: Tensor, y: Tensor, c: float | Tensor, mode: int, eps: float = 1e-6) -> Tensor:
    if y.ndim == 2:
        prefix, batch = (), 1
        x_3d = x.reshape(1, -1, x.shape[-1])
        y_3d = rearrange(y, 'n d -> 1 n d')
        out_shape = (*x.shape[:-1], y.shape[0])
    else:
        prefix = x.shape[:-2]
        batch = math.prod(prefix)
        i, d = x.shape[-2:]
        j = y.shape[-2]
        x_3d = x.reshape(batch, i, d)
        y_3d = y.expand(*prefix, j, d).reshape(batch, j, d)
        out_shape = (*prefix, i, j)

    curv, curv_scalar = _broadcast_curv(c, prefix, batch)
    out = _MpsMinkowskiFn.apply(x_3d, y_3d, curv, curv_scalar, mode, float(eps))
    return out.reshape(out_shape)
