from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

# native apple silicon (metal / mps) fused slerp forward & backward kernels

DTYPE_TO_MSL = {
    torch.float16:  'half',
    torch.bfloat16: 'bfloat',
    torch.float32:  'float',
}

def is_mps_slerp_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def can_use_mps_slerp(
    a: Tensor,
    b: Tensor,
    t: float | Tensor,
    dim: int = -1,
    groups: int = 1
) -> bool:
    if not is_mps_slerp_available():
        return False

    if a.device.type != 'mps' or b.device.type != 'mps':
        return False

    if a.dtype not in DTYPE_TO_MSL or b.dtype != a.dtype:
        return False

    if dim != -1 and dim != a.ndim - 1:
        return False

    if a.numel() == 0 or a.shape != b.shape or (a.shape[-1] % groups) != 0:
        return False

    if torch.is_tensor(t):
        if t.device.type != 'mps':
            return False
        # kernel supports scalar t (shape () or (1,)) or per-hypersphere t (shape (groups,))
        if not (t.numel() == 1 or (t.ndim == 1 and t.shape[0] == groups)):
            return False

    return True

def build_slerp_metal_source(msl_type: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

constant float NORM_EPS = 1e-12f;

kernel void slerp_fwd(
    device const {msl_type}* a_buf   [[buffer(0)]],
    device const {msl_type}* b_buf   [[buffer(1)]],
    device const float*      t_buf   [[buffer(2)]],
    device {msl_type}*       out_buf [[buffer(3)]],
    constant ulong4&         dims    [[buffer(4)]],
    constant float4&         params  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x;
    ulong D = dims.y;
    ulong G = dims.z;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float dot_threshold = params.x;
    float eps = params.y;
    uint num_sgs = (tg_size + 31u) / 32u;

    ulong base = row * D;
    float sum_a2 = 0.0f;
    float sum_b2 = 0.0f;
    float sum_ab = 0.0f;

    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float av = (float)a_buf[base + d];
        float bv = (float)b_buf[base + d];
        sum_a2 += av * av;
        sum_b2 += bv * bv;
        sum_ab += av * bv;
    }}

    threadgroup float s_a2[8];
    threadgroup float s_b2[8];
    threadgroup float s_ab[8];

    sum_a2 = simd_sum(sum_a2);
    sum_b2 = simd_sum(sum_b2);
    sum_ab = simd_sum(sum_ab);
    if (lane == 0u) {{
        s_a2[sg] = sum_a2;
        s_b2[sg] = sum_b2;
        s_ab[sg] = sum_ab;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float t_a2 = simd_sum(lane < num_sgs ? s_a2[lane] : 0.0f);
        float t_b2 = simd_sum(lane < num_sgs ? s_b2[lane] : 0.0f);
        float t_ab = simd_sum(lane < num_sgs ? s_ab[lane] : 0.0f);
        if (lane == 0u) {{
            s_a2[0] = t_a2;
            s_b2[0] = t_b2;
            s_ab[0] = t_ab;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_a2 = s_a2[0];
    sum_b2 = s_b2[0];
    sum_ab = s_ab[0];

    float norm_a = sqrt(sum_a2);
    float norm_b = sqrt(sum_b2);
    float r_a = 1.0f / max(norm_a, NORM_EPS);
    float r_b = 1.0f / max(norm_b, NORM_EPS);

    float dot = sum_ab * (r_a * r_b);

    float t = t_buf[row % G];
    float omt = 1.0f - t;

    if (fabs(dot) > dot_threshold) {{
        float sum_u2 = 0.0f;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float ahat = (float)a_buf[base + d] * r_a;
            float bhat = (float)b_buf[base + d] * r_b;
            float u = fma(t, bhat - ahat, ahat);
            sum_u2 += u * u;
        }}
        threadgroup float s_u2[8];
        sum_u2 = simd_sum(sum_u2);
        if (lane == 0u) s_u2[sg] = sum_u2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {{
            float t_u2 = simd_sum(lane < num_sgs ? s_u2[lane] : 0.0f);
            if (lane == 0u) s_u2[0] = t_u2;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r_u = 1.0f / max(sqrt(s_u2[0]), NORM_EPS);
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float ahat = (float)a_buf[base + d] * r_a;
            float bhat = (float)b_buf[base + d] * r_b;
            float u = fma(t, bhat - ahat, ahat);
            out_buf[base + d] = ({msl_type})(u * r_u);
        }}
    }} else {{
        float safe_dot = clamp(dot, -1.0f + eps, 1.0f - eps);
        float theta = acos(safe_dot);
        float sin_theta = sin(theta);
        float wa = sin(omt * theta) / sin_theta;
        float wb = sin(t * theta) / sin_theta;
        float ca = wa * r_a;
        float cb = wb * r_b;

        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float av = (float)a_buf[base + d];
            float bv = (float)b_buf[base + d];
            out_buf[base + d] = ({msl_type})(ca * av + cb * bv);
        }}
    }}
}}

kernel void slerp_bwd(
    device const {msl_type}* grad_out_buf [[buffer(0)]],
    device const {msl_type}* a_buf        [[buffer(1)]],
    device const {msl_type}* b_buf        [[buffer(2)]],
    device const float*      t_buf        [[buffer(3)]],
    device {msl_type}*       grad_a_buf   [[buffer(4)]],
    device {msl_type}*       grad_b_buf   [[buffer(5)]],
    device float*            dt_rows_buf  [[buffer(6)]],
    constant ulong4&         dims         [[buffer(7)]],
    constant float4&         params       [[buffer(8)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {{
    ulong num_rows = dims.x;
    ulong D = dims.y;
    ulong G = dims.z;
    uint need_grad_t = (uint)dims.w;
    ulong row = (ulong)tgid;
    if (row >= num_rows) return;

    float dot_threshold = params.x;
    float eps = params.y;
    uint num_sgs = (tg_size + 31u) / 32u;

    ulong base = row * D;
    float sum_a2 = 0.0f;
    float sum_b2 = 0.0f;
    float sum_ab = 0.0f;
    float sum_ga = 0.0f;
    float sum_gb = 0.0f;

    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float gv = (float)grad_out_buf[base + d];
        float av = (float)a_buf[base + d];
        float bv = (float)b_buf[base + d];
        sum_a2 += av * av;
        sum_b2 += bv * bv;
        sum_ab += av * bv;
        sum_ga += gv * av;
        sum_gb += gv * bv;
    }}

    threadgroup float s_a2[8];
    threadgroup float s_b2[8];
    threadgroup float s_ab[8];
    threadgroup float s_ga[8];
    threadgroup float s_gb[8];

    sum_a2 = simd_sum(sum_a2);
    sum_b2 = simd_sum(sum_b2);
    sum_ab = simd_sum(sum_ab);
    sum_ga = simd_sum(sum_ga);
    sum_gb = simd_sum(sum_gb);

    if (lane == 0u) {{
        s_a2[sg] = sum_a2;
        s_b2[sg] = sum_b2;
        s_ab[sg] = sum_ab;
        s_ga[sg] = sum_ga;
        s_gb[sg] = sum_gb;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float t_a2 = simd_sum(lane < num_sgs ? s_a2[lane] : 0.0f);
        float t_b2 = simd_sum(lane < num_sgs ? s_b2[lane] : 0.0f);
        float t_ab = simd_sum(lane < num_sgs ? s_ab[lane] : 0.0f);
        float t_ga = simd_sum(lane < num_sgs ? s_ga[lane] : 0.0f);
        float t_gb = simd_sum(lane < num_sgs ? s_gb[lane] : 0.0f);
        if (lane == 0u) {{
            s_a2[0] = t_a2;
            s_b2[0] = t_b2;
            s_ab[0] = t_ab;
            s_ga[0] = t_ga;
            s_gb[0] = t_gb;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_a2 = s_a2[0];
    sum_b2 = s_b2[0];
    sum_ab = s_ab[0];
    sum_ga = s_ga[0];
    sum_gb = s_gb[0];

    float norm_a = sqrt(sum_a2);
    float norm_b = sqrt(sum_b2);
    float r_a = 1.0f / max(norm_a, NORM_EPS);
    float r_b = 1.0f / max(norm_b, NORM_EPS);

    float na2 = (norm_a * r_a) * (norm_a * r_a);
    float nb2 = (norm_b * r_b) * (norm_b * r_b);
    float dot = sum_ab * (r_a * r_b);
    float ga = sum_ga * r_a;
    float gb = sum_gb * r_b;

    float t = t_buf[row % G];
    float omt = 1.0f - t;

    // Represent grad w.r.t. unit vectors as:
    //   grad_ahat = ag * g + aa * ahat + ab * bhat
    //   grad_bhat = bg * g + ba * ahat + bb * bhat
    float ag, aa, ab;
    float bg, ba, bb;
    float dt_row = 0.0f;

    if (fabs(dot) > dot_threshold) {{
        float sum_u2 = 0.0f;
        float sum_gu = 0.0f;
        for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
            float gv = (float)grad_out_buf[base + d];
            float ahat = (float)a_buf[base + d] * r_a;
            float bhat = (float)b_buf[base + d] * r_b;
            float u = fma(t, bhat - ahat, ahat);
            sum_u2 += u * u;
            sum_gu += gv * u;
        }}
        threadgroup float s_u2[8];
        threadgroup float s_gu[8];
        sum_u2 = simd_sum(sum_u2);
        sum_gu = simd_sum(sum_gu);
        if (lane == 0u) {{
            s_u2[sg] = sum_u2;
            s_gu[sg] = sum_gu;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {{
            float t_u2 = simd_sum(lane < num_sgs ? s_u2[lane] : 0.0f);
            float t_gu = simd_sum(lane < num_sgs ? s_gu[lane] : 0.0f);
            if (lane == 0u) {{
                s_u2[0] = t_u2;
                s_gu[0] = t_gu;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float norm_u = sqrt(s_u2[0]);
        float r_u = 1.0f / max(norm_u, NORM_EPS);

        float gu_g = r_u;
        float pu = (norm_u > NORM_EPS) ? (r_u * r_u * s_gu[0]) : 0.0f;
        float gu_a = -r_u * pu * omt;
        float gu_b = -r_u * pu * t;

        ag = omt * gu_g;
        aa = omt * gu_a;
        ab = omt * gu_b;

        bg = t * gu_g;
        ba = t * gu_a;
        bb = t * gu_b;

        if (need_grad_t) {{
            float u_dot_a = omt * na2 + t * dot;
            float u_dot_b = omt * dot + t * nb2;
            dt_row = r_u * ((gb - ga) - pu * (u_dot_b - u_dot_a));
        }}
    }} else {{
        float safe_dot = clamp(dot, -1.0f + eps, 1.0f - eps);
        float theta = acos(safe_dot);
        float sin_theta = sin(theta);
        float inv_s = 1.0f / sin_theta;
        float inv_s2 = inv_s * inv_s;

        float sin_omt = sin(omt * theta);
        float cos_omt = cos(omt * theta);
        float sin_t   = sin(t * theta);
        float cos_t   = cos(t * theta);

        float wa = sin_omt * inv_s;
        float wb = sin_t * inv_s;

        float gc = (ga * (wa * safe_dot - omt * cos_omt) + gb * (wb * safe_dot - t * cos_t)) * inv_s2;

        ag = wa;
        aa = 0.0f;
        ab = gc;

        bg = wb;
        ba = gc;
        bb = 0.0f;

        if (need_grad_t) {{
            dt_row = (theta * inv_s) * (gb * cos_t - ga * cos_omt);
        }}
    }}

    if (need_grad_t && tid == 0u) {{
        dt_rows_buf[row] = dt_row;
    }}

    // Chain-rule through ahat = r_a * a and bhat = r_b * b
    float sa = (norm_a > NORM_EPS) ? (ag * ga + aa * na2 + ab * dot) : 0.0f;
    float sb = (norm_b > NORM_EPS) ? (bg * gb + ba * dot + bb * nb2) : 0.0f;

    float fa_g = r_a * ag;
    float fa_a = r_a * (aa - sa) * r_a;
    float fa_b = r_a * ab * r_b;

    float fb_g = r_b * bg;
    float fb_a = r_b * ba * r_a;
    float fb_b = r_b * (bb - sb) * r_b;

    for (ulong d = (ulong)tid; d < D; d += (ulong)tg_size) {{
        float gv = (float)grad_out_buf[base + d];
        float av = (float)a_buf[base + d];
        float bv = (float)b_buf[base + d];

        grad_a_buf[base + d] = ({msl_type})(fa_g * gv + fa_a * av + fa_b * bv);
        grad_b_buf[base + d] = ({msl_type})(fb_g * gv + fb_a * av + fb_b * bv);
    }}
}}
"""

@lru_cache(maxsize = 4)
def compile_slerp_lib(dtype: torch.dtype):
    return torch.mps.compile_shader(build_slerp_metal_source(DTYPE_TO_MSL[dtype]))

def select_tg_size(dim_per_group: int) -> int:
    if dim_per_group <= 64:
        return 64
    if dim_per_group <= 128:
        return 128
    return 256

class FusedMPSSlerp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Tensor,
        b: Tensor,
        t: Tensor,
        groups: int,
        dot_threshold: float,
        eps: float
    ) -> Tensor:
        orig_shape = a.shape
        d_group = orig_shape[-1] // groups

        a_2d, b_2d = (x.contiguous().view(-1, d_group) for x in (a, b))
        t_1d = t.float().contiguous().view(-1)
        t_is_scalar = t_1d.numel() == 1
        t_buf = t_1d.expand(groups).contiguous() if (t_is_scalar and groups > 1) else t_1d

        num_rows = a_2d.shape[0]
        g_stride = t_buf.shape[0]
        tg_size = select_tg_size(d_group)

        out_2d = torch.empty_like(a_2d)

        compile_slerp_lib(a.dtype).slerp_fwd(
            a_2d, b_2d, t_buf, out_2d,
            (num_rows, d_group, g_stride, 0),
            (float(dot_threshold), float(eps), 0.0, 0.0),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
        )

        ctx.save_for_backward(a_2d, b_2d, t_buf)
        ctx.orig_shape = orig_shape
        ctx.t_shape = t.shape
        ctx.t_dtype = t.dtype
        ctx.t_is_scalar = t_is_scalar
        ctx.dot_threshold = dot_threshold
        ctx.eps = eps

        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a_2d, b_2d, t_buf = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        num_rows, d_group = a_2d.shape
        g_stride = t_buf.shape[0]
        tg_size = select_tg_size(d_group)

        need_grad_t = ctx.needs_input_grad[2]

        grad_out_2d = grad_out.contiguous().view(-1, d_group)
        grad_a_2d = torch.empty_like(a_2d)
        grad_b_2d = torch.empty_like(b_2d)
        dt_rows = t_buf.new_empty(num_rows if need_grad_t else 1)

        compile_slerp_lib(a_2d.dtype).slerp_bwd(
            grad_out_2d, a_2d, b_2d, t_buf, grad_a_2d, grad_b_2d, dt_rows,
            (num_rows, d_group, g_stride, int(need_grad_t)),
            (float(ctx.dot_threshold), float(ctx.eps), 0.0, 0.0),
            threads = (num_rows * tg_size,),
            group_size = (tg_size,)
        )

        grad_a = grad_a_2d.view(orig_shape) if ctx.needs_input_grad[0] else None
        grad_b = grad_b_2d.view(orig_shape) if ctx.needs_input_grad[1] else None

        grad_t = None
        if need_grad_t:
            reduced = dt_rows.sum() if ctx.t_is_scalar else dt_rows.view(-1, g_stride).sum(dim = 0)
            grad_t = reduced.reshape(ctx.t_shape).to(ctx.t_dtype)

        return grad_a, grad_b, grad_t, None, None, None

def mps_slerp(
    a: Tensor,
    b: Tensor,
    t: float | Tensor,
    groups: int = 1,
    dot_threshold: float = 0.9995,
    eps: float = 1e-6
) -> Tensor:
    if not torch.is_tensor(t):
        t = torch.tensor([float(t)], device = a.device, dtype = torch.float32)

    return FusedMPSSlerp.apply(a, b, t, groups, dot_threshold, eps)
