import math
import pytest
import torch
from torch.autograd import gradcheck

from nGPT_pytorch import (
    l2norm,
    slerp,
    nGPT,
    nTransformer,
    l2_dist_squared,
    antipodal_l2_sim,
    CenterNorm,
    EuclideanLinear,
    EuclideanAttention,
    eGPT,
    minkowski_sim,
    minkowski_geodesic_dist,
    antipodal_minkowski_sim,
    hlerp,
    lorentz_lerp,
    MinkowskiLinear,
    HyperbolicAttention,
    hGPT
)
from nGPT_pytorch.eGPT import pairwise_l2_dist_squared, pairwise_antipodal_l2_sim
from nGPT_pytorch.evo import cross_over_ngpt

param = pytest.mark.parametrize

# slerp

def test_slerp_geodesic_properties():
    torch.manual_seed(0)
    a = l2norm(torch.randn(4, 16, 64))
    b = l2norm(torch.randn(4, 16, 64))

    assert torch.allclose(slerp(a, b, 0.0), a, atol = 1e-5)
    assert torch.allclose(slerp(a, b, 1.0), b, atol = 1e-5)

    theta = (a * b).sum(dim = -1).clamp(-1., 1.).acos()
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        mid = slerp(a, b, t)
        assert torch.allclose(mid.norm(dim = -1), torch.ones(4, 16), atol = 1e-5)

        angle_from_a = (mid * a).sum(dim = -1).clamp(-1., 1.).acos()
        assert torch.allclose(angle_from_a, t * theta, atol = 1e-4)

    for t in (-0.3, 1.4):
        ext = slerp(a, b, t)
        assert torch.allclose(ext.norm(dim = -1), torch.ones(4, 16), atol = 1e-5)

def test_slerp_collinear_and_antipodal_gradients():
    a = l2norm(torch.randn(2, 8, 32)).requires_grad_(True)
    b = a.detach().clone().requires_grad_(True)
    t = torch.tensor([0.3], requires_grad = True)

    out = slerp(a, b, t)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.norm(dim = -1), torch.ones(2, 8), atol = 1e-5)
    out.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (a, b, t))

    a2 = l2norm(torch.randn(2, 8, 32)).requires_grad_(True)
    b2 = (-a2.detach()).requires_grad_(True)
    t2 = torch.tensor([0.5], requires_grad = True)

    out2 = slerp(a2, b2, t2)
    assert torch.isfinite(out2).all()
    out2.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (a2, b2, t2))

def test_slerp_gradcheck_float64():
    torch.manual_seed(42)
    a = l2norm(torch.randn(2, 4, 8, dtype = torch.float64)).requires_grad_(True)
    b = l2norm(torch.randn(2, 4, 8, dtype = torch.float64)).requires_grad_(True)
    t = torch.tensor([0.35], dtype = torch.float64, requires_grad = True)

    assert gradcheck(slerp, (a, b, t), eps = 1e-6, atol = 1e-4)

def test_slerp_grouped_hyperspheres_and_dtypes():
    torch.manual_seed(1)
    groups = 4
    a = l2norm(torch.randn(2, 8, 64), groups = groups)
    b = l2norm(torch.randn(2, 8, 64), groups = groups)
    t = torch.tensor([0.1, 0.3, 0.6, 0.9], requires_grad = True)

    out = slerp(a, b, t, groups = groups)
    for chunk in out.chunk(groups, dim = -1):
        assert torch.allclose(chunk.norm(dim = -1), torch.ones(2, 8), atol = 1e-5)

    out.sum().backward()
    assert torch.isfinite(t.grad).all()

    for dtype in (torch.float16, torch.bfloat16):
        af = a.to(dtype).detach().requires_grad_(True)
        bf = b.to(dtype).detach().requires_grad_(True)
        tf = torch.tensor([0.25], dtype = dtype, requires_grad = True)
        y = slerp(af, bf, tf)
        assert y.dtype == dtype and torch.isfinite(y).all()
        y.sum().backward()
        assert torch.isfinite(af.grad).all()

# nGPT slerp

@param('use_slerp', (False, True))
@param('num_hyperspheres', (1, 2))
def test_ngpt_slerp_and_hypersphere_invariance(use_slerp, num_hyperspheres):
    torch.manual_seed(0)
    model = nGPT(
        num_tokens = 64,
        dim = 64,
        depth = 4,
        dim_head = 16,
        heads = 4,
        num_hyperspheres = num_hyperspheres,
        use_slerp = use_slerp,
        tied_embedding = True
    )

    assert model.use_slerp == use_slerp

    norms = []
    def hook(_, __, output):
        t = output[0] if isinstance(output, tuple) else output
        for chunk in t.chunk(num_hyperspheres, dim = -1):
            norms.append(chunk.norm(dim = -1))

    handles = [
        res.register_forward_hook(hook)
        for attn_res, ff_res in model.layers
        for res in (attn_res, ff_res)
    ]

    x = torch.randint(0, 64, (2, 32))
    loss = model(x, return_loss = True)
    loss.backward()

    for h in handles:
        h.remove()

    assert torch.isfinite(loss)
    for n in norms:
        assert torch.allclose(n, torch.ones_like(n), atol = 1e-4)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'bad grad for {name}'

def test_ngpt_default_slerp_is_off():
    model = nGPT(num_tokens = 32, dim = 32, depth = 2, dim_head = 16, heads = 2)
    assert model.use_slerp is False
    for attn_res, ff_res in model.layers:
        assert attn_res.use_slerp is False and ff_res.use_slerp is False
        assert attn_res.branch_scale.scale.shape == (32,)

def test_ngpt_slerp_scalar_branch_scale_and_evo():
    m1 = nGPT(num_tokens = 32, dim = 32, depth = 2, dim_head = 16, heads = 2, use_slerp = True)
    m2 = nGPT(num_tokens = 32, dim = 32, depth = 2, dim_head = 16, heads = 2, use_slerp = True)

    for attn_res, _ in m1.layers:
        assert attn_res.use_slerp is True and attn_res.branch_scale.scale.shape == (1,)

    child = cross_over_ngpt(m1, m2)
    x = torch.randint(0, 32, (2, 16))
    assert child(x).shape == (2, 16, 32)

def test_ntransformer_slerp():
    model = nTransformer(dim = 64, depth = 3, dim_head = 16, heads = 4, use_slerp = True)
    x = torch.randn(2, 16, 64)
    out = model(x, norm_input = True)
    assert out.shape == x.shape
    assert torch.allclose(out.norm(dim = -1), torch.ones(2, 16), atol = 1e-4)
    out.sum().backward()

# eGPT

def test_euclidean_distance_helpers_match_cdist():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 32)
    w = torch.randn(24, 32)

    assert torch.allclose(l2_dist_squared(x, w), torch.cdist(x, w).square(), atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(antipodal_l2_sim(x, w), torch.cdist(x, -w) - torch.cdist(x, w), atol = 1e-4, rtol = 1e-4)

    q = torch.randn(2, 4, 12, 16)
    k = torch.randn(2, 4, 12, 16)

    assert torch.allclose(pairwise_l2_dist_squared(q, k), torch.cdist(q, k).square(), atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(pairwise_antipodal_l2_sim(q, k), torch.cdist(q, -k) - torch.cdist(q, k), atol = 1e-4, rtol = 1e-4)

def test_center_norm_is_purely_euclidean():
    cn = CenterNorm(32)
    x = torch.randn(2, 8, 32) + 5.0
    y = cn(x)

    assert torch.allclose(y.mean(dim = -1), torch.zeros(2, 8), atol = 1e-5)
    assert torch.allclose(cn(2.0 * x), 2.0 * y, atol = 1e-5)

def test_euclidean_linear_exact_and_zero_distance_grad():
    x = torch.randn(2, 8, 16, requires_grad = True)

    lin_anti = EuclideanLinear(16, 24, bias = False)
    assert lin_anti.antipodal is True
    exp_anti = (torch.cdist(x, -lin_anti.weight) - torch.cdist(x, lin_anti.weight)) * math.sqrt(16 / (2. * 24))
    assert torch.allclose(lin_anti(x), exp_anti, atol = 1e-4)

    lin = EuclideanLinear(16, 24, antipodal = False, bias = False)
    exp = -torch.cdist(x, lin.weight)
    exp = (exp - exp.mean(dim = -1, keepdim = True)) * math.sqrt(16 / 24)
    assert torch.allclose(lin(x), exp, atol = 1e-4)

    # exact coincidence x == w must produce finite gradients
    x_exact = lin.weight[:4].detach().clone().requires_grad_(True)
    lin(x_exact).sum().backward()
    assert torch.isfinite(x_exact.grad).all() and torch.isfinite(lin.weight.grad).all()

def test_ngpt_causal_with_mask():
    torch.manual_seed(0)
    model = nGPT(num_tokens = 64, dim = 64, depth = 2, dim_head = 16, heads = 4)

    ids = torch.randint(0, 64, (2, 16))
    mask = torch.ones(2, 16, dtype = torch.bool)
    mask[1, 10:] = False

    logits = model(ids, mask = mask)
    assert logits.shape == (2, 16, 64)

    # masked out tokens must not influence the unmasked rows

    changed_ids = ids.clone()
    changed_ids[1, 10:] = torch.randint(0, 64, (6,))

    changed_logits = model(changed_ids, mask = mask)
    assert torch.allclose(logits[1, :10], changed_logits[1, :10], atol = 1e-5)

    # mask is shifted along with the ids when training

    loss = model(ids, mask = mask, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

def test_ntransformer_causal_with_mask():
    torch.manual_seed(0)
    model = nTransformer(dim = 64, depth = 2, dim_head = 16, heads = 4)

    tokens = l2norm(torch.randn(2, 16, 64))
    mask = torch.ones(2, 16, dtype = torch.bool)
    mask[1, 10:] = False

    out = model(tokens, mask = mask)
    assert out.shape == (2, 16, 64)

    changed_tokens = tokens.clone()
    changed_tokens[1, 10:] = l2norm(torch.randn(6, 64))

    changed_out = model(changed_tokens, mask = mask)
    assert torch.allclose(out[1, :10], changed_out[1, :10], atol = 1e-5)

def test_euclidean_attention_causality_and_tie_qk():
    torch.manual_seed(0)
    attn = EuclideanAttention(32, dim_head = 16, heads = 2, causal = True, tie_qk = True)
    assert attn.to_q is attn.to_k

    x = torch.randn(1, 10, 32)
    x_mod = x.clone()
    x_mod[:, 6:, :] = torch.randn(1, 4, 32)
    assert torch.allclose(attn(x)[:, :6, :], attn(x_mod)[:, :6, :], atol = 1e-5)

    attn_nc = EuclideanAttention(32, dim_head = 16, heads = 2, causal = False)
    mask = torch.ones(2, 10, dtype = torch.bool)
    mask[0, :] = False
    out_nc = attn_nc(torch.randn(2, 10, 32), mask = mask)
    assert torch.isfinite(out_nc).all() and torch.allclose(out_nc[0], torch.zeros_like(out_nc[0]))

@param('use_center_norm', (True, False))
@param('use_lerp', (True, False))
@param('tied_embedding', (False, True))
@param('tie_qk', (False, True))
def test_egpt_variants(use_center_norm, use_lerp, tied_embedding, tie_qk):
    torch.manual_seed(0)
    model = eGPT(
        num_tokens = 64,
        dim = 64,
        depth = 3,
        dim_head = 16,
        heads = 4,
        use_center_norm = use_center_norm,
        use_lerp = use_lerp,
        tied_embedding = tied_embedding,
        tie_qk = tie_qk
    )

    x = torch.randint(0, 64, (2, 24))
    logits = model(x)
    assert logits.shape == (2, 24, 64) and torch.isfinite(logits).all()

    loss = model(x, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'bad grad for {name}'

@param('antipodal', (False, True))
@param('attn_antipodal', (False, True))
@param('logit_antipodal', (False, True))
def test_egpt_antipodal_modes(antipodal, attn_antipodal, logit_antipodal):
    model = eGPT(
        num_tokens = 32,
        dim = 32,
        depth = 2,
        dim_head = 16,
        heads = 2,
        antipodal = antipodal,
        attn_antipodal = attn_antipodal,
        logit_antipodal = logit_antipodal
    )
    x = torch.randint(0, 32, (2, 16))
    loss = model(x, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

# hGPT (hyperbolic Minkowski)

def _ambient_hyperboloid(x: torch.Tensor, c: float) -> torch.Tensor:
    x0 = (x.square().sum(dim = -1, keepdim = True) + 1. / c).sqrt()
    return torch.cat((x0, x), dim = -1)

def _minkowski_inner(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    return -X[..., :1] * Y[..., :1] + (X[..., 1:] * Y[..., 1:]).sum(dim = -1, keepdim = True)

def test_minkowski_distances_match_ambient_and_flat_limit():
    torch.manual_seed(0)
    x = torch.randn(2, 12, 16, dtype = torch.float64) * 0.5
    w = torch.randn(20, 16, dtype = torch.float64) * 0.5
    c = 1.5

    X = _ambient_hyperboloid(x, c)
    W = _ambient_hyperboloid(w, c)
    W_neg = _ambient_hyperboloid(-w, c)

    inner = -X[..., :1] @ W[..., :1].T + x @ w.T
    expected_sim = inner + 1. / c
    expected_geod = (1. / math.sqrt(c)) * (-c * inner).clamp(min = 1.).acosh()

    inner_neg = -X[..., :1] @ W_neg[..., :1].T + x @ (-w).T
    expected_geod_neg = (1. / math.sqrt(c)) * (-c * inner_neg).clamp(min = 1.).acosh()

    assert torch.allclose(minkowski_sim(x, w, c), expected_sim, atol = 1e-6, rtol = 1e-6)
    assert torch.allclose(minkowski_geodesic_dist(x, w, c, eps = 1e-12), expected_geod, atol = 1e-5, rtol = 1e-5)
    assert torch.allclose(antipodal_minkowski_sim(x, w, c, eps = 1e-12), expected_geod_neg - expected_geod, atol = 1e-5, rtol = 1e-5)

    # exact flat Euclidean limit c -> 0+
    assert torch.allclose(-2. * minkowski_sim(x, w, 0.), l2_dist_squared(x, w), atol = 1e-6)
    assert torch.allclose(antipodal_minkowski_sim(x, w, 0.), antipodal_l2_sim(x, w), atol = 1e-6)

    # pairwise attention inputs match flat limit
    q = torch.randn(2, 4, 10, 16) * 0.5
    k = torch.randn(2, 4, 10, 16) * 0.5
    assert torch.allclose(-2. * minkowski_sim(q, k, 0.), pairwise_l2_dist_squared(q, k), atol = 1e-5)
    assert torch.allclose(antipodal_minkowski_sim(q, k, 0.), pairwise_antipodal_l2_sim(q, k), atol = 1e-5)
    assert torch.allclose(minkowski_geodesic_dist(q, k, 0.), pairwise_l2_dist_squared(q, k).add(1e-6).sqrt(), atol = 1e-5)

def test_hlerp_geodesic_properties_and_gradcheck():
    torch.manual_seed(0)
    c = 1.25
    a = torch.randn(4, 12, 32, dtype = torch.float64) * 0.6
    b = torch.randn(4, 12, 32, dtype = torch.float64) * 0.6

    assert torch.allclose(hlerp(a, b, 0.0, c), a, atol = 1e-6)
    assert torch.allclose(hlerp(a, b, 1.0, c), b, atol = 1e-6)
    assert torch.allclose(hlerp(a, b, 0.35, 0.0), a.lerp(b, 0.35), atol = 1e-6)

    def pair_geod(u, v):
        U = _ambient_hyperboloid(u, c)
        V = _ambient_hyperboloid(v, c)
        return (1. / math.sqrt(c)) * (-c * _minkowski_inner(U, V).squeeze(-1)).clamp(min = 1.).acosh()

    dist_ab = pair_geod(a, b)
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        mid = hlerp(a, b, t, c)
        assert torch.allclose(pair_geod(a, mid), t * dist_ab, atol = 1e-5)
        assert torch.allclose(pair_geod(mid, b), (1. - t) * dist_ab, atol = 1e-5)

    # midpoint of lorentz_lerp matches exact geodesic hlerp at t = 0.5
    assert torch.allclose(lorentz_lerp(a, b, 0.5, c), hlerp(a, b, 0.5, c), atol = 1e-6)

    # lorentz_lerp stays bounded even if unconstrained t drifts outside [0, 1]
    t_neg = torch.full((32,), -0.5, dtype = torch.float64)
    ext_ll = lorentz_lerp(a * 10., b * 10., t_neg, c)
    assert torch.isfinite(ext_ll).all() and ext_ll.norm(dim = -1).max() < 500.

    # extrapolation & large-distance stability
    for t in (-0.3, 1.4):
        ext = hlerp(a, b, t, c)
        assert torch.allclose(pair_geod(a, ext), abs(t) * dist_ab, atol = 1e-5)

    a_far = torch.randn(2, 4, 16) * 50.
    assert torch.isfinite(hlerp(a_far, -a_far, 0.3, 1.0)).all()

    # float64 gradcheck w.r.t. a, b, t, and curvature (generic & coincident)
    torch.manual_seed(42)
    ag = (torch.randn(2, 3, 6, dtype = torch.float64) * 0.5).requires_grad_(True)
    bg = (torch.randn(2, 3, 6, dtype = torch.float64) * 0.5).requires_grad_(True)
    tg = torch.tensor([0.35], dtype = torch.float64, requires_grad = True)
    cg = torch.tensor(1.2, dtype = torch.float64, requires_grad = True)
    assert gradcheck(hlerp, (ag, bg, tg, cg), eps = 1e-6, atol = 1e-4)
    assert gradcheck(hlerp, (ag, ag.detach().clone().requires_grad_(True), tg, cg), eps = 1e-6, atol = 1e-4)

def test_minkowski_linear_zero_dist_grad_and_flat_limit():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 16, requires_grad = True)

    lin_h = MinkowskiLinear(16, 24, curvature = 0., antipodal = True, bias = False)
    lin_e = EuclideanLinear(16, 24, antipodal = True, bias = False)
    with torch.no_grad():
        lin_e.weight.copy_(lin_h.weight)
    assert torch.allclose(lin_h(x), lin_e(x), atol = 1e-5)

    lin_c = MinkowskiLinear(16, 24, curvature = 1.0, antipodal = False, bias = False)
    x_exact = lin_c.weight[:4].detach().clone().requires_grad_(True)
    lin_c(x_exact).sum().backward()
    assert torch.isfinite(x_exact.grad).all() and torch.isfinite(lin_c.weight.grad).all()

def test_hyperbolic_attention_causality_and_masking():
    torch.manual_seed(0)
    attn = HyperbolicAttention(32, dim_head = 16, heads = 2, causal = True, tie_qk = True, curvature = 1.0)
    assert attn.to_q is attn.to_k

    x = torch.randn(1, 10, 32)
    x_mod = x.clone()
    x_mod[:, 6:, :] = torch.randn(1, 4, 32)
    assert torch.allclose(attn(x)[:, :6, :], attn(x_mod)[:, :6, :], atol = 1e-5)

    attn_nc = HyperbolicAttention(32, dim_head = 16, heads = 2, causal = False, curvature = 1.0)
    mask = torch.ones(2, 10, dtype = torch.bool)
    mask[0, :] = False
    out_nc = attn_nc(torch.randn(2, 10, 32), mask = mask)
    assert torch.isfinite(out_nc).all() and torch.allclose(out_nc[0], torch.zeros_like(out_nc[0]))

@param('use_hlerp', (True, False))
@param('use_center_norm', (True, False))
@param('learned_curvature', (False, True))
@param('tied_embedding', (False, True))
def test_hgpt_variants(use_hlerp, use_center_norm, learned_curvature, tied_embedding):
    torch.manual_seed(0)
    model = hGPT(
        num_tokens = 64,
        dim = 64,
        depth = 3,
        dim_head = 16,
        heads = 4,
        curvature = 0.2,
        learned_curvature = learned_curvature,
        use_center_norm = use_center_norm,
        use_hlerp = use_hlerp,
        tied_embedding = tied_embedding
    )

    x = torch.randint(0, 64, (2, 24))
    logits = model(x)
    assert logits.shape == (2, 24, 64) and torch.isfinite(logits).all()

    loss = model(x, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'bad grad for {name}'

@param('antipodal', (False, True))
@param('attn_antipodal', (False, True))
@param('logit_antipodal', (False, True))
def test_hgpt_antipodal_modes(antipodal, attn_antipodal, logit_antipodal):
    model = hGPT(
        num_tokens = 32,
        dim = 32,
        depth = 2,
        dim_head = 16,
        heads = 2,
        antipodal = antipodal,
        attn_antipodal = attn_antipodal,
        logit_antipodal = logit_antipodal
    )
    x = torch.randint(0, 32, (2, 16))
    loss = model(x, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

def test_hgpt_grouped_hyperboloids_and_dtypes():
    torch.manual_seed(1)
    for use_hlerp in (True, False):
        model = hGPT(
            num_tokens = 32,
            dim = 64,
            depth = 2,
            dim_head = 16,
            heads = 4,
            num_hyperboloids = 2,
            use_hlerp = use_hlerp
        )
        x = torch.randint(0, 32, (2, 16))
        loss = model(x, return_loss = True)
        assert torch.isfinite(loss)
        loss.backward()

    a = torch.randn(2, 6, 32) * 0.5
    b = torch.randn(2, 6, 32) * 0.5
    for dtype in (torch.float16, torch.bfloat16):
        af = a.to(dtype).detach().requires_grad_(True)
        bf = b.to(dtype).detach().requires_grad_(True)
        tf = torch.tensor([0.25], dtype = dtype, requires_grad = True)
        y = hlerp(af, bf, tf, 1.0)
        assert y.dtype == dtype and torch.isfinite(y).all()
        y.sum().backward()
        assert torch.isfinite(af.grad).all()
