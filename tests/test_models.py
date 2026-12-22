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
    eGPT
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
