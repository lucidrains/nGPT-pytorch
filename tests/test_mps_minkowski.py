import pytest
import torch

from nGPT_pytorch import (
    is_mps_minkowski_available,
    minkowski_sim,
    minkowski_geodesic_dist,
    antipodal_minkowski_sim,
    hGPT
)

pytestmark = pytest.mark.skipif(
    not is_mps_minkowski_available(),
    reason = 'MPS Metal shader compilation not available'
)

param = pytest.mark.parametrize

FNS = (
    ('minkowski_sim', lambda x, y, c, mps: minkowski_sim(x, y, c, use_mps_kernel = mps)),
    ('geod_dist',     lambda x, y, c, mps: minkowski_geodesic_dist(x, y, c, use_mps_kernel = mps)),
    ('antipodal',     lambda x, y, c, mps: antipodal_minkowski_sim(x, y, c, use_mps_kernel = mps)),
)

@param('name,fn', FNS)
@param('c_mode', ('float_0', 'float_1', 'learned_scalar'))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_mps_minkowski_linear_matches_torch_fwd_bwd(name, fn, c_mode, dtype):
    torch.manual_seed(0)
    x_base = torch.randn(2, 32, 64, device = 'mps', dtype = dtype) * 0.5
    w_base = torch.randn(48, 64, device = 'mps', dtype = dtype) * 0.5
    grad_out = torch.randn(2, 32, 48, device = 'mps', dtype = dtype)

    def make_c():
        if c_mode == 'float_0':
            return 0.
        if c_mode == 'float_1':
            return 1.25
        return torch.tensor(1.25, device = 'mps', dtype = torch.float32, requires_grad = True)

    x_mps, w_mps = (t.detach().clone().requires_grad_(True) for t in (x_base, w_base))
    c_mps = make_c()
    y_mps = fn(x_mps, w_mps, c_mps, True)
    y_mps.backward(grad_out)

    x_ref, w_ref = (t.detach().clone().requires_grad_(True) for t in (x_base, w_base))
    c_ref = make_c()
    y_ref = fn(x_ref, w_ref, c_ref, False)
    y_ref.backward(grad_out)

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert y_mps.dtype == dtype
    assert torch.allclose(y_mps, y_ref, atol = tol, rtol = tol)
    assert torch.allclose(x_mps.grad, x_ref.grad, atol = tol, rtol = tol)
    assert torch.allclose(w_mps.grad, w_ref.grad, atol = tol, rtol = tol)
    if torch.is_tensor(c_mps):
        assert torch.allclose(c_mps.grad, c_ref.grad, atol = 1e-2, rtol = 1e-2)

@param('name,fn', FNS)
@param('c_mode', ('float_1', 'learned_per_head'))
def test_mps_minkowski_pairwise_matches_torch_fwd_bwd(name, fn, c_mode):
    torch.manual_seed(1)
    q_base = torch.randn(2, 4, 24, 32, device = 'mps') * 0.5
    k_base = torch.randn(2, 4, 24, 32, device = 'mps') * 0.5
    grad_out = torch.randn(2, 4, 24, 24, device = 'mps')

    def make_c():
        if c_mode == 'float_1':
            return 1.
        return torch.tensor([0.2, 0.8, 1.5, 3.0], device = 'mps').view(1, 4, 1, 1).detach().requires_grad_(True)

    q_mps, k_mps = (t.detach().clone().requires_grad_(True) for t in (q_base, k_base))
    c_mps = make_c()
    y_mps = fn(q_mps, k_mps, c_mps, True)
    y_mps.backward(grad_out)

    q_ref, k_ref = (t.detach().clone().requires_grad_(True) for t in (q_base, k_base))
    c_ref = make_c()
    y_ref = fn(q_ref, k_ref, c_ref, False)
    y_ref.backward(grad_out)

    assert torch.allclose(y_mps, y_ref, atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(q_mps.grad, q_ref.grad, atol = 1e-4, rtol = 1e-4)
    assert torch.allclose(k_mps.grad, k_ref.grad, atol = 1e-4, rtol = 1e-4)
    if torch.is_tensor(c_mps):
        assert torch.allclose(c_mps.grad, c_ref.grad, atol = 1e-3, rtol = 1e-3)

def test_hgpt_end_to_end_mps():
    torch.manual_seed(0)
    model = hGPT(num_tokens = 64, dim = 64, depth = 2, dim_head = 16, heads = 4).to('mps')
    x = torch.randint(0, 64, (2, 32), device = 'mps')
    loss = model(x, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'bad MPS grad for {name}'
