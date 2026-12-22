import pytest
import torch

from nGPT_pytorch import l2norm, slerp, nGPT
from nGPT_pytorch.mps_slerp import is_mps_slerp_available, mps_slerp

param = pytest.mark.parametrize

pytestmark = pytest.mark.skipif(
    not is_mps_slerp_available(),
    reason = 'MPS with torch.mps.compile_shader not available'
)

DTYPE_TOLS = {
    torch.float32:  1e-4,
    torch.float16:  5e-3,
    torch.bfloat16: 5e-2,
}

def slerp_torch_ref(a, b, t, groups = 1, dot_threshold = 0.9995, eps = 1e-6):
    return slerp(a, b, t, groups = groups, dot_threshold = dot_threshold, eps = eps, use_mps_kernel = False)

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('dim', (64, 128, 256, 512, 768))
@param('groups', (1, 2, 4))
def test_mps_slerp_matches_torch_fwd_bwd(dtype, dim, groups):
    torch.manual_seed(0)

    a = l2norm(torch.randn(2, 37, dim, device = 'mps', dtype = dtype), groups = groups).requires_grad_(True)
    b = l2norm(torch.randn(2, 37, dim, device = 'mps', dtype = dtype), groups = groups).requires_grad_(True)
    t = torch.linspace(0.1, 0.9, groups, device = 'mps', dtype = dtype).requires_grad_(True)

    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    t_ref = t.detach().clone().requires_grad_(True)

    grad_out = torch.randn_like(a)

    out = mps_slerp(a, b, t, groups = groups)
    out.backward(grad_out)

    ref = slerp_torch_ref(a_ref, b_ref, t_ref, groups = groups)
    ref.backward(grad_out)
    torch.mps.synchronize()

    tol = DTYPE_TOLS[dtype]
    assert torch.allclose(out.float(), ref.float(), atol = tol, rtol = tol)
    assert torch.allclose(a.grad.float(), a_ref.grad.float(), atol = tol, rtol = tol)
    assert torch.allclose(b.grad.float(), b_ref.grad.float(), atol = tol, rtol = tol)
    assert torch.allclose(t.grad.float(), t_ref.grad.float(), atol = tol * 10, rtol = tol * 10)

@param('mode', ('collinear', 'antipodal', 'unnormalized', 'extrapolate'))
def test_mps_slerp_edge_cases(mode):
    torch.manual_seed(1)
    a = torch.randn(2, 16, 128, device = 'mps')
    if mode == 'collinear':
        a = l2norm(a)
        b = a.clone()
        t_val = 0.35
    elif mode == 'antipodal':
        a = l2norm(a)
        b = -a.clone()
        t_val = 0.5
    elif mode == 'unnormalized':
        a = a * 3.7
        b = torch.randn_like(a) * 0.25
        t_val = 0.4
    else:
        a = l2norm(a)
        b = l2norm(torch.randn_like(a))
        t_val = 1.35

    a.requires_grad_(True)
    b.requires_grad_(True)
    t = torch.tensor([t_val], device = 'mps', requires_grad = True)

    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    t_ref = t.detach().clone().requires_grad_(True)

    grad_out = torch.randn_like(a)

    out = mps_slerp(a, b, t)
    out.backward(grad_out)

    ref = slerp_torch_ref(a_ref, b_ref, t_ref)
    ref.backward(grad_out)
    torch.mps.synchronize()

    for x in (out, a.grad, b.grad, t.grad):
        assert torch.isfinite(x).all()

    tol = 5e-4 if mode == 'antipodal' else 1e-4
    assert torch.allclose(out, ref, atol = tol, rtol = tol)
    assert torch.allclose(a.grad, a_ref.grad, atol = tol, rtol = tol)
    assert torch.allclose(b.grad, b_ref.grad, atol = tol, rtol = tol)
    assert torch.allclose(t.grad, t_ref.grad, atol = 5e-4, rtol = 5e-4)

def test_ngpt_slerp_auto_dispatches_mps():
    torch.manual_seed(0)
    m = nGPT(num_tokens = 64, dim = 128, depth = 3, heads = 4, dim_head = 32, use_slerp = True).to('mps')
    x = torch.randint(0, 64, (2, 32), device = 'mps')
    loss = m(x, return_loss = True)
    loss.backward()
    torch.mps.synchronize()
    assert torch.isfinite(loss)
