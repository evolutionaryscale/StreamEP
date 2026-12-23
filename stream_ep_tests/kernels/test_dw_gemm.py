"""The backward's dW1 / dW2 grouped GEMMs over the padded pool, against a torch reference.

Each dW GEMM contracts over an expert's whole padded slot range
(``cu_seqlens_k`` = ``expert_pool_block_offset * tile_m``). One operand's
padding rows are zero (``kernel_y_bwd`` writes them); the other's hold whatever
the uninitialized pool held, here NaN or inf. ``zero_padding_rows`` on that
operand must make padding contribute nothing, so every expert's gradient equals
the sum over its real slots only, and an empty expert's is zero.
"""

import pytest
import torch
from quack.gemm import gemm

from stream_ep.stream_moe.recv_pool_compress import zero_padding_rows
from stream_ep.stream_moe.stream_moe import default_tile_config
from stream_ep_tests.kernels._common import KERNEL_SHAPES, LAYOUTS, TILE_M, PoolLayout, randn
from stream_ep_tests.utils import assert_rows_close

RTOL = 4e-3


def dw_kwargs(which: str, H: int, I: int) -> dict:
    """The tile config stream_moe_func launches dW1 / dW2 with at this shape."""
    cfg = default_tile_config(I, H)
    tile_m = getattr(cfg, f"tile_m_{which}")
    tile_n = getattr(cfg, f"tile_n_{which}")
    return {
        "tile_M": tile_m if tile_m is not None else cfg.tile_m,
        "tile_N": tile_n if tile_n is not None else cfg.tile_n_a,
        "cluster_M": getattr(cfg, f"cluster_m_{which}"),
        "cluster_N": getattr(cfg, f"cluster_n_{which}"),
        "pingpong": getattr(cfg, f"pingpong_{which}"),
        "max_swizzle_size": getattr(cfg, f"swizzle_{which}"),
    }


def padded_operands(layout: PoolLayout, garbage_cols: int, masked_cols: int, garbage: float):
    """(garbage_side, masked_side): random real rows; padding is ``garbage`` / zero."""
    real = layout.real()
    garbage_side = randn(layout.num_slots, garbage_cols, seed=1)
    garbage_side[~real] = garbage
    masked_side = randn(layout.num_slots, masked_cols, seed=2)
    masked_side[~real] = 0
    return garbage_side, masked_side


def grouped_dw(
    layout: PoolLayout,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    alpha: float = 1.0,
    **kwargs,
) -> torch.Tensor:
    """dW[e] = alpha * (a[slots_e].T @ b[slots_e]) over each expert's padded slot range."""
    dtype = a.dtype if out_dtype is None else out_dtype
    out = torch.full((layout.num_experts, a.shape[1], b.shape[1]), float("nan"), dtype=dtype, device="cuda")
    cu_seqlens_k = (layout.block_offset() * TILE_M).contiguous()
    gemm(a.t(), b.t(), out, None, None, alpha=alpha, cu_seqlens_k=cu_seqlens_k, **kwargs)
    torch.cuda.synchronize()
    return out


def reference_dw(layout: PoolLayout, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    real, expert = layout.real(), layout.slot_expert()
    out = torch.zeros(layout.num_experts, a.shape[1], b.shape[1], device="cuda")
    for e in range(layout.num_experts):
        idx = (real & (expert == e)).nonzero().flatten()
        out[e] = a[idx].float().t() @ b[idx].float()
    return out


def operands(which: str, layout: PoolLayout, H: int, I: int, garbage: float):
    """(a, b, garbage_side) as the backward passes them: dW1 = dL_dswiglu_in.T @ pool,
    dW2 = dL_do_pool.T @ postact_a_for_dW2."""
    if which == "dW1":
        pool, dL_dswiglu_in = padded_operands(layout, H, 2 * I, garbage)
        return dL_dswiglu_in, pool, pool
    dL_do_pool, postact = padded_operands(layout, H, I, garbage)
    return dL_do_pool, postact, dL_do_pool


@pytest.mark.parametrize("garbage", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("which", ["dW1", "dW2"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_dw_gemm(shape, layout, which, garbage):
    (H, I), layout = KERNEL_SHAPES[shape], LAYOUTS[layout]
    a, b, garbage_side = operands(which, layout, H, I, garbage)
    zero_padding_rows(garbage_side, layout.block_offset(), layout.frequency(), TILE_M)
    dw = grouped_dw(layout, a, b, **dw_kwargs(which, H, I))
    assert_rows_close(dw, reference_dw(layout, a, b), RTOL, which)


@pytest.mark.parametrize("which", ["dW1", "dW2"])
def test_dw_gemm_reads_padding(which):
    """Without ``zero_padding_rows`` the NaN padding reaches the gradient, so the
    test above exercises the zeroing rather than a GEMM that skips padding."""
    (H, I), layout = next(iter(KERNEL_SHAPES.values())), LAYOUTS["small"]
    a, b, _ = operands(which, layout, H, I, float("nan"))
    dw = grouped_dw(layout, a, b, **dw_kwargs(which, H, I))
    assert not torch.isfinite(dw).all(), "padding NaN did not reach dW"


@pytest.mark.parametrize("alpha", [1.0, 0.125], ids=["alpha1", "alpha_ep8"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("which", ["dW1", "dW2"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_dw_gemm_out_dtype_and_alpha(shape, layout, which, out_dtype, alpha):
    (H, I), layout = KERNEL_SHAPES[shape], LAYOUTS[layout]
    a, b, garbage_side = operands(which, layout, H, I, float("nan"))
    zero_padding_rows(garbage_side, layout.block_offset(), layout.frequency(), TILE_M)
    dw = grouped_dw(layout, a, b, out_dtype=out_dtype, alpha=alpha, **dw_kwargs(which, H, I))
    assert dw.dtype == out_dtype
    assert_rows_close(dw, reference_dw(layout, a, b) * alpha, RTOL, f"{which}_{out_dtype}_{alpha}")
