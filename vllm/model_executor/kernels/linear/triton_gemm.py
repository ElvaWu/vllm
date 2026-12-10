# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiled Triton BF16 GEMM for the measured skinny GEMM plans.

Used on architectures where cuBLAS picks a poor kernel for small token
counts. Shapes and tile configs come from `skinny_gemm_plans`, so every
launch runs a tile config that was measured offline for its `(N, K, M)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gemm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_N: tl.constexpr,
):
    """`y[M, N] = x[M, K] @ w[N, K].T`, all row-major and contiguous.

    The grouped ordering keeps the CTAs sharing a weight tile adjacent so
    that tile is read from L2. `K` must be a multiple of `BLOCK_K`.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_N * num_m
    first_n = (pid // group) * GROUP_N
    size_n = tl.minimum(num_n - first_n, GROUP_N)
    pid_n = first_n + (pid % group) % size_n
    pid_m = (pid % group) // size_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_ptrs, mask=rn[None, :] < N, other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    y_ptrs = y_ptr + rm[:, None] * N + rn[None, :]
    tl.store(
        y_ptrs,
        acc.to(y_ptr.dtype.element_ty),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


@dataclass(frozen=True, slots=True)
class TritonGemmConfig:
    """A measured tile config; see `skinny_gemm_plans` for the protocol."""

    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_warps: int
    group_n: int = 8

    @staticmethod
    def is_available() -> bool:
        return True

    def can_run(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            x.dtype == torch.bfloat16
            and weight.is_cuda
            and weight.is_contiguous()
            and x.is_contiguous()
        )

    def run(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        m, k = x.shape
        n = weight.shape[0]
        y = torch.empty(m, n, dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(m, self.block_m) * triton.cdiv(n, self.block_n),)
        _gemm_kernel[grid](
            x,
            weight,
            y,
            m,
            n,
            k,
            self.block_m,
            self.block_n,
            self.block_k,
            self.group_n,
            num_stages=self.num_stages,
            num_warps=self.num_warps,
        )
        return y

    def warmup(self, weight: torch.Tensor, num_tokens: int) -> None:
        """Compile this entry before CUDA graph capture.

        `M`, `N` and `K` are `tl.constexpr`, so a launch with the planned
        token count compiles exactly the variant the captured graph runs.
        """
        x = torch.zeros(
            num_tokens, weight.shape[1], dtype=weight.dtype, device=weight.device
        )
        self.run(x, weight)
