#!/usr/bin/env python
"""The frozen-bank stash guard: a checkpointed two-layer bank model at Inkling 2's expert widths keeps each
recompute's weight for its backward once a bank has been through one backward and the observed peak leaves room, and
declines under a per-process memory cap set between the stash-free and stash-forced peaks, where forcing the stash
runs out of memory; the input gradient is bitwise the stash-free one every step either way. The allocator runs with
expandable segments, as the training images set it, so the cap measures the peak rather than fragmentation."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from halo.kernels.lowp import frozen_bank  # noqa: E402
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm  # noqa: E402
from tests.common.harness import gpu_test_main, record_check  # noqa: E402
from tests.common.rank_log import log  # noqa: E402

DEV = "cuda"
HIDDEN, INTERMEDIATE = 4608, 2304
EXPERTS = 24
TOKENS = 4096
STEPS = 3


def _nvfp4_bank(n: int, k: int, generator: torch.Generator) -> FrozenExpertBank:
    data = torch.randint(0, 256, (EXPERTS, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
    scales = (torch.rand((EXPERTS, n, k // 16), device=DEV, generator=generator) * 4 + 0.25).to(torch.float8_e4m3fn)
    return FrozenExpertBank("nvfp4", data, scales, torch.rand(EXPERTS, device=DEV, generator=generator) * 1e-3)


def _build():
    generator = torch.Generator(device=DEV).manual_seed(0)
    layers = [
        (_nvfp4_bank(2 * INTERMEDIATE, HIDDEN, generator), _nvfp4_bank(HIDDEN, INTERMEDIATE, generator))
        for _ in range(2)
    ]
    rows = torch.full((EXPERTS,), TOKENS // EXPERTS)
    rows[: TOKENS - int(rows.sum())] += 1  # every row in a group: an uncovered row's output is never written
    offs = rows.cumsum(0).to(torch.int32).to(DEV)
    x = (torch.randn((TOKENS, HIDDEN), device=DEV, generator=generator) * 0.1).to(torch.bfloat16)
    cotangent = (torch.randn((TOKENS, HIDDEN), device=DEV, generator=generator) * 0.1).to(torch.bfloat16)
    return layers, offs, x, cotangent


def _reset_guard() -> None:
    frozen_bank._stashes.clear()
    frozen_bank._banks_through_backward.clear()
    frozen_bank._observed_peak.clear()


def _run(layers, offs, x, cotangent, counts):
    """STEPS checkpointed forward/backward passes; returns each step's input gradient and the peak reserved."""

    def layer(h, gate_up, down):
        y = frozen_bank_grouped_mm(h, gate_up, offs=offs)
        return frozen_bank_grouped_mm(F.silu(y[:, :INTERMEDIATE]) * y[:, INTERMEDIATE:], down, offs=offs)

    grads = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(STEPS):
        h = x.clone().requires_grad_(True)
        out = h
        for gate_up, down in layers:
            out = checkpoint(layer, out, gate_up, down, use_reentrant=True)
        out.backward(cotangent)
        grads.append(h.grad)
        counts.append(len(_calls))
    torch.cuda.synchronize()
    return grads, torch.cuda.max_memory_reserved()


_calls: list[int] = []


def _counting(original):
    def counted(self, start=0, end=None):
        _calls.append(1)
        return original(self, start, end)

    return counted


def _mode(name, layers, offs, x, cotangent, *, stash: str):
    """``stash``: "never" (STASHED_BANKS 0), "guarded" (the shipped guard) or "forced" (guard bypassed)."""
    _reset_guard()
    _calls.clear()
    saved = frozen_bank.STASHED_BANKS, frozen_bank._has_room_to_stash
    try:
        if stash == "never":
            frozen_bank.STASHED_BANKS = 0
        if stash == "forced":
            frozen_bank._has_room_to_stash = lambda bank, weight: True
        counts = []
        grads, peak = _run(layers, offs, x, cotangent, counts)
    finally:
        frozen_bank.STASHED_BANKS, frozen_bank._has_room_to_stash = saved
        _reset_guard()
    per_step = [b - a for a, b in zip([0, *counts[:-1]], counts, strict=True)]
    log(f"  [{name}] dequant calls per step {per_step}, peak {peak / 2**30:.2f} GiB")
    return grads, peak, per_step


def check_guard() -> None:
    torch.cuda.memory.set_per_process_memory_fraction(1.0)
    frozen_bank.FrozenExpertBank.dequantize_linear = _counting(FrozenExpertBank.dequantize_linear)
    layers, offs, x, cotangent = _build()
    torch.cuda.empty_cache()
    base, base_peak, base_calls = _mode("never", layers, offs, x, cotangent, stash="never")
    forced, forced_peak, _ = _mode("forced", layers, offs, x, cotangent, stash="forced")
    guarded, _, guarded_calls = _mode("guarded, uncapped", layers, offs, x, cotangent, stash="guarded")
    banks = 2 * len(layers)
    assert base_calls == [3 * banks] * STEPS, f"premise: three dequants per bank and step, got {base_calls}"
    assert guarded_calls[0] == 3 * banks, "the first step stashes before any backward has shown the peak"
    assert all(c == 2 * banks for c in guarded_calls[1:]), (
        f"uncapped, later steps reuse the recompute: {guarded_calls}"
    )
    assert forced_peak > base_peak, "premise: a stash raises the peak"
    for name, grads in (("forced", forced), ("guarded", guarded)):
        for step, (g, b) in enumerate(zip(grads, base, strict=True)):
            assert torch.equal(g.view(torch.int16), b.view(torch.int16)), f"{name} step {step}: grad differs"

    # A cap between the two peaks: the forced stash cannot fit, the stash-free run can.
    total = torch.cuda.get_device_properties(0).total_memory
    cap = base_peak + (forced_peak - base_peak) // 2
    reserved_slack = 256 * 2**20
    torch.cuda.empty_cache()
    torch.cuda.memory.set_per_process_memory_fraction((cap + reserved_slack) / total)
    try:
        oom = False
        try:
            _mode("forced, capped", layers, offs, x, cotangent, stash="forced")
        except torch.OutOfMemoryError:
            oom = True
        torch.cuda.empty_cache()
        assert oom, "control: the forced stash fits under the cap, so the cap tests nothing"
        capped, capped_peak, capped_calls = _mode("guarded, capped", layers, offs, x, cotangent, stash="guarded")
    finally:
        torch.cuda.memory.set_per_process_memory_fraction(1.0)
    assert capped_calls == [3 * banks] * STEPS, f"under the cap the guard must decline every stash: {capped_calls}"
    for step, (g, b) in enumerate(zip(capped, base, strict=True)):
        assert torch.equal(g.view(torch.int16), b.view(torch.int16)), f"capped step {step}: grad differs"
    log(
        f"  cap {cap / 2**30:.2f} GiB: forced stash ran out of memory, the guard declined, peak {capped_peak / 2**30:.2f}"
    )


@gpu_test_main(exact_world_size=1, prefix="frozen_bank_stash_guard", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "guard", check_guard)
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
