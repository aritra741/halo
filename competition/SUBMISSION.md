# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-small-sft-lora-ep4
- Best-use tracks: none
- Team lead: @aritra741
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Small trains as LoRA over its release's frozen NVFP4/MXFP8 expert banks, which every expert GEMM dequantizes to bf16. A profile at EP2 put that dequant at 30% of GPU time: one Triton program per 256-element strip, near 1.3 TB/s on a B300, three times per micro-batch (no-grad forward, checkpoint recompute, backward). The kernel in `halo/kernels/lowp/dequant_triton.py` now writes 16 rows per program and builds each e2m1 value from its bits, bit-identical to the old one. `halo/kernels/lowp/frozen_bank.py` lets the backward reuse the weight the recompute just dequantized (two banks at most), only after a bank has been through one backward and only while the run's observed peak leaves room (`HALO_FROZEN_BANK_STASH_MARGIN_GIB`), so a batch sized on the base tree cannot run out of memory. No sensitive path changes.

## Result

On the judged row at seq 4096, batch 1, 4x B300, EP4, seed 42, one repeat per side: 1,199 -> 1,706 tokens/s per GPU (1.42x), peak allocated 125.7 -> 127.9 GiB, the same batch digests and the same step-1 and step-25 losses. At EP2 on 2x B300 (sql-agent SFT recipe, packed 8k rows, 50 steps): 5.88 -> 4.55 s per step (1.29x), loss and grad-norm MAD 0.0. Kernel at a 192-expert bank on one B300: NVFP4 2.9x, MXFP8 3.8x.

- seq 4k, batch 1: 1,199.06 -> 1,706.40 tokens/s/GPU

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-sft-lora-ep4 --point 4096x1
```

4x B300; about 11 minutes a launch with a warm Hugging Face cache. Run it on the base commit and on this branch with separate `--root` directories. `benchmarks/ep4_judged.json` holds both results.

## What it builds on

Nothing outside Halo.

## Limits

Measured at one point with one repeat per side; the category's other sweep points and repeats are not run yet. At a max-batch point sized on the base tree the guard declines the reuse, leaving the kernel speedup only. Peak memory rises by about one layer's bf16 banks (+2.2 GiB at this point). The guard test caps memory between the stash-free and stash-forced peaks: a forced stash runs out of memory there, the guarded run does not, with bitwise-equal gradients. Inkling 2's block attention residuals, about 8.5% of kernel time, are left for a fused kernel. Not measured on B200 or Hopper.

## Acknowledgment

- Rules read and accepted by: @aritra741, 2026-12-03
