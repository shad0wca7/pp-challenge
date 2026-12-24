# A310 benchmark notes

[pp challenge](../README.md) · [Aggregate CSV](results.csv) · [Figure source](draw.py)

## One card, one fixed workload

LiquidAI d1-2B Q8_0, Intel Arc A310 (4 GB), llama.cpp SYCL and oneDNN.
Each row covers the same 25 decision requests, five questions per request,
92,062 input tokens in total. We timed complete local `/v1/systemone`
requests one at a time, excluding warm-up and priming.

| Milestone | Input tokens/s | Mean (ms) | p95 (ms) |
|---|---:|---:|---:|
| Original build | 1,177.78 | 3,126.62 | 4,733.74 |
| Window tiling (lab) | 1,412.00 | 2,608.00 | 3,886.02 |
| Shared masks | 1,514.08 | 2,432.16 | 3,597.41 |
| Pepperpot 1 | 1,689.69 | 2,179.39 | 3,413.54 |
| **Pepperpot 2** | **1,805.90** | **2,039.13** | **3,006.31** |
| Pepperpot 3 (rejected) | 1,771.11 | 2,079.19 | 3,180.36 |

Throughput is **total input tokens divided by the sum of request times**,
not the average of 25 rates. Mean is the arithmetic mean of those times.
Nearest-rank p95 is the 24th sorted time out of 25. A single slow case can
move it substantially. The chart compares each endpoint to the original
build, not to the previous point.

**What the chart can tell you.** We measured 53.3% more input tokens/s
across the full series. Those are separate runs, not a single controlled
experiment. The dashed segment includes a lab build, and the original ran
separately with different reuse settings. In the more controlled tiling
test we alternated the two paths inside the same build: **2,834.04 →
2,608.00 ms** mean, 7.98% less time, 24/25 faster. Attributing the entire
gap from the original to tiling would overstate its effect. In that
comparison no decisions flipped, but scores differed by up to 0.00217.

**What you can reproduce.** The [public code](../pepperpot.hpp) adds the
Pepperpot paths to pinned upstream. Earlier window and mask changes are
not part of the patch. The fixed inputs are private. You can compare the
paths on your own dataset, not reproduce these exact timings from this
repository. The figures are not live traffic, a generation benchmark or a
ranking against other GPUs.

## Why we targeted the feed-forward block

We used Intel PTI 1.2 to trace the shared-mask build before Pepperpot.
A request averaged 150 matrix multiplies. The gate and up products took
681 ms together and the down product took 360 ms: **76% of the 1,367 ms
spent in matrix multiplication**. In 23 layers the gate and up projections
read the same full input. That gave us two ways to save work:

1. Share the FP16 conversion within a group of projections, and write the
   gated activation straight to the down projection’s input format.
2. Give oneDNN a [2D view of the product](../pepperpot.hpp#L16-L51).
   For `X[N, K] × Wᵀ[K, M]`, the stored weights have shape `[M, K]`.
   After unpacking Q8_0 to FP16, the `ba` descriptor presents the transpose
   without a separate transpose copy. The destination stays FP32.

The trace guided the design. We used untraced request times to decide
whether to keep it. Device events and host submission can overlap, so
adding the two clocks would double-count time.

## Wide versus square

P1 and P2 used the same earlier attention optimisations. P2 changed only
the **input projection** of the short-convolution blocks. Their
`[N, 2048] × [2048, 6144]` product produces three views for the existing
convolution. P3 also changed three square products: attention query,
attention output and short-convolution output.

| Request group | Cases | P1 mean | P2 mean | P3 mean | P2 faster than P1 | P3 faster than P2 |
|---|---:|---:|---:|---:|---:|---:|
| Under 3,500 input tokens | 9 | 1,335.77 ms | 1,261.93 ms | 1,299.11 ms | 8/9 | 3/9 |
| At least 3,500 | 16 | 2,653.92 ms | 2,476.31 ms | 2,517.99 ms | 16/16 | 3/16 |

Each Pepperpot had one timed pass in the same order, not an interleaved A/B.
P2 matched P1 on 125 answers and 325 scores. A separate offline replay
matched all 25 routing decisions against the shared-mask reference.
P3 matched P2 on answers and scores but ran slower in both groups, so we
did not take it to routing tests. The shape is a useful clue, not proof
that square matrices are always slower. A narrower experiment would change
only the query projection, which already has a converted input.

## Three earlier experiments that shaped the design

- **Batching windows:** mask preparation fell from 82.69 to 3.58 ms, yet
  every one of the 25 complete requests got slower. Another build overlapped
  the last few cases, so we would not put a precise cost on batching.
- **Mask templates:** mean time fell 1.92%, but p95 rose 4.21%. We kept
  the compact layout and shared the mask across layers instead.
- **Input reuse:** the first feed-forward version saved 109 ms on average
  but added 70 ms at p95. Extending reuse to attention won 24/25 and still
  added 23 ms at p95. We kept the idea, paired it with 2D feed-forward
  products and used two host threads. The result does not isolate how
  much of the gain came from each change.

## Use or cite these results

Run `python3 benchmarks/draw.py` from the repository root to regenerate
the two SVGs from [results.csv](results.csv) and the annotated decisions
in the script. No dependencies or private data are needed. When sharing,
credit [shad0wca7 / pp challenge](https://github.com/shad0wca7/pp-challenge)
and identify the build and comparison. [Citation metadata](../CITATION.cff).
