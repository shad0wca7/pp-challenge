# pp challenge: small-model inference on Intel Arc A310

On a **4 GB Intel Arc A310**, we took LiquidAI’s **d1-2B Q8_0** from
**1,178 to 1,806 input tokens/s**. The same 25 requests went from 3.13 to
2.04 seconds on average. Each request asks five questions about a long input.
The model returns decisions and scores, so we measure how fast it reads,
not how fast it generates text.

[Build Pepperpot](#build-on-linux) · [Benchmark notes](benchmarks/README.md) · [Data](benchmarks/results.csv) · [Cite this work](CITATION.cff)

![Full stack on one Arc A310: 1,178, 1,412, 1,514, 1,690 and 1,806 input tokens/s. Throughput rose 53.3%, mean latency fell 34.8% and p95 fell 36.5%.](benchmarks/progression.svg)

**The full stack gained 53.3%. Pepperpot 2 added 6.88% over Pepperpot 1.**
The full result includes earlier attention and mask changes. The
[public patch](pepperpot.hpp) contains the SYCL and oneDNN changes from
Pepperpots 1 and 2 for [llama.cpp b13673](https://github.com/ggml-org/llama.cpp/tree/b13673).
We verified that the patch applies to clean upstream but have not timed it
on its own.

## What changed on the A310

**First, stop doing attention work the model will discard.** Five layers
only need a local window. We processed queries in tiles of 256 and let
the layers share a mask instead of moving it repeatedly. That left an
unexpectedly good target: in a device trace, feed-forward matrix products
accounted for **1,041 of 1,367 ms** of matrix multiplication per request.

**Pepperpot 1: convert once, use twice.** The feed-forward gate and up
projections read the same input. We [convert it to FP16 once](pepperpot.hpp#L111-L184)
and pass it to two 2D oneDNN products. We write the SwiGLU result directly
in the format the next product needs. In attention, [one conversion serves
four projections](pepperpot.hpp#L186): query, key, value and gate.
Nothing is cached between requests.

**Pepperpot 2: change the matrix before the convolution.** In 13 layers,
each token goes from 2,048 features to 6,144 just before a short convolution.
We [run that wide projection as a 2D matrix product](pepperpot.hpp#L55-L109).
The convolution still reads the same FP32 buffer. Its code did not change.

| Combined build | Input tokens/s | Mean latency | p95 latency |
|---|---:|---:|---:|
| Pepperpot 1 | 1,689.69 | 2,179.39 ms | 3,413.54 ms |
| **Pepperpot 2** | **1,805.90** | **2,039.13 ms** | **3,006.31 ms** |
| Change | **+6.88%** | **−6.44%** | **−11.93%** |

P2 was faster on **8 of 9 short** and **16 of 16 long** requests.
All **125 answers and 325 scores** matched P1 exactly. That checks parity
on this set, not general accuracy. We timed one warmed pass per build,
in separate runs, with the same 92,062 input tokens.

## Where the idea stopped working

![Experiment tree: batching lost all 25 cases, mask templates and early input reuse hurt p95, and Pepperpot 3 lost to Pepperpot 2 on 19 of 25 cases.](benchmarks/branches.svg)

If a wide matrix benefits from a 2D layout, what about a square one?
**Pepperpot 3** tried three 2,048 × 2,048 projections together. Scores still
matched, but throughput fell **1.93%** and p95 rose **174 ms**. We kept P2.
The trial tells us the combination lost, not which of the three caused it.

[See the timings, discarded experiments and measurement limits](benchmarks/README.md).
To compare layouts on your own Arc, start with the build below and
[change one switch at a time](#compare-on-your-card).

## Build on Linux

Use an Intel GPU driver with Level Zero, Intel oneAPI (icx, icpx, oneMKL
and GPU-enabled oneDNN), CMake, Ninja, Python 3 and curl. See the
[upstream SYCL instructions](https://github.com/ggml-org/llama.cpp/blob/b13673/docs/backend/SYCL.md).
Initialise oneAPI first, for example with `source /opt/intel/oneapi/setvars.sh`.
From this directory, with no existing `src` or `build` directory:

```bash
(
  set -e
  mkdir src build
  curl -fLsS https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13673 -o build/source.tar.gz
  echo '54b0527242ca2a157a7b36460be177a7415d8f33d75e836ad36a9b25f00b2986  build/source.tar.gz' | sha256sum -c -
  tar -xzf build/source.tar.gz --strip-components=1 -C src
  python3 -B pepperpot.py
  cp pepperpot.hpp src/ggml/src/ggml-sycl/
  cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_FLAGS=-fsycl-unnamed-lambda \
    -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_SERVER=ON
  cmake --build build --target llama-server -j2
)
```

`pepperpot.py` checks the original executor’s SHA-256 and all three insertion
points before editing it. It refuses a second application. Use a fresh
source tree if the check fails.

## Run one model at a time

Obtain [d1-2B-Q8_0.gguf](https://huggingface.co/LiquidAI/d1-2B-GGUF)
under its own terms. Point `MODEL` to that file. Use `sycl-ls` to find the
A310 and change the device index below if needed.

```bash
export MODEL=/path/to/d1-2B-Q8_0.gguf
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export GGML_SYCL_ENABLE_GRAPH=0 GGML_SYCL_ENABLE_FUSION=1 GGML_SYCL_ENABLE_DNN=1
export GGML_SYCL_DYNAMIC_PRECISION=F16
export D1_PEPPERPOT=1 D1_PEPPERPOT_SC=1
build/bin/llama-server -m "$MODEL" --host 127.0.0.1 --port 8080 -ngl 99 \
  -c 2048 -b 2048 -ub 2048 -np 1 --threads 2 --threads-batch 2 --poll 0 --poll-batch 0
```

The fast path checks for one visible GPU, an in-order queue, specific D1
tensor shapes and 64–8,192 rows. Nonmatching operations use upstream code.
The example limits each request, including questions, to 2,048 tokens.
Increase all three sizes together only as memory permits.

## Smoke test

When the server is ready, run this in another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "The city science museum opens every Tuesday through Sunday from nine in the morning until five in the afternoon. The main entrance faces the river. Visitors may use the bicycle racks by the front steps. The planetarium is on the second floor, next to the telescope exhibit. The information desk has maps of the galleries and a timetable of activities for families. The museum closes every Monday for maintenance, including the galleries, cafe and shop.",
  "questions": {
    "monday": {"type": "choice", "instructions": "Is the museum open on Monday?",
               "criteria": {"yes": null, "no": null}}
  }
}'
```

Check `answers.monday.choice` (expected `no`) and `usage.input_tokens`.
Look for `2D FFN active`, `projection reuse active` and
`2D shortconv input active` in the server log. Each message reports first
use, not a per-request count or a speedup.

## Compare on your card

Restart the server between configurations. Keep the model, flags and
workload fixed. Set the environment **before** each launch:

| Path | `D1_PEPPERPOT` | `D1_PEPPERPOT_SC` |
|---|---|---|
| Upstream operations | unset | unset |
| P1: shared inputs and 2D feed-forward | 1 | unset |
| P2: also use 2D short-convolution inputs | 1 | 1 |

To isolate P2’s change, compare the last two rows. Check the active-path
messages, exclude warm-up and use the same short and long requests.
Compare **answers and probabilities** as well as total input tokens per
second, mean latency and p95. One smoke request is not a benchmark.

Trying another Arc? [Share a comparison](https://github.com/shad0wca7/pp-challenge/issues)
with the GPU, driver, oneAPI version, input lengths and timing method.
Aggregate results are enough. Please leave private prompts and logs out.

## Credit and license

[shad0wca7](https://github.com/shad0wca7) develops **pp challenge** on
top of [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[oneDNN](https://github.com/uxlfoundation/oneDNN), using
[LiquidAI’s d1-2B](https://huggingface.co/LiquidAI/d1-2B-GGUF).
If you use the code or figures, please [cite the project](CITATION.cff).

The original Pepperpot code, documentation and figures are [MIT licensed](LICENSE).
[Upstream notices](THIRD_PARTY_NOTICES.md) still apply. Model weights
are not included and retain their own terms.
