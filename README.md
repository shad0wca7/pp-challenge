# pp challenge · Pepperpot 2 on Intel Arc A310

Can a 4 GB Arc A310 read more input tokens per second without making the
slowest decisions worse or changing the answers? This is the SYCL fast path
for LiquidAI d1-2B Q8_0, a decision model, not a text generator.

- `D1_PEPPERPOT=1` converts each shared input to FP16 once for the feed-forward
  gate and up projections, and once for the attention Q/K/V/gate sequence.
  It uses 2D oneDNN matrix products in the feed-forward block and converts
  the SwiGLU result directly to the next product’s input format.
- Adding `D1_PEPPERPOT_SC=1` also uses a 2D product for the wide input to
  each short convolution. The convolution itself is unchanged.

This patch targets [llama.cpp b13673](https://github.com/ggml-org/llama.cpp/tree/b13673)
only. It does not include earlier attention-window tiling or mask changes.
No custom image, modified attention code, model weights or workload data are
needed from us. End-to-end results from a combined build do not measure
this patch alone.

## What we measured

On one 4 GB A310 we ran the same 25 decision requests (92,062 input
tokens per run; 9 short and 16 long). One timed pass per build after
warm-up, not an interleaved comparison. These are decision request times,
not output generation, a standard leaderboard or a claim about another GPU.

| Combined build | Input tokens/s | Mean | p95 |
|---|---:|---:|---:|
| Pepperpot 1 | 1,689.69 | 2,179.39 ms | 3,413.54 ms |
| Pepperpot 2 | 1,805.90 | 2,039.13 ms | 3,006.31 ms |

Both builds used the same attention-window and mask optimisations. The
change from 1 to 2 was the 2D short-convolution input projection. Throughput
rose 6.88%; 24 of 25 requests were faster, including all 16 long inputs.
All 125 answers and 325 scores matched on those cases. That is a parity
check, not a general accuracy measurement. At this sample size the
nearest-rank p95 is the 24th sorted request time.

The original workload is not distributed. The source below is the
Pepperpot 2 part of the combined build. The clean upstream patch has
been checked for application, not separately benchmarked. The smoke
example is for checking your setup, not reproducing the table.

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

For a control, stop the server, run `unset D1_PEPPERPOT D1_PEPPERPOT_SC` and
restart with the same arguments. Compare answers **and probabilities**.
For speed, exclude warm-up, use the same short and long requests and report
total input tokens divided by elapsed request time, mean latency and p95.
A single smoke request is not a benchmark.

See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream attribution.
