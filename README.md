# Qwen3.8-27B concurrent serving on Apple Silicon (M-series, MLX)

Serve **Qwen3.8-27B** to several clients at once on a 128 GB Mac — the Metal
answer to [MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark),
which reaches ~10 concurrent on an NVIDIA DGX Spark with **SGLang**. On an
M-series Mac with 128 GB, all three engines tested here served **16/16
concurrent requests** with zero errors.

**Why not just port that repo?** Its *speed* comes from CUDA-only tricks —
NVFP4 W4A4 on Blackwell tensor cores, FP8 KV cache, `flashinfer`, mamba radix
cache, MTP/EAGLE speculative decoding, CUDA graphs — none of which exist on
Metal. (SGLang itself *does* now have an early Apple-Silicon path via a native
MLX backend — see **Track B** below — but it runs on the same MLX runtime as
oMLX, so the memory-bandwidth ceiling is the same; it doesn't unlock those
CUDA features.) So the durable idea to port is not the engine, it's the policy:

> Cap how many requests run inside the model at once — sized to your memory
> budget — and FIFO-queue the rest, so N clients all succeed instead of
> thrashing the machine.

This repo ships that as **Track A** (oMLX + a gateway), ports the engine
itself as **Track B** (SGLang's native MLX backend with five small patches for
Qwen3.8), and compares both with **Track C** (Ollama with the GGUF build).

## Results

Clean benchmark (2026-08-16), `mlx-community/Qwen3.8-27B-8bit` on an M-series
Mac with 128 GB, N simultaneous requests with distinct ~1,500-token prompts,
one model server alone on the GPU. Aggregate output tok/s:

| N concurrent | oMLX | SGLang-MLX (patched) | Ollama (GGUF Q8_0) |
|---:|---:|---:|---:|
| 1 | **12.0** | 10.3 | 6.8 |
| 4 | **20.0** | 19.8 | 14.3 |
| 16 (64 out) | 19.8 | **21.0** | 13.6 |
| 16 (256 out, decode-heavy) | 35.7 | **47.4** | 16.8 |

- **16/16 concurrent requests succeeded with zero errors** on all three servers.
- Decode-heavy at N=16, patched SGLang-MLX reaches **~47 tok/s** aggregate,
  about 33% more than oMLX, with lower p50 latency (86 s vs 114 s).
- oMLX has the best single-request latency, so it stays the better choice for
  one interactive user.
- Prefill-dominated runs plateau around 20 tok/s from N=4: prefill serializes
  on the GPU, so extra concurrency mostly queues.

Full table, method and findings: [BENCHMARKS.md](BENCHMARKS.md). Raw output:
[`bench-results/`](bench-results/).

**Run one model server at a time.** An earlier run with a second 30 GB server
resident on the GPU appeared to collapse at N=6 (7.6 tok/s) and ended in a
Metal out-of-memory error. That was contention, not a hardware ceiling; the
solo runs above show no collapse at N=16. The gateway's default `ADMIT=4` is a
conservative setting from that earlier run; raise it if your workload is
decode-heavy and memory allows.

## Pieces

| File | What it does |
|---|---|
| `gateway.py` | OpenAI + Anthropic-compatible reverse proxy. FIFO admission gate (`ADMIT`, default 4) in front of oMLX; queues overflow, streams SSE/JSON through, `/health` + `/metrics`. **Stdlib only, no pip installs.** |
| `serve-omlx-tuned.sh` | Launch oMLX tuned for concurrency: `--memory-guard aggressive`, `--max-concurrent-requests`, `--no-cache` (best for distinct prompts), sane keepalive. |
| `stack.sh` | Start tuned oMLX + gateway together; clients point at `:8080`. |
| `bench_concurrency.py` | Reproduce the benchmarks at any N, direct or via the gateway. |
| `build-sglang-metal.sh`, `sglang-metal/` | Track B: build SGLang with the MLX backend, apply the Qwen3.8 patches, serve on `:30000`. |
| `ollama/serve-ollama-concurrent.sh` | Track C: private Ollama instance on `:11500` with `OLLAMA_NUM_PARALLEL` slots. |

## Quick start

```bash
# 1. Models (once) — MLX builds for oMLX:
hf download mlx-community/Qwen3.8-27B-8bit        # daily driver (~30 GB)
# hf download mlx-community/Qwen3.8-27B-4bit      # faster (~16 GB)

# 2. Bring up the stack (tuned oMLX + gateway):
./stack.sh                    # oMLX :8000 (admit 4) + gateway :8080

# 3. Point any client at the gateway:
#    OpenAI:    base_url = http://127.0.0.1:8080/v1
#    Anthropic: ANTHROPIC_BASE_URL = http://127.0.0.1:8080
```

Watch it work:

```bash
curl -s http://127.0.0.1:8080/metrics | python3 -m json.tool
# {"admit_limit":4,"running":4,"waiting":2,"admitted":31,"completed":29,...}

# args: model, N concurrent, prompt tokens, output tokens, base URL
python3 bench_concurrency.py mlx-community--Qwen3.8-27B-8bit 6 3000 256 http://127.0.0.1:8080
```

## Tuning knobs

Gateway (env): `ADMIT` (in-model limit, default 4), `MAX_QUEUE` (waiting slots
before 503, default 32), `PROXY_PORT` (8080), `UPSTREAM` (`http://127.0.0.1:8000`).

oMLX (`serve-omlx-tuned.sh` env): `ADMIT`, `MEM_TIER` (`safe|balanced|aggressive`),
`SSD_CACHE` (`0`=`--no-cache`, best for many distinct users; `1`=keep the prefix
cache, best when clients share a long system prompt), `INIT_BLOCKS`.

Rule of thumb: set the gateway `ADMIT` and oMLX `--max-concurrent-requests` to
the **same** number (default 4). Raise toward 5 only if you have RAM headroom
and your prompts are short; drop to 3 for very long contexts.

## Mapping the SGLang recipe → Metal

| DGX-Spark / SGLang | Metal / this repo |
|---|---|
| `--max-running-requests 10` | gateway `ADMIT` + oMLX `--max-concurrent-requests` (~4) |
| `--mem-fraction-static 0.95` | `--memory-guard aggressive` |
| FP8 KV cache | (not available in MLX) — smaller model tier instead |
| radix / mamba cache | oMLX paged prefix cache — off by default here for distinct prompts |
| NVFP4 W4A4 | MLX 4-bit / 8-bit quant |
| MTP EAGLE speculative decode | (not available in MLX) |
| chunked prefill 8192 | oMLX continuous batching (built-in) |

Same shape, limited to what the hardware allows.

## Track B: SGLang-native-MLX (patched)

SGLang has an official, build-from-source Apple Silicon path using a native
MLX backend (`SGLANG_USE_MLX=1`). This runs SGLang's own scheduler (radix
cache, chunked prefill, continuous batching) on the Mac instead of a
front-door gate. It shares the MLX runtime with oMLX, so it is bounded by the
same memory bandwidth; the gain comes from better batch packing under
decode-heavy load.

Getting Qwen3.8-27B to serve took one config override and small source patches
(details in [sglang-metal/PATCH-NOTES.md](sglang-metal/PATCH-NOTES.md)):

1. **Hybrid gated-delta-net layers.** The default mamba `extra_buffer` cache is
   CUDA/XPU only; worked around with `--mamba-radix-cache-strategy no_buffer
   --disable-overlap-schedule --page-size 1`.
2. **VLM checkpoint.** The `mlx-community/Qwen3.8-27B-*` builds are vision
   models; `--json-model-override-args '{"language_model_only": true}'` runs
   them text-only without a source change.
3. **MLX backend bugs.** Patches for a mamba stats crash, a missing parent
   init, a CPU/MPS device mismatch at batch size 2 and above, and mamba
   allocator calls on prefix-cache hits under concurrency. All are in
   `sglang-metal/patches/sglang-mlx-qwen38.patch`.

```bash
./build-sglang-metal.sh                                  # clone, build, apply patches
MAX_CONC=16 PORT=30000 ./sglang-metal/serve-sglang-metal.sh
```

## Track C: Ollama (GGUF)

`ollama/serve-ollama-concurrent.sh` starts a private Ollama instance on
`:11500` (leaving a system Ollama on `:11434` alone) with
`OLLAMA_NUM_PARALLEL` slots (`PARALLEL`, default 8) and the local model
`qwen3.8:atomic-q8` (`AtomicChat/Qwen3.8-27B-GGUF:Q8_0`). It is the easiest to
set up and was fully stable, but slower than the MLX engines (see Results).

## Notes

- GGUF builds run under **Ollama** (Track C), not oMLX. You can front an Ollama server with this same gateway (`UPSTREAM=http://127.0.0.1:11434`),
  but Ollama's own parallelism (`OLLAMA_NUM_PARALLEL`) already queues — the
  gateway then mainly adds unified metrics and a hard FIFO cap.
- Never run two model servers at the same time; runtimes fighting over the
  GPU cut prefill ~15× (measured) and can end in a Metal out-of-memory error.
- The Track B scripts assume the repo is checked out at
  `~/Projects/qwen3.8concurent` (the patch path is hard-coded; the SGLang
  source dir can be changed with `BUILD_DIR` / `SGLANG_SRC`).
- Benchmark data and run guides are also published as a Hugging Face dataset:
  [bluehawana/qwen3.8-27b-apple-silicon-concurrency](https://huggingface.co/datasets/bluehawana/qwen3.8-27b-apple-silicon-concurrency).
