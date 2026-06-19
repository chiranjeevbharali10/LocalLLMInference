# Local LLM Inference Server

A self-hosted LLM inference server: FastAPI gateway → vLLM (PagedAttention + continuous batching) → Prometheus + Grafana for observability, with Nginx handling rate limiting at the edge.

Built as a hands-on systems project to understand how production LLM inference actually works — not the ML math, but the deployment, optimization, and operational side: GPU memory management, request batching, observability, and load testing.

---

## Architecture

```
Client (curl / Locust)
        │
        ▼
   Nginx (:80)              ← rate limiting (10 req/min/IP), single entry point
        │
        ▼
   FastAPI Gateway (:8000)   ← API key auth, Prometheus metrics middleware
        │
        ▼
   vLLM (:8001)              ← PagedAttention + continuous batching
        │
        ▼
   GPU (CUDA) — Qwen2.5-1.5B-Instruct

Prometheus (:9090) scrapes both the gateway and vLLM directly
Grafana (:3000) visualizes request rate, latency, and vLLM internals
```

Gateway, Nginx, Prometheus, and Grafana run in Docker Compose. vLLM runs as a host process rather than in a container — on a 6GB laptop GPU there isn't headroom to spare on Docker's GPU passthrough overhead, so this kept things both simpler and more reliable. (Containerizing vLLM with `--gpus all` is a documented next step for hardware with more VRAM.)

---

## Why these choices

**Ollama → vLLM.** Started with Ollama for a fast MVP (model serving + chat UI in under an hour). Switched to vLLM once the gateway and metrics pipeline were working, since vLLM is what's actually used in production inference — it exposes an OpenAI-compatible API natively and implements PagedAttention and continuous batching, which Ollama abstracts away.

**Host process, not containerized, for vLLM.** With only 6GB of VRAM, every megabyte matters. Running vLLM directly on the host (in a conda environment) avoids Docker's GPU passthrough overhead and made debugging VRAM issues far more direct — `nvidia-smi` reflects exactly what's loaded, with nothing hidden inside a container's view of the GPU.

**Qwen2.5-1.5B-Instruct as the primary model.** Chosen specifically for the 6GB VRAM constraint. An 8B model in FP16 needs roughly 16GB; even INT4-quantized it's tight on this card. A 1.5B model leaves comfortable headroom for vLLM's KV cache while still producing coherent, useful output — and let the project focus on infrastructure rather than fighting for GPU memory.

---

## What's running

| Service | Role | Where |
|---|---|---|
| `gateway` | FastAPI proxy: API key check, request/latency metrics, forwards to vLLM | Docker |
| `nginx` | Rate limiting (10 req/min/IP, burst 5), single entry point on port 80 | Docker |
| `prometheus` | Scrapes `/metrics` from both the gateway and vLLM every 5s | Docker |
| `grafana` | Dashboards for request rate, latency percentiles, vLLM internals | Docker |
| `vllm` | Model serving — PagedAttention, continuous batching, OpenAI-compatible API | Host process |

---

## Key concepts (in my own words)

**PagedAttention.** Traditional KV cache allocates one contiguous memory block per request, sized for the maximum possible sequence length — wasting memory whenever the actual output is shorter. PagedAttention instead splits the KV cache into fixed-size blocks (like OS virtual memory pages) and keeps a block table per sequence mapping logical token positions to physical blocks scattered anywhere in GPU memory. Memory is only allocated as a sequence actually grows, so far less VRAM is wasted — meaning more sequences fit in memory at once, which directly increases throughput.

**Continuous batching.** Naive (static) batching waits for an entire batch to finish before starting the next one — if one request finishes early, its GPU slot sits idle until the slowest request in the batch completes. Continuous batching operates at the level of individual decode steps: at every token-generation step, the scheduler drops any sequence that just finished and immediately slots in a new waiting request, with no idle time and no batch boundary.

---

## Load test results

Tested with Locust against the gateway directly (bypassing Nginx rate limiting), at increasing concurrency:

| Concurrent users | Requests | Failures | Median | p95 | p99 |
|---|---|---|---|---|---|
| 5 | 36 | 0 | 350ms | 430ms | 640ms |
| 30 | 379 | 0 | 390ms | 530ms | 610ms |
| 50 | 810 | 0 | 450ms | 600ms | 710ms |

Zero failures up to 50 concurrent users, with p99 latency rising only 11% (640ms → 710ms) despite a 10x increase in concurrency — evidence that vLLM's continuous batching is absorbing additional load rather than queueing it serially.

An attempt to push to ~8,000 concurrent users found the system's actual breaking point: host system RAM (97% utilized), not GPU VRAM or vLLM itself. Full writeup in [`BENCHMARKS.md`](./BENCHMARKS.md).

---

## Running it locally

**1. Start vLLM** (in a Python environment with vLLM installed):
```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --port 8001 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096
```

**2. Copy `.env.example` to `.env`** and fill in real values:
```bash
cp .env.example .env
```

**3. Start the rest of the stack:**
```bash
docker compose up --build
```

**4. Test it:**
```bash
curl http://localhost/v1/chat/completions \
  -H "x-api-key: <your API_KEY from .env>" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"hey"}]}'
```

**5. Check dashboards:**
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (login from `.env`)

**6. Load test:**
```bash
pip install locust
locust -f locustfile.py --host http://localhost:8000
# open http://localhost:8089
```

---

## Hardware this was built and tested on

NVIDIA RTX 4050 Laptop GPU, 6GB VRAM, 15.6GB system RAM, WSL2 on Windows. Every design decision above (host-process vLLM, small model choice, conservative `gpu-memory-utilization`) is a direct consequence of these constraints — and is documented as such, rather than presented as the only valid approach.

---

## What's next

- Quantization comparison (FP16 vs GPTQ vs AWQ) for a fixed model, measuring VRAM and tokens/sec tradeoffs
- Multi-model routing (`/v1/fast`, `/v1/quality`, `/v1/auto`) — documented as a pattern but not fully built out due to VRAM constraints on running two models simultaneously
- Containerized vLLM with GPU passthrough, for environments with more VRAM headroom
