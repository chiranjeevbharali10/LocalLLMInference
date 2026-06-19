# Local LLM Inference Server

**Type:** Systems / AI Infrastructure  
**Level:** Intermediate  
**Total Time:** 6–8 weeks (MVP in 1 week, resume-worthy in 3 weeks)

---

## Project Summary

Build a self-hosted LLM inference server from scratch — starting with Ollama for rapid prototyping and progressing to production-grade vLLM with GPU monitoring, quantization benchmarking, and load testing. This project mirrors exactly what AI infra teams build at scale: model serving, throughput tuning, observability, and API routing.

---

## Architecture Overview

```
Client (curl / Open WebUI / Locust)
        │
        ▼
  Nginx Reverse Proxy  (:80)
        │
        ▼
  FastAPI Gateway  (:8000)
    ├── /v1/chat/completions   →  vLLM OpenAI-compatible server (:8001)
    ├── /metrics               →  Prometheus scrape endpoint
    └── /health
        │
        ▼
  vLLM Engine (PagedAttention + Continuous Batching)
    └── GPU (CUDA) — 7B or 13B model (GGUF / GPTQ / AWQ)
        │
        ▼
  Prometheus (:9090) → Grafana (:3000)
```

---

## Phase 1 — MVP (Week 1)

**Goal:** Ollama running a 7B model locally with a web UI and working REST API.

### What you'll build
- Install CUDA drivers + toolkit on Linux
- Pull and serve a 7B model (Llama 3 / Mistral) via Ollama
- Connect Open WebUI as a frontend
- Make raw API calls with `curl` and Python

### Key commands
```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull and run a 7B model
ollama pull llama3
ollama run llama3

# Test the REST API
curl http://localhost:11434/api/generate \
  -d '{"model": "llama3", "prompt": "Explain PagedAttention", "stream": false}'

# Run Open WebUI in Docker
docker run -d -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
```

### Success criteria
- Model responds to prompts in < 5s on GPU
- Open WebUI chat works in browser
- Python script makes API calls and prints responses

---

## Phase 2 — Production Inference (Weeks 2–3)

**Goal:** Switch to vLLM, add Prometheus metrics, understand PagedAttention and continuous batching in practice.

### What you'll build
- vLLM server with OpenAI-compatible API
- FastAPI gateway layer with `/health` and `/metrics`
- Docker Compose setup with GPU passthrough
- Prometheus scraping vLLM metrics
- Grafana dashboard showing tokens/sec, latency p50/p99, GPU utilization

### Key concepts to internalize
| Concept | What it means in practice |
|---|---|
| PagedAttention | KV cache stored in non-contiguous memory blocks — like virtual memory for GPU. Eliminates fragmentation. |
| Continuous batching | Instead of waiting for a full batch, vLLM processes each token step and slots in new requests mid-generation |
| KV cache | Stores attention keys/values per token so they aren't recomputed — tradeoff vs context window size |
| Quantization (GPTQ/AWQ/GGUF) | Reduces model weight precision (FP16 → INT4) to shrink VRAM usage, at a small accuracy cost |

### Docker Compose (core snippet)
```yaml
services:
  vllm:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
    command: >
      --model meta-llama/Meta-Llama-3-8B-Instruct
      --quantization awq
      --max-model-len 4096
      --gpu-memory-utilization 0.90
    ports:
      - "8001:8000"

  prometheus:
    image: prom/prometheus
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
    ports:
      - "9090:9090"

  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
```

### FastAPI gateway (core snippet)
```python
from fastapi import FastAPI, Request
import httpx

app = FastAPI()
VLLM_URL = "http://vllm:8000"

@app.post("/v1/chat/completions")
async def proxy_chat(request: Request):
    body = await request.json()
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(f"{VLLM_URL}/v1/chat/completions", json=body)
    return resp.json()

@app.get("/health")
async def health():
    return {"status": "ok"}
```

### Key metrics to track in Grafana
- `vllm:num_requests_running` — active concurrent requests
- `vllm:gpu_cache_usage_perc` — KV cache utilization
- `vllm:request_success_total` — throughput (req/s)
- `vllm:e2e_request_latency_seconds` — p50/p95/p99 latency
- GPU VRAM usage via `nvidia_smi_memory_used_bytes`

### Success criteria
- vLLM serves requests through FastAPI
- Prometheus scrapes metrics every 15s
- Grafana shows live tokens/sec graph
- Can explain what PagedAttention does from memory

---

## Phase 3 — Advanced (Weeks 4–8)

**Goal:** Quantization comparison benchmarks, multi-model routing, and load testing.

### What you'll build

#### 3a. Quantization Benchmark Suite
Compare the same model (e.g., Llama 3 8B) in multiple formats:

| Format | VRAM | Speed | Quality |
|---|---|---|---|
| FP16 (base) | ~16 GB | baseline | best |
| GPTQ INT4 | ~5 GB | 1.5–2x faster | ~98% |
| AWQ INT4 | ~5 GB | 1.5–2x faster | slightly better than GPTQ |
| GGUF Q4_K_M | ~5 GB | CPU-friendly | good |

Measure: tokens/sec, time-to-first-token, perplexity on a fixed prompt set.

#### 3b. Multi-model Router
```
FastAPI Router
  ├── /v1/fast    → Llama 3 8B AWQ  (speed-optimized)
  ├── /v1/quality → Llama 3 70B FP16 (quality-optimized)
  └── /v1/auto    → routes based on prompt length / request metadata
```

#### 3c. Load Testing with Locust
```python
from locust import HttpUser, task

class LLMUser(HttpUser):
    @task
    def chat(self):
        self.client.post("/v1/chat/completions", json={
            "model": "llama3",
            "messages": [{"role": "user", "content": "Write a haiku about GPUs"}],
            "max_tokens": 100
        })
```

Run: `locust -f locustfile.py --host http://localhost:8000`  
Target: sustain 20+ concurrent users at p99 < 5s.

#### 3d. Nginx Rate Limiting + Auth
```nginx
limit_req_zone $binary_remote_addr zone=llm:10m rate=10r/m;

server {
    location /v1/ {
        limit_req zone=llm burst=5 nodelay;
        proxy_pass http://fastapi:8000;
    }
}
```

### Success criteria
- Benchmark table comparing ≥ 3 quantization formats
- System sustains 20 concurrent requests without OOM
- Locust report showing p50/p99 latency curves
- Nginx blocks >10 req/min per IP

---

## Tech Stack

| Component | Tool | Why |
|---|---|---|
| Model runtime | Ollama (MVP) → vLLM (prod) | Ollama = fast start; vLLM = real throughput |
| Container | Docker + nvidia-container-toolkit | GPU passthrough |
| API gateway | FastAPI + Python | Lightweight, async, OpenAI-compatible |
| Observability | Prometheus + Grafana | Industry standard for infra metrics |
| Reverse proxy | Nginx | Rate limiting, TLS termination |
| Frontend | Open WebUI | ChatGPT-like UI for local models |
| Load testing | Locust | Python-native, realistic user simulation |
| Quantization | AutoGPTQ / AutoAWQ / llama.cpp | Compare tradeoffs across formats |

---

## Hardware Requirements

| Tier | GPU | Can run |
|---|---|---|
| Minimum | 8 GB VRAM (RTX 3070 / 4060) | 7B model in INT4 |
| Comfortable | 16 GB VRAM (RTX 3090 / 4080) | 7B FP16, 13B INT4 |
| Ideal | 24 GB VRAM (RTX 4090 / A10G) | 13B FP16, 70B INT4 |
| Cloud alt | RunPod / Lambda Labs A100 | Any model, pay-per-hour |

No GPU? Use RunPod (~$0.50/hr for RTX 4090) for Phase 2/3 and develop locally with Ollama.

---

## Interview Questions This Enables

**PagedAttention**  
> "KV cache in traditional inference is allocated contiguously and statically — you waste VRAM because you pre-allocate for the max sequence length. PagedAttention treats the KV cache like virtual memory: non-contiguous pages allocated on demand. This eliminates fragmentation and lets vLLM fit 3–5x more concurrent requests in the same VRAM."

**Quantization tradeoffs**  
> "INT4 quantization cuts VRAM roughly 4x vs FP16. AWQ preserves outlier weights using a per-channel scale factor, so quality degradation is minimal — usually <2% on MMLU. GGUF is CPU-friendly because llama.cpp can run it on RAM with partial GPU offload. I benchmarked these and the real-world accuracy difference between GPTQ and AWQ was under 1% on my test prompts, but AWQ was 8% faster on token generation."

**Concurrent inference**  
> "Continuous batching is the key. Naive batching waits for a full batch before starting, wasting GPU cycles. vLLM processes one token-generation step at a time across all active requests and dynamically adds new requests at each step. Combined with PagedAttention, this keeps GPU utilization near 90% even under variable load."

**Scaling beyond one GPU**  
> "Two strategies: tensor parallelism splits the model weights across GPUs (needed for 70B+ models), and pipeline parallelism splits layers. For horizontal scaling, you run multiple vLLM instances behind Nginx upstream with least_conn balancing. I'd add a Redis queue in front for request buffering if traffic is spiky."

---

## Useful Resources

### Video Tutorials
- [Learn Ollama in 15 Minutes](https://www.youtube.com/watch?v=UtSSMs6ObqY) — fast hands-on start
- [vLLM: Easily Deploying & Serving LLMs](https://www.youtube.com/watch?v=q5IF2PHA5SA) — practical vLLM walkthrough
- [Understanding vLLM with a Hands-On Demo](https://www.youtube.com/watch?v=qdPkA5mxLhg) — deep dive with live demo
- [vLLM Serving Tutorial: High-Performance Inference](https://www.youtube.com/watch?v=WBqjB4UMXXE) — production patterns

### Courses
- [Fast & Efficient LLM Inference with vLLM — DeepLearning.AI](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm) ← **Start here for structured learning**

### Docs & Reading
- [vLLM Official Docs](https://docs.vllm.ai)
- [Ollama GitHub](https://github.com/ollama/ollama)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- [Open WebUI Docs](https://docs.openwebui.com)

---

## Resume Bullets (copy when done)

```
• Built self-hosted LLM inference server with vLLM (PagedAttention, continuous batching),
  serving Llama 3 8B at 45 tokens/sec on a single RTX 4090 via Docker + GPU passthrough

• Benchmarked AWQ vs GPTQ vs FP16 quantization across latency, throughput, and perplexity;
  achieved 3.8x VRAM reduction with <2% quality degradation using AWQ INT4

• Instrumented vLLM with Prometheus + Grafana, tracking p50/p99 latency, KV cache
  utilization, and tokens/sec under 20-user Locust load test

• Implemented FastAPI gateway with Nginx rate limiting and multi-model routing;
  sustained 95th-percentile latency under 4s at 20 concurrent users
```
