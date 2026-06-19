# LLM Inference Server — Todo List

---

## PHASE 1 — MVP (Week 1)
> Goal: Ollama + 7B model + Open WebUI running locally

### Environment Setup
- [ ] Install Ubuntu 22.04 (or verify existing Linux install)
- [ ] Install NVIDIA drivers: `ubuntu-drivers autoinstall`
- [ ] Verify GPU is visible: `nvidia-smi`
- [ ] Install CUDA Toolkit 12.x from developer.nvidia.com
- [ ] Install Docker Engine + Docker Compose
- [ ] Install nvidia-container-toolkit and restart Docker
- [ ] Verify Docker can see GPU: `docker run --gpus all nvidia/cuda:12.0-base nvidia-smi`

### Ollama Setup
- [ ] Install Ollama: `curl -fsSL https://ollama.com/install.sh | sh`
- [ ] Pull Llama 3 8B: `ollama pull llama3`
- [ ] Run model and get a response in terminal
- [ ] Test REST API with curl: `POST /api/generate`
- [ ] Write a 20-line Python script that calls the API and prints the response

### Open WebUI
- [ ] Run Open WebUI with Docker (port 3000)
- [ ] Connect it to Ollama backend (localhost:11434)
- [ ] Have a full conversation in the browser UI
- [ ] Screenshot for documentation

### Phase 1 Checkpoint ✓
- [ ] Can answer: "What is Ollama doing when I run `ollama run llama3`?"
- [ ] Can make API calls from Python
- [ ] UI is working in browser

---

## PHASE 2 — Production Inference (Weeks 2–3)
> Goal: vLLM + FastAPI + Prometheus + Grafana

### vLLM Setup
- [ ] Install vLLM: `pip install vllm`
- [ ] Start vLLM OpenAI-compatible server on port 8001
- [ ] Test with `curl` using the `/v1/chat/completions` endpoint
- [ ] Read the vLLM docs on PagedAttention (write 3-sentence summary in your own words)
- [ ] Understand continuous batching — draw a diagram for yourself

### Docker Compose
- [ ] Write `docker-compose.yml` with: vLLM, Prometheus, Grafana
- [ ] Add `--gpus all` / `runtime: nvidia` to vLLM container
- [ ] Confirm all services start with `docker compose up -d`
- [ ] Verify vLLM is reachable from other containers by name

### FastAPI Gateway
- [ ] Create `gateway/main.py` with FastAPI
- [ ] Add `/v1/chat/completions` proxy route to vLLM
- [ ] Add `/health` endpoint
- [ ] Add `/metrics` endpoint (Prometheus format)
- [ ] Add gateway container to Docker Compose

### Prometheus + Grafana
- [ ] Write `prometheus.yml` scrape config targeting vLLM `/metrics`
- [ ] Confirm Prometheus is scraping (check targets page at :9090)
- [ ] Create Grafana data source pointing to Prometheus
- [ ] Build dashboard with panels:
  - [ ] Tokens per second (throughput)
  - [ ] Request latency p50 / p99
  - [ ] KV cache utilization %
  - [ ] Active requests
  - [ ] GPU memory used (VRAM)

### Nginx
- [ ] Write `nginx.conf` proxying `/v1/` to FastAPI
- [ ] Add Nginx service to Docker Compose
- [ ] Test that all requests go through Nginx → FastAPI → vLLM pipeline

### Phase 2 Checkpoint ✓
- [ ] Full stack running end-to-end in Docker Compose
- [ ] Grafana shows live metrics during a burst of requests
- [ ] Can answer all 5 interview questions from the project README confidently

---

## PHASE 3 — Advanced (Weeks 4–8)
> Goal: quantization benchmarks, multi-model routing, load testing

### Quantization Benchmarks
- [ ] Install AutoGPTQ and AutoAWQ
- [ ] Serve Llama 3 8B in FP16 — record tokens/sec and VRAM
- [ ] Quantize to GPTQ INT4 — record tokens/sec and VRAM
- [ ] Quantize to AWQ INT4 — record tokens/sec and VRAM
- [ ] Pull GGUF Q4_K_M via llama.cpp or Ollama — record tokens/sec
- [ ] Run a fixed 50-prompt eval set on each format
- [ ] Build a markdown comparison table (format / VRAM / tok/s / quality)
- [ ] Write 200-word summary of your findings

### Multi-model Router
- [ ] Add a second vLLM instance (different model or quantization)
- [ ] Add routing logic in FastAPI: `/v1/fast`, `/v1/quality`, `/v1/auto`
- [ ] `/v1/auto` routes based on prompt length (< 200 tokens → fast, else → quality)
- [ ] Test all three routes

### Load Testing with Locust
- [ ] Install Locust: `pip install locust`
- [ ] Write `locustfile.py` with a chat task
- [ ] Run: 5 users → 10 → 20 → 50 users, record p50/p99 at each level
- [ ] Find your system's breaking point (latency spikes or OOM)
- [ ] Screenshot Locust report + Grafana during peak load

### Nginx Rate Limiting
- [ ] Add `limit_req_zone` directive to nginx.conf
- [ ] Test that 11th request per minute gets 429
- [ ] Add basic API key check header validation in FastAPI

### Documentation
- [ ] Write a `README.md` with architecture diagram
- [ ] Write a `BENCHMARKS.md` with quantization results table
- [ ] Add a `docker-compose.yml` with comments explaining each service
- [ ] Push everything to GitHub with a clear commit history

### Phase 3 Checkpoint ✓
- [ ] GitHub repo is public and looks clean
- [ ] Benchmark table is in the repo
- [ ] Locust report screenshot is in the repo
- [ ] You can walk through the whole system in a 5-minute verbal explanation

---

## Interview Prep (Ongoing — start Week 2)

- [ ] Explain PagedAttention without looking at notes (< 90 seconds)
- [ ] Explain continuous batching vs naive batching
- [ ] Explain KV cache: what is it, why does it matter, what's the tradeoff with context length
- [ ] Walk through your quantization benchmark findings
- [ ] Explain how you'd scale this to 10 GPUs
- [ ] Draw the full architecture from memory

---

## Hardware / Accounts Checklist

- [ ] Confirm GPU and VRAM: `nvidia-smi` (note model + VRAM)
- [ ] Create Hugging Face account and accept Llama 3 license
- [ ] (Optional) Create RunPod account for cloud GPU access
- [ ] Create GitHub repo: `llm-inference-server`

---

## Requirements

### System
```
OS:         Ubuntu 22.04 LTS
GPU:        NVIDIA GPU with ≥8 GB VRAM (RTX 3070 / 3090 / 4080 / 4090 recommended)
CUDA:       12.x
RAM:        ≥16 GB system RAM
Disk:       ≥100 GB free (models are 4–16 GB each)
```

### Python packages
```
vllm
fastapi
uvicorn[standard]
httpx
prometheus-client
locust
torch  (auto-installed with vllm)
transformers
auto-gptq
autoawq
```

### Docker images
```
vllm/vllm-openai:latest
prom/prometheus:latest
grafana/grafana:latest
nginx:alpine
ghcr.io/open-webui/open-webui:main
nvidia/cuda:12.0-base  (for testing)
```

---

## Video Watch List (in order)

| # | Video | When to watch |
|---|---|---|
| 1 | [Learn Ollama in 15 Minutes](https://www.youtube.com/watch?v=UtSSMs6ObqY) | Phase 1, Day 1 |
| 2 | [vLLM Beginner's Guide](https://www.youtube.com/watch?v=ij-Gj6fXLe0) | Before Phase 2 |
| 3 | [vLLM: Easily Deploying & Serving LLMs](https://www.youtube.com/watch?v=q5IF2PHA5SA) | Phase 2, Day 1 |
| 4 | [Understanding vLLM with a Hands-On Demo](https://www.youtube.com/watch?v=qdPkA5mxLhg) | Phase 2, after setup |
| 5 | [vLLM Serving Tutorial: High-Performance Inference](https://www.youtube.com/watch?v=WBqjB4UMXXE) | Phase 2, advanced tuning |
| 6 | [DeepLearning.AI — Fast & Efficient LLM Inference](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm) | Phase 2–3, structured course |
