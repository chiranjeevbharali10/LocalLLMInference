# Load Test Results

**Setup:** FastAPI gateway → vLLM (Qwen2.5-1.5B-Instruct) on NVIDIA RTX 4050 Laptop GPU (6GB VRAM), `--max-model-len 4096`, `--gpu-memory-utilization 0.85`. Tested with Locust against the gateway directly (port 8000), bypassing Nginx rate limiting.

## Results

| Concurrent Users | Requests | Failures | Median (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| 5  | 36  | 0 | 350 | 430 | 640 |
| 30 | 379 | 0 | 390 | 530 | 610 |
| 50 | 810 | 0 | 450 | 600 | 710 |

**Zero failures across all tested loads up to 50 concurrent users.** Latency degrades gracefully — p99 only rose from 640ms to 710ms (+11%) despite a 10x increase in concurrent users (5 → 50), demonstrating that vLLM's continuous batching is effectively absorbing additional load rather than queueing it serially.

## Breaking point

An initial test accidentally ramped to ~8,000+ concurrent users. At that scale:
- p95/p99 latency rose to 30+ seconds
- System RAM hit 97% utilization (15.1/15.6 GB) — **the bottleneck was host RAM, not GPU VRAM or vLLM itself**
- GPU dedicated memory remained stable at ~5.7/6.0 GB (vLLM's reserved allocation), GPU utilization dropped to 0% (idle, waiting on queued requests)
- The host machine required a restart to recover

**Conclusion:** on this hardware (6GB VRAM, 15.6GB system RAM), the realistic serving ceiling is well above 50 concurrent users but far below 8,000 — the limiting resource at extreme scale is host RAM (likely from connection/greenlet overhead in the load generator itself, combined with Docker + WSL2 overhead), not GPU compute or memory. A production deployment would need either more system RAM, a load balancer distributing across multiple inference nodes, or a properly resourced load-generation host separate from the system under test.

## Lessons learned
- A failing request that returns in ~2ms instead of hundreds of ms is a strong signal of rejection before reaching the model (e.g. auth failure), not a real backend failure — worth checking immediately rather than assuming the backend is fast.
- Load generators (Locust) should run on hardware separate from the system under test, especially as concurrency scales into the thousands — otherwise you're measuring the combined limits of both systems, not just the server being tested.
