import time
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
 

app = FastAPI(title="LLM Inference Gateway")

BACKEND_URL = "http://host.docker.internal:11434"

"""
Client Request
      ↓
FastAPI receives request
      ↓
measure time
      ↓
forward request to Ollama/vLLM
      ↓
receive response
      ↓
record metrics
      ↓
return response
"""

# --- Prometheus metrics ---
REQUEST_COUNT = Counter(
    "gateway_requests_total", "Total requests handled", ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds", "Request latency in seconds", ["endpoint"]
)

# PUT MIDDLEWARE HERE
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()

    response = await call_next(request)

    latency = time.time() - start

    REQUEST_COUNT.labels(
        endpoint=request.url.path,
        status=str(response.status_code)
    ).inc()

    REQUEST_LATENCY.labels(
        endpoint=request.url.path
    ).observe(latency)

    return response


####
@app.get("/health")

async def health():
    """Basic liveness check + check backend is reachable."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{BACKEND_URL}/api/tags")
        backend_ok = resp.status_code == 200
    except Exception:
        backend_ok = False
 
    return {"status": "ok", "backend_reachable": backend_ok}
 
@app.get("/metrics")
async def metrics():
    """Expose Prometheus metrics."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/v1/chat/completions")

async def chat_completions(request: Request):
    """
    Proxy chat requests to Ollama.
 
    Accepts OpenAI-style body:
    {
      "model": "llama3",
      "messages": [{"role": "user", "content": "hi"}],
      "stream": false
    }
 
    Converts to Ollama's /api/chat format and returns the response.
    """
    body = await request.json()
    endpoint = "/v1/chat/completions"
    start = time.time()
 
    ollama_payload = {
        "model": body.get("model", "llama3"),
        "messages": body.get("messages", []),
        "stream": body.get("stream", False),
    }
 
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(f"{BACKEND_URL}/api/chat", json=ollama_payload)
        resp.raise_for_status()
        data = resp.json()
 
        REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.time() - start)
 
        # Reshape Ollama response into an OpenAI-ish shape
        return {
            "model": data.get("model"),
            "choices": [
                {
                    "message": data.get("message", {}),
                    "finish_reason": "stop" if data.get("done") else None,
                }
            ],
            "usage": {
                "prompt_tokens": data.get("prompt_eval_count"),
                "completion_tokens": data.get("eval_count"),
            },
        }
 
    except Exception as e:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.time() - start)
        return JSONResponse(status_code=502, content={"error": str(e)})


