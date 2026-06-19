import time
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from dotenv import load_dotenv 
import os 

load_dotenv()
app = FastAPI(title="LLM Inference Gateway")

BACKEND_URL = os.getenv("BACKEND_URL")


API_KEY = os.getenv("API_KEY")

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
            resp = await client.get(f"{BACKEND_URL}/v1/models")
           # resp = await client.get(f"{BACKEND_URL}/api/tags")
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
    Proxy chat requests to vLLM.

    vLLM already speaks OpenAI's API format, so we just forward
    the request body untouched and pass the response straight back.
    """
    body = await request.json()
    if API_KEY and request.headers.get("x-api-key") != API_KEY:
        return JSONResponse(status_code=401, content={"error": "Invalid or missing API key"})
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(f"{BACKEND_URL}/v1/chat/completions", json=body)
        resp.raise_for_status()
        return resp.json()

    except Exception as e:
        return JSONResponse(status_code=502, content={"error": str(e)})
