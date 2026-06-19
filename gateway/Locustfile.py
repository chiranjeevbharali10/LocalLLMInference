"""
Load test for the LLM gateway.

Run with:
    locust -f locustfile.py --host http://localhost:8000

Then open http://localhost:8089 in your browser to start a test
(set number of users and spawn rate there).
"""

from locust import HttpUser, task, between

API_KEY = "dev-secret-key"  # must match your .env


class LLMUser(HttpUser):
    # Wait 1-3 seconds between requests, like a real user
    wait_time = between(1, 3)

    @task
    def chat(self):
        self.client.post(
            "/v1/chat/completions",
            headers={"x-api-key": API_KEY},
            json={
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "messages": [{"role": "user", "content": "Write a haiku about GPUs"}],
                "max_tokens": 100,
            },
        )

    @task(1)  # runs less often than chat
    def health_check(self):
        self.client.get("/health")
