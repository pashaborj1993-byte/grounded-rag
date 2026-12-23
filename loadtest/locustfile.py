"""Closed-loop load test: every simulated user sends a question, waits for the answer,
and immediately sends the next one. So ``--users 50`` means 50 queries in flight at all
times, which is much harsher than 50 people typing questions.

    locust -f loadtest/locustfile.py --host http://localhost:8000

Questions are the 60 answerable ones from the evaluation set, so retrieval does real work on every request.
The server-side time (from the response body) is recorded as its own entry, to separate
time spent computing from time spent queueing.
"""

import json
import random
import time
from pathlib import Path

from locust import FastHttpUser, constant, events, tag, task

_ROWS = (Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl").read_text()
QUESTIONS = [q["question"] for q in map(json.loads, _ROWS.splitlines()) if q["answerable"]]


def _server_time(name: str, ms: float) -> None:
    events.request.fire(
        request_type="SERVER", name=name, response_time=ms, response_length=0,
        exception=None, context={}, start_time=time.time(), url=None, response=None,
    )


class RagUser(FastHttpUser):
    wait_time = constant(0)

    @tag("search")
    @task(3)
    def search(self) -> None:
        with self.client.post(
            "/search", json={"query": random.choice(QUESTIONS), "top_k": 5},
            name="/search", catch_response=True,
        ) as r:
            if r.status_code == 200:
                _server_time("/search compute", r.json()["timings_ms"]["total"])
            elif r.status_code == 503:
                r.failure("503 shed")

    @tag("ask")
    @task(1)
    def ask(self) -> None:
        with self.client.post(
            "/ask", json={"question": random.choice(QUESTIONS)}, name="/ask",
            catch_response=True,
        ) as r:
            if r.status_code == 200:
                _server_time("/ask retrieval compute", r.json()["timings_ms"].get("retrieval", 0))
            elif r.status_code == 503:
                r.failure("503 shed")
