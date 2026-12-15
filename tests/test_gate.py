import asyncio
import time

import pytest

from grounded_rag.gate import InferenceGate, Overloaded


def _slow(x):
    time.sleep(0.05)
    return x


def test_limits_concurrency_and_returns_results():
    async def go():
        gate = InferenceGate(concurrency=2, max_queue=10, queue_timeout_s=5)
        peak = 0

        async def watch():
            nonlocal peak
            for _ in range(20):
                peak = max(peak, gate.running)
                await asyncio.sleep(0.01)

        results, _ = await asyncio.gather(
            asyncio.gather(*(gate.run(_slow, i) for i in range(6))), watch()
        )
        return results, peak

    results, peak = asyncio.run(go())
    assert results == list(range(6))
    assert peak <= 2


def test_rejects_when_queue_is_full():
    async def go():
        gate = InferenceGate(concurrency=1, max_queue=1, queue_timeout_s=5)
        return await asyncio.gather(*(gate.run(_slow, i) for i in range(4)), return_exceptions=True)

    out = asyncio.run(go())
    assert sum(isinstance(x, Overloaded) for x in out) >= 2


def test_rejects_after_queue_timeout():
    async def go():
        gate = InferenceGate(concurrency=1, max_queue=10, queue_timeout_s=0.01)
        return await asyncio.gather(gate.run(_slow, 1), gate.run(_slow, 2), return_exceptions=True)

    out = asyncio.run(go())
    assert out[0] == 1 and isinstance(out[1], Overloaded)


def test_api_returns_503_with_retry_after(client):
    client.app.state.gate.max_queue = 0
    r = client.post("/search", json={"query": "x"})
    assert r.status_code == 503 and r.headers["retry-after"] == "1"
    assert "rag_inference_rejected_total 1" in client.get("/metrics").text


@pytest.mark.parametrize("path", ["/healthz", "/metrics"])
def test_ops_endpoints(client, path):
    assert client.get(path).status_code == 200
