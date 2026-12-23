# What the relevance check on every /ask costs

Version 0.2.0 scores the best passage on every `/ask`, also when reranking is skipped. Both
versions ran after each other on one GitHub runner (Intel Xeon Platinum 8573C, 4 CPUs), with
the same 60 questions, 40 seconds per row.
Run: https://github.com/pashaborj1993-byte/grounded-rag/actions/runs/51419017394

Total questions per second (`/search` + `/ask`), averaged over all rows: 0.2.0 handled 55.6,
0.1.0 handled 61.4, so the check costs about 10%.

## 0.2.0, first run

| Concurrent users | Endpoint | Requests/s | p50 ms | p95 ms | p99 ms | Shed (503) | Server compute p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| 10 | `/search` | 41.4 | 86 | 540 | 810 | 0.0% | 17 / 470 |
| 10 | `/ask` | 13.1 | 110 | 530 | 740 | 0.0% | 42 / 370 |
| 50 | `/search` | 41.5 | 820 | 1500 | 1900 | 0.0% | 17 / 400 |
| 50 | `/ask` | 15.7 | 800 | 1500 | 2000 | 0.0% | 41 / 450 |

## 0.1.0

| Concurrent users | Endpoint | Requests/s | p50 ms | p95 ms | p99 ms | Shed (503) | Server compute p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| 10 | `/search` | 49.1 | 66 | 510 | 720 | 0.0% | 17 / 380 |
| 10 | `/ask` | 14.3 | 69 | 540 | 780 | 0.0% | 17 / 470 |
| 50 | `/search` | 44.8 | 790 | 1500 | 1800 | 0.0% | 16 / 460 |
| 50 | `/ask` | 14.5 | 780 | 1400 | 1700 | 0.0% | 17 / 460 |

## 0.2.0, second run

| Concurrent users | Endpoint | Requests/s | p50 ms | p95 ms | p99 ms | Shed (503) | Server compute p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| 10 | `/search` | 42.9 | 89 | 530 | 830 | 0.0% | 18 / 400 |
| 10 | `/ask` | 14.8 | 110 | 520 | 830 | 0.0% | 42 / 380 |
| 50 | `/search` | 39.0 | 900 | 1600 | 1900 | 0.0% | 17 / 450 |
| 50 | `/ask` | 13.8 | 940 | 1600 | 1900 | 0.0% | 43 / 470 |
