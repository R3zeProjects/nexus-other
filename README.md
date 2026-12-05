# Nexus Other - Distributed AI v0.7

A laboratory prototype of distributed neural-network experts. The research goal is to outperform monolithic dense models at comparable prediction quality while accounting for total resource costs.

## Reproduction

Python 3 and NumPy 2.3.5 (the version specified for the original experiment).

```bash
python -m pip install numpy==2.3.5
python benchmark.py --epochs 35
```

## Previously reported benchmark results

Three random seeds (11, 23, 37), 8,000 training examples and 4,000 separate test examples per scenario and seed. The router receives the known task label. This is a synthetic binary classification benchmark, not an LLM benchmark.

| Metric | Large dense | Small dense | Four experts |
|---|---:|---:|---:|
| Total parameters | 1783 | 451 | 1796 |
| Active parameters | 1783 | 451 | 449 |
| MACs per example | 1683 | 425 | 416 |
| Specialized tasks, mean accuracy | 90.2083% | 89.8667% | 90.2167% |
| Shared patterns, mean accuracy | 94.725% | 92.7083% | 89.6833% |
| Local batch of 128 examples, median latency (ms) | 0.023004 | 0.013751 | 0.035953 |

TCP loopback, 128 examples, seed 11, median of five repetitions:

| Mode | Requests | Payload bytes | Latency (ms) |
|---|---:|---:|---:|
| Broadcast | 512 | 26624 | 57.421 |
| Routed | 128 | 6656 | 11.994 |
| Batch | 4 | 6656 | 0.514 |

The benchmark includes checks for identical binary predictions and numerical agreement of logits with atol=rtol=1e-5. Process startup and training are excluded from the TCP timing. Protocol overhead is excluded from payload byte counts.

The numbers above are retained from the original project documentation; they were not independently reproduced during the history rewrite. Run the benchmark to obtain a fresh report. The comparison does not cover learned routing, network security, separate physical computers, GPU execution, real WAN links, or LLMs.

## Next iteration: v0.8

1. Introduce a shared trainable backbone and specialized residual adapters; compare against dense models and independent experts under matched total and active parameter budgets.
2. Train a task router and evaluate routing errors.
3. Dispatch independent expert requests concurrently, collect responses asynchronously, and implement bounded queues and timeouts.
4. Deploy separate expert servers across two and four trusted computers, using authenticated encrypted channels, bounded message formats, and model version checks.
5. Compare local execution, TCP loopback, and physical LAN execution across model sizes, workloads, and network delays.
6. Measure p50/p95/p99 latency, RAM/VRAM, MACs, training cost, energy, payload traffic, and total network traffic.
7. Test a preliminary threshold of 97% relative quality retention, then pursue quality parity and superiority at lower resource cost.

Physical distributed inference, the shared backbone, and the Data Flywheel are not implemented yet. The reported results on shared patterns are worse than the dense baseline, and local dense inference is faster. Statistical superiority in prediction accuracy has not been established.
