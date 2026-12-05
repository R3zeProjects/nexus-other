# Nexus Other - Distributed Expert Runtime v0.8

A runnable CPU-based, distributed inference runtime. Expert processes can host independent models on different computers; the router sends only the samples needed by a selected expert and preserves output order. This release implements the node and transport subsystem, not a general-purpose LLM or the full collective-learning architecture.

## Source layout

| Module | Responsibility |
|---|---|
| `nexus/expert.py` | Immutable expert weights, SHA-256 model version, local prediction and persistence |
| `nexus/node.py` | Independent multi-expert server, bounded concurrent connections, memory budgets |
| `nexus/transport.py` | Persistent TCP, authenticated binary frames, optional verified TLS, counters |
| `nexus/optimization.py` | Aggregate rate pacing, adaptive batching, lossless compression, replica scoring |
| `nexus/router.py` | Parallel task dispatch, persistent sessions, measured replica preference and failover |
| `nexus/training.py` | Reproducible small neural-network training and model manifest |
| `nexus/__main__.py` | Training, route configuration, node startup and inference commands |
| `tests/test_nodes.py` | Runtime correctness, resource policy, network failures, authentication and TLS tests |
| `cluster_check.py` | End-to-end training and independent-process TCP benchmark |
| `cluster_results.json`, `test_results.txt` | Recorded local verification results |

The original `benchmark.py`, `nexus_runtime.py` and `tests/test_runtime.py` remain available in the repository as the v0.7 baseline. The new package uses a different binary protocol and is intentionally independent of the legacy runtime.

## Installation and verification

Python 3.11+ is recommended; the recorded run used Python 3.13.5 and NumPy 2.3.5 on Linux. Only NumPy is required at runtime. The TLS test requires the `openssl` executable. Install dependencies and run the checks from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python cluster_check.py --epochs 35 --repeats 5
```

The cluster check trains four independent models, starts four separate Python processes, verifies predictions against the same local weights, measures warm request latency and framed bytes, then checks the route-generation and prediction CLI. It does not require multiple physical machines or administrator privileges.

## Deploy on separate computers

Train the models on one computer:

```bash
python -m nexus train --output models --count 4 --epochs 35
```

The output includes one `expert-ID.npz` file per expert, `manifest.json` containing the dimensions and exact model versions, and `sample.npz` for a test prediction. Treat local model files and configuration files as trusted inputs. Copy only the corresponding model file and source package to each expert computer; do not copy all expert weights to every node.

Generate a strong shared authentication key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Set `NEXUS_AUTH_KEY` to that value in each participating shell using the operating system's environment-variable mechanism. Do not store keys in the repository. Example for PowerShell: `$env:NEXUS_AUTH_KEY = '<generated-key>'`. Example for a POSIX shell: `export NEXUS_AUTH_KEY='<generated-key>'`.

For a local test, start four commands in separate terminals:

```bash
python -m nexus serve --expert 0=models/expert-0.npz --port 8001
python -m nexus serve --expert 1=models/expert-1.npz --port 8002
python -m nexus serve --expert 2=models/expert-2.npz --port 8003
python -m nexus serve --expert 3=models/expert-3.npz --port 8004
```

On separate machines use each machine's actual private IPv4 address or resolvable IPv4 hostname. For a trusted encrypted VPN, a node may be started as follows (replace the address):

```bash
python -m nexus serve --host 192.168.10.11 --port 8001 --expert 0=models/expert-0.npz --trusted-network --upload-mbps 100 --download-mbps 100 --workers 2 --weight-mib 64 --activation-mib 32
```

Without `--trusted-network`, non-loopback connections require TLS. For TLS, use `--cert node-cert.pem --private-key node-key.pem` on the server and `--ca ca.pem` on the router. Certificates must match the configured hostnames or IP addresses. The HMAC key is still required. Use only a trusted LAN or encrypted VPN when TLS is disabled. Do not expose this laboratory runtime directly to the public Internet.

On the router computer, generate a route file using the manifest:

```bash
python -m nexus routes --manifest models/manifest.json --endpoint 0=127.0.0.1:8001 --endpoint 1=127.0.0.1:8002 --endpoint 2=127.0.0.1:8003 --endpoint 3=127.0.0.1:8004 --output routes.json
python -m nexus predict --routes routes.json --input models/sample.npz --output predictions.npy
```

Replace the addresses with the actual private addresses for physical deployment. Use `--trusted-network` on the router when using a trusted VPN without TLS. Multiple `--endpoint` entries for the same expert configure replicas. All replicas must serve the same exact model version. Set `--max-rows` when generating the routes to a value no larger than the smallest announced supported batch size on the relevant nodes; the JSON can be edited per endpoint. Multiple `--expert ID=FILE` options on a server allow multiple experts on one machine. One persistent connection per endpoint is shared across its expert IDs.

## Resource and speed configuration

| Setting | Meaning |
|---|---|
| `--upload-mbps`, `--download-mbps` | Independent aggregate application-byte caps, 0 = unlimited, minimum nonzero value 0.01 Mbps |
| `--workers` | Node connection concurrency or router expert dispatch concurrency |
| `--max-rows` | Hard maximum rows per configured batch, also constrained by frame and activation budgets |
| `--target-ms` | Router's advisory batching time window, not a request latency guarantee |
| `--weight-mib` | Node budget for loaded weight arrays |
| `--activation-mib` | Conservative bound on the configured dense activation arrays across workers |
| `--timeout` | Socket I/O timeout; not an overall deadline including rate pacing and retries |
| `--no-compression` | Disable compression for that process |

Unlimited mode does not introduce an artificial transfer ceiling. The OS TCP congestion-control implementation governs the physical connection. The rate limiter paces framed application bytes across all connections of a process; it does not cap Ethernet/TCP/TLS headers, retransmissions, or instantaneous NIC traffic. The receive limiter provides user-space backpressure and cannot prevent kernel buffers from receiving bytes earlier. Configure network QoS separately if a hard wire-rate cap is required.

The router measures end-to-end goodput and adapts batch size. Compression is lossless and selected using measured compression cost and estimated transfer savings; incompressible or fast-link data can remain raw. This is a heuristic, not a guarantee of maximum link utilization. Persistent streams avoid repeated connection setup. Replicas are scored from observed goodput, periodically probed, and temporarily deprioritized after failures. Independent expert groups run in parallel; the same endpoint serializes its requests. Retry applies only to stateless inference. No automatic discovery, training coordination, or global resource management is implemented.

Weight bytes are counted separately from process memory. The configured activation estimate does not include interpreter, BLAS, TCP/TLS buffers, temporary decompression buffers, or allocator overhead. Use OS-level resource limits if a strict RSS or CPU cap is needed. Configure BLAS thread count via `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` before process startup. A node rejects excess connections rather than creating unbounded threads. Model weights are loaded once at startup and validated after loading; untrusted model archives are not supported.

## Verification results

Recorded environment: Python 3.13.5, NumPy 2.3.5, Linux, one physical host, four independent expert processes, 35 training epochs, 4,000 held-out examples, five warm repetitions per mode. The full repository test suite ran 21 tests (15 modular tests and six legacy compatibility tests). The numerical agreement tolerance was `rtol=atol=1e-5`; every mode also preserved all predicted binary classes.

| Mode | Median latency (ms) | Median framed TX bytes | Median framed RX bytes | Accuracy |
|---|---:|---:|---:|---:|
| Local execution | 0.371 | - | - | 89.675% |
| Unlimited, raw | 2.527 | 192408 | 16408 | 89.675% |
| Unlimited, adaptive | 2.369 | 192408 | 16408 | 89.675% |
| 10 Mbps, raw | 156.854 | 193224 | 17224 | 89.675% |
| 10 Mbps, adaptive | 151.895 | 186401 | 16866 | 89.675% |
| 1 Mbps, raw | 1645.099 | 203220 | 27220 | 89.675% |
| 1 Mbps, adaptive | 1578.338 | 196487 | 26914 | 89.675% |

Each expert has 1,796 bytes of FP32 weight arrays. Observed expert process RSS was approximately 94.8-95.1 MiB, including the Python/NumPy runtime. No GPU was used. The network runs were slower than local inference on this small workload. The adaptive mode reduced latency at the configured 10 and 1 Mbps caps in this run; the small difference in unlimited mode should not be interpreted as statistically established acceleration. Timing excludes model training, process startup, and initial connection setup. All samples and measured byte counts are preserved in `cluster_results.json`.

## Scope and known limitations

This version is a complete executable laboratory node subsystem with reproducible tests, not a production service or a general-purpose AI. The physical LAN/WAN, heterogeneous hardware, long-duration load, GPU inference, untrusted peer execution, and large language models have not been verified. Authentication and TLS tests do not establish comprehensive security. The protocol is versioned, verifies HMAC and model version, checks replay sequence numbers within each authenticated server challenge, and bounds compressed and decoded payloads. Application data is not encrypted in trusted-network mode. The runtime has no protection against all denial-of-service cases. Model versions are content hashes, not attestations of correct remote computation. The router uses task labels supplied by the caller rather than a learned classifier. Data Flywheel and shared-backbone training remain research work.
