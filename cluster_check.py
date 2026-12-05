"""Train experts, run isolated node processes, and measure complete TCP inference."""
import argparse
import json
import os
from pathlib import Path
import platform
import secrets
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from nexus.expert import Expert
from nexus.router import Endpoint, Router
from nexus.training import train


def run(epochs=35, repeats=5):
    if repeats < 1:
        raise ValueError('Repeats must be positive')
    key = secrets.token_hex(32)
    env = dict(os.environ, NEXUS_AUTH_KEY=key, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        manifest = train(root, epochs=epochs)
        with np.load(root/'sample.npz', allow_pickle=False) as data:
            x, tasks, y = data['x'], data['t'], data['y']
        models = [Expert.load(root/e['file']) for e in manifest['experts']]
        expected = np.empty(len(x), 'f')
        local_times = []
        for _ in range(repeats):
            start = time.perf_counter()
            for i, m in enumerate(models):
                expected[tasks == i] = m.logits(x[tasks == i])
            local_times.append((time.perf_counter()-start)*1000)
        procs, routes = [], {}
        try:
            for info in manifest['experts']:
                i = info['id']
                p = subprocess.Popen([sys.executable, '-m', 'nexus', 'serve', '--port', '0',
                                      '--expert', f'{i}={root/info["file"]}'], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                procs.append(p)
                # Wait for the process to announce its bound address, with a bounded wait.
                import queue
                import threading
                lines = queue.Queue(1)
                threading.Thread(target=lambda: lines.put(p.stdout.readline()), daemon=True).start()
                announcement = json.loads(lines.get(timeout=15))
                host, port = announcement['address']
                routes[i] = [Endpoint(host, port, bytes.fromhex(info['version']), announcement['experts'][str(i)]['max_rows'])]
            results = {}
            for name, compress, rate, rows in [('unlimited_raw', False, 0, 4096),
                                                ('unlimited_adaptive', True, 0, 4096),
                                                ('limited_10_mbps_raw', False, 10, 4096),
                                                ('limited_10_mbps', True, 10, 4096),
                                                ('limited_1_mbps_raw', False, 1, 4096),
                                                ('limited_1_mbps', True, 1, 4096)]:
                times, sent, received = [], [], []
                with Router(routes, key.encode(), dim=manifest['dim'], upload=rate, download=rate,
                            max_rows=rows, compress=compress) as router:
                    router.predict(x, tasks)  # Exclude first connection setup from warm timings.
                    for _ in range(repeats):
                        before = router.traffic.snapshot()
                        start = time.perf_counter()
                        z = router.predict(x, tasks)
                        times.append((time.perf_counter()-start)*1000)
                        after = router.traffic.snapshot()
                        sent.append(after['sent_bytes']-before['sent_bytes'])
                        received.append(after['received_bytes']-before['received_bytes'])
                        np.testing.assert_allclose(z, expected, rtol=1e-5, atol=1e-5)
                        assert np.array_equal(z > 0, expected > 0)
                results[name] = {'median_ms': statistics.median(times), 'samples_ms': times,
                                 'median_sent_bytes': statistics.median(sent),
                                 'median_received_bytes': statistics.median(received),
                                 'accuracy': float(np.mean((z > 0) == y))}
            command = [sys.executable, '-m', 'nexus', 'routes', '--manifest', str(root/'manifest.json'),
                       '--output', str(root/'routes.json')]
            for i, peers in routes.items():
                for e in peers:
                    command.extend(['--endpoint', f'{i}={e.host}:{e.port}'])
            subprocess.run(command, env=env, capture_output=True, text=True, timeout=15, check=True)
            cli = subprocess.run([sys.executable, '-m', 'nexus', 'predict', '--routes', str(root/'routes.json'),
                                  '--input', str(root/'sample.npz'), '--output', str(root/'prediction.npy')],
                                 env=env, capture_output=True, text=True, timeout=30, check=True)
            np.testing.assert_allclose(np.load(root/'prediction.npy'), expected, rtol=1e-5, atol=1e-5)
            rss = []
            for p in procs:
                try:
                    text = Path(f'/proc/{p.pid}/status').read_text()
                    rss.append(int(next(line.split()[1] for line in text.splitlines() if line.startswith('VmRSS:')))*1024)
                except (OSError, StopIteration, ValueError):
                    rss.append(None)
            return {'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(),
                    'physical_hosts': 1, 'expert_processes': len(procs), 'epochs': epochs, 'repeats': repeats,
                    'samples': len(x), 'local_accuracy': float(np.mean((expected > 0) == y)),
                    'local_median_ms': statistics.median(local_times),
                    'weight_bytes_per_expert': [m.weight_bytes for m in models], 'node_rss_bytes': rss,
                    'measurements': results, 'cli': json.loads(cli.stdout), 'checks': 'PASS'}
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                try:
                    p.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill(); p.communicate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.epochs, args.repeats), indent=2))
