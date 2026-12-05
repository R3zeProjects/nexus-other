"""Synthetic neural-network and TCP expert benchmark. Not an LLM benchmark."""
import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import Client, Listener
import os
import statistics
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

D, N, H = 12, 4, 32
SEEDS = (11, 23, 37)


class MLP:
    def __init__(self, d, h, seed):
        rng = np.random.default_rng(seed)
        self.p = [rng.normal(0, d**-0.5, (d, h)).astype('f'),
                  np.zeros(h, 'f'), rng.normal(0, h**-0.5, h).astype('f'),
                  np.zeros(1, 'f')]

    def logits(self, x):
        w, b, v, c = self.p
        return np.maximum(x @ w + b, 0) @ v + c

    def fit(self, x, y, seed, epochs):
        rng = np.random.default_rng(seed)
        m = [np.zeros_like(p) for p in self.p]
        v = [np.zeros_like(p) for p in self.p]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(y))
            for i in range(0, len(y), 128):
                j = order[i:i+128]
                a = x[j]
                w, b, u, c = self.p
                h = np.maximum(a @ w + b, 0)
                z = h @ u + c
                delta = (1/(1+np.exp(-np.clip(z, -40, 40)))-y[j])/len(j)
                dh = delta[:, None]*u*(h > 0)
                g = [a.T @ dh, dh.sum(0), h.T @ delta,
                     np.array([delta.sum()], dtype='f')]
                step += 1
                for p, mi, vi, gi in zip(self.p, m, v, g):
                    mi *= .9; mi += .1*gi
                    vi *= .999; vi += .001*gi**2
                    p -= .003*(mi/(1-.9**step))/(np.sqrt(vi/(1-.999**step))+1e-8)

    @property
    def params(self):
        return sum(p.size for p in self.p)


def data(seed, shared):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(N, D, 8)).astype('f')
    v = rng.normal(size=(N, 8)).astype('f')
    if shared:
        w[:] = w[0]; v[:] = v[0]
    def sample(n):
        t = rng.permutation(np.tile(np.arange(N), n//N))
        x = rng.normal(size=(n, D)).astype('f')
        y = (np.einsum('ni,ni->n', np.tanh(np.einsum('nd,ndh->nh', x, w[t])), v[t]) > 0).astype('f')
        return x, t, y
    return sample(8000), sample(4000)


def dense_input(x, t):
    return np.concatenate((x, np.eye(N, dtype='f')[t]), axis=1)


def routed(models, x, t):
    z = np.empty(len(t), 'f')
    for i, model in enumerate(models):
        j = np.flatnonzero(t == i)
        if len(j):
            z[j] = model.logits(x[j])
    return z


def worker(model, pipe):
    with Listener(('127.0.0.1', 0), authkey=mp.current_process().authkey) as server:
        pipe.send(server.address); pipe.close()
        with server.accept() as conn:
            while True:
                raw = conn.recv_bytes(16*1024*1024)
                if not raw:
                    break
                x = np.frombuffer(raw, dtype='<f4').reshape(-1, D)
                conn.send_bytes(model.logits(x).astype('<f4').tobytes())


def tcp_test(models, x, t):
    ctx = mp.get_context('spawn')
    procs, conns = [], []
    try:
        for model in models:
            r, s = ctx.Pipe(False)
            p = ctx.Process(target=worker, args=(model, s)); p.start(); procs.append(p); s.close()
            if not r.poll(10):
                raise TimeoutError('worker startup')
            addr = r.recv(); r.close()
            conns.append(Client(addr, authkey=mp.current_process().authkey))
        def execute(mode):
            z = np.empty(len(t), 'f'); calls = 0; payload = 0
            start = time.perf_counter()
            if mode == 'batch':
                groups = [(i, np.flatnonzero(t == i)) for i in range(N)]
            elif mode == 'routed':
                groups = [(int(t[j]), [j]) for j in range(len(t))]
            else:
                groups = [(i, [j]) for j in range(len(t)) for i in range(N)]
            for i, j in groups:
                if len(j) == 0:
                    continue
                raw = x[j].astype('<f4').tobytes()
                conns[i].send_bytes(raw)
                if not conns[i].poll(10):
                    raise TimeoutError('expert response')
                answer = conns[i].recv_bytes()
                values = np.frombuffer(answer, dtype='<f4')
                if mode != 'broadcast' or i == t[j[0]]:
                    z[j] = values
                calls += 1; payload += len(raw)+len(answer)
            elapsed = time.perf_counter()-start
            np.testing.assert_allclose(z, routed(models, x, t), atol=1e-5, rtol=1e-5)
            assert np.array_equal(z > 0, routed(models, x, t) > 0)
            return {'calls': calls, 'payload_bytes': payload, 'elapsed_ms': round(elapsed*1000, 3)}
        results = {}
        for mode in ('broadcast', 'routed', 'batch'):
            samples = [execute(mode) for _ in range(5)]
            results[mode] = dict(samples[0], elapsed_ms=statistics.median(s['elapsed_ms'] for s in samples),
                                 samples_ms=[s['elapsed_ms'] for s in samples])
        return results
    finally:
        for c in conns:
            try:
                c.send_bytes(b'')
            except OSError:
                pass
            c.close()
        for p in procs:
            p.join(3)
            if p.is_alive():
                p.terminate(); p.join()


def run(epochs):
    results = []
    for shared in (False, True):
        for seed in SEEDS:
            (x,t,y), (xt,tt,yt) = data(seed, shared)
            full, small = MLP(D+N, 99, seed+100), MLP(D+N, 25, seed+200)
            experts = [MLP(D, H, seed+300+i) for i in range(N)]
            full.fit(dense_input(x,t), y, seed+1, epochs)
            small.fit(dense_input(x,t), y, seed+2, epochs)
            for i, e in enumerate(experts):
                e.fit(x[t==i], y[t==i], seed+3+i, epochs)
            assert (full.params, small.params, sum(e.params for e in experts), experts[0].params) == (1783,451,1796,449)
            outputs = [full.logits(dense_input(xt,tt)), small.logits(dense_input(xt,tt)), routed(experts,xt,tt)]
            row = {'scenario': 'shared' if shared else 'specialized', 'seed': seed,
                   'accuracy': {k: round(float(np.mean((z>0)==yt)), 6) for k,z in zip(('dense_total','dense_active','experts'),outputs)}}
            if not shared and seed == SEEDS[0]:
                a, b = xt[:128], tt[:128]
                row['tcp'] = tcp_test(experts, a, b)
                funcs = {'dense_total': lambda: full.logits(dense_input(a,b)),
                         'dense_active': lambda: small.logits(dense_input(a,b)),
                         'experts': lambda: routed(experts,a,b)}
                row['local_batch_ms'] = {}
                for name, f in funcs.items():
                    f(); samples = []
                    for _ in range(101):
                        start = time.perf_counter(); f(); samples.append((time.perf_counter()-start)*1000)
                    row['local_batch_ms'][name] = round(statistics.median(samples), 6)
            results.append(row)
    return {'epochs': epochs, 'train_per_seed': 8000, 'test_per_seed': 4000,
            'weights': {'dense_total': 1783, 'dense_active': 451, 'experts_total': 1796, 'expert_active': 449},
            'mac_per_sample': {'dense_total': 1683, 'dense_active': 425, 'expert_active': 416},
            'results': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=35)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    print(json.dumps(run(args.epochs), indent=2))
