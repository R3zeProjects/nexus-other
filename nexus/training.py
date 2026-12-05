"""Reproducible small expert training; no large language model is implied."""
import json
from pathlib import Path

import numpy as np

from .expert import Expert


def train(directory, seed=11, epochs=35, dim=12, hidden=32, count=4):
    if min(epochs, dim, hidden, count) < 1 or count > 256:
        raise ValueError('Invalid training dimensions')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    teacher_w = rng.normal(size=(count, dim, 8)).astype('f')
    teacher_v = rng.normal(size=(count, 8)).astype('f')

    def sample(per_expert):
        tasks = rng.permutation(np.tile(np.arange(count), per_expert))
        x = rng.normal(size=(len(tasks), dim)).astype('f')
        y = (np.einsum('ni,ni->n', np.tanh(np.einsum('nd,ndh->nh', x, teacher_w[tasks])), teacher_v[tasks]) > 0).astype('f')
        return x, tasks, y

    x, tasks, y = sample(2000)
    xt, tt, yt = sample(1000)
    manifest = {'dim': dim, 'experts': []}
    for i in range(count):
        a, b = x[tasks == i], y[tasks == i]
        w = rng.normal(0, dim**-.5, (dim, hidden)).astype('f')
        bias = np.zeros(hidden, 'f')
        v = rng.normal(0, hidden**-.5, hidden).astype('f')
        c = np.zeros(1, 'f')
        params = (w, bias, v, c)
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(b))
            for start in range(0, len(b), 128):
                j = order[start:start+128]
                h = np.maximum(a[j] @ w + bias, 0)
                z = h @ v + c
                delta = (1/(1+np.exp(-np.clip(z, -40, 40)))-b[j])/len(j)
                dh = delta[:, None]*v*(h > 0)
                grads = (a[j].T @ dh, dh.sum(0), h.T @ delta, np.array([delta.sum()], dtype='f'))
                step += 1
                for p, m, s, g in zip(params, first, second, grads):
                    m *= .9; m += .1*g
                    s *= .999; s += .001*g*g
                    p -= .003*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1e-8)
        expert = Expert(params)
        name = f'expert-{i}.npz'
        expert.save(directory / name)
        manifest['experts'].append({'id': i, 'file': name, 'version': expert.version.hex(),
                                    'weight_bytes': expert.weight_bytes})
    np.savez(directory / 'sample.npz', x=xt, t=tt, y=yt)
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest
