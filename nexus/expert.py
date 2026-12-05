"""Compact immutable CPU expert with content-addressed weights."""
import hashlib
import struct

import numpy as np


class Expert:
    def __init__(self, weights):
        self.w, self.b, self.v, self.c = (np.array(p, dtype='<f4', order='C', copy=True) for p in weights)
        self.weights = (self.w, self.b, self.v, self.c)
        if (self.w.ndim != 2 or min(self.w.shape) < 1 or self.b.shape != (self.w.shape[1],)
                or self.v.shape != self.b.shape or self.c.shape != (1,)
                or not all(np.isfinite(p).all() for p in self.weights)):
            raise ValueError('Invalid expert weights')
        digest = hashlib.sha256()
        for p in self.weights:
            digest.update(struct.pack('!I', p.ndim))
            digest.update(struct.pack('!' + 'I' * p.ndim, *p.shape))
            digest.update(p.tobytes())
            p.flags.writeable = False
        self.version = digest.digest()
        self.dim = self.w.shape[0]
        self.weight_bytes = sum(p.nbytes for p in self.weights)

    def logits(self, x):
        x = np.asarray(x, dtype='<f4')
        if x.ndim != 2 or x.shape[1] != self.dim or not np.isfinite(x).all():
            raise ValueError('Invalid input features')
        z = np.maximum(x @ self.w + self.b, 0) @ self.v + self.c
        if not np.isfinite(z).all():
            raise ValueError('Non-finite prediction')
        return z.astype('<f4', copy=False)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls([f[k] for k in ('w', 'b', 'v', 'c')])

    def save(self, path):
        np.savez(path, w=self.w, b=self.b, v=self.v, c=self.c)
