"""Runnable expert servers and batched inference over authenticated TCP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hmac
import os
from pathlib import Path
import socket
import socketserver
import struct

import numpy as np

DIM = 12
EXPERTS = 4
MAX_ROWS = 16384
MAX_FRAME = 24 + MAX_ROWS * DIM * 4 + 32
MAGIC = b'NXR1'
TIMEOUT = 5.0


def auth_key():
    key = os.environ.get('NEXUS_AUTH_KEY', '').encode()
    if len(key) < 32:
        raise ValueError('NEXUS_AUTH_KEY must contain at least 32 bytes')
    return key


def features(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != DIM or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 features with shape (n, 12)')
    return x


class Expert:
    def __init__(self, weights):
        self.w, self.b, self.v, self.c = (np.asarray(p, dtype=np.float32) for p in weights)
        if (self.w.ndim != 2 or self.w.shape[0] != DIM or self.w.shape[1] < 1
                or self.b.shape != (self.w.shape[1],) or self.v.shape != self.b.shape
                or self.c.shape != (1,) or not all(np.isfinite(p).all() for p in weights)):
            raise ValueError('Invalid expert weights')

    def logits(self, x):
        return np.maximum(features(x) @ self.w + self.b, 0) @ self.v + self.c

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls([f[k] for k in ('w', 'b', 'v', 'c')])

    def save(self, path):
        np.savez(path, w=self.w, b=self.b, v=self.v, c=self.c)


def read_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise ConnectionError('Incomplete frame')
        data.extend(chunk)
    return bytes(data)


def send_frame(sock, body, key, direction):
    frame = body + hmac.digest(key, direction + body, 'sha256')
    if len(frame) > MAX_FRAME:
        raise ValueError('Frame exceeds limit')
    sock.sendall(struct.pack('!I', len(frame)) + frame)


def recv_frame(sock, key, direction):
    size = struct.unpack('!I', read_exact(sock, 4))[0]
    if not 56 <= size <= MAX_FRAME:
        raise ValueError('Invalid frame size')
    frame = read_exact(sock, size)
    body, signature = frame[:-32], frame[-32:]
    if not hmac.compare_digest(signature, hmac.digest(key, direction + body, 'sha256')):
        raise ValueError('Invalid authentication tag')
    if body[:4] != MAGIC:
        raise ValueError('Unsupported protocol version')
    return body


class ExpertServer(socketserver.TCPServer):
    allow_reuse_address = True

    def __init__(self, address, expert, expert_id, key):
        if not 0 <= expert_id < EXPERTS or len(key) < 32:
            raise ValueError('Invalid expert ID or authentication key')
        self.expert, self.expert_id, self.key = expert, expert_id, key
        super().__init__(address, ExpertHandler)


class ExpertHandler(socketserver.BaseRequestHandler):
    def handle(self):
        sock = self.request
        sock.settimeout(TIMEOUT)
        try:
            body = recv_frame(sock, self.server.key, b'Q')
            expert_id = struct.unpack('!I', body[20:24])[0]
            payload = body[24:]
            if expert_id != self.server.expert_id or not payload or len(payload) % (DIM * 4):
                raise ValueError('Invalid expert request')
            x = np.frombuffer(payload, dtype='<f4').reshape(-1, DIM)
            result = self.server.expert.logits(x).astype('<f4')
            if not np.isfinite(result).all():
                raise ValueError('Non-finite prediction')
            send_frame(sock, body[:24] + result.tobytes(), self.server.key, b'A')
        except (OSError, ValueError):
            return  # Reject malformed or unauthenticated requests without returning data.


def remote_predict(address, expert_id, x, key):
    x = features(x)
    if not 0 <= expert_id < EXPERTS or len(key) < 32 or not 1 <= len(x) <= MAX_ROWS:
        raise ValueError('Invalid expert ID, key, or batch size')
    header = MAGIC + os.urandom(16) + struct.pack('!I', expert_id)
    with socket.create_connection(address, timeout=TIMEOUT) as sock:
        send_frame(sock, header + x.astype('<f4').tobytes(), key, b'Q')
        response = recv_frame(sock, key, b'A')
    if response[:24] != header or len(response) != 24 + 4 * len(x):
        raise ValueError('Response does not match request')
    z = np.frombuffer(response[24:], dtype='<f4').copy()
    if not np.isfinite(z).all():
        raise ValueError('Non-finite prediction')
    return z


def predict(endpoints, x, tasks, key):
    x, tasks = features(x), np.asarray(tasks)
    if (len(endpoints) != EXPERTS or tasks.shape != (len(x),)
            or tasks.dtype.kind not in 'iu' or np.any(tasks < 0) or np.any(tasks >= EXPERTS)):
        raise ValueError('Expected four endpoints and valid integer task IDs')
    output = np.empty(len(x), dtype=np.float32)

    def run(i):
        indices = np.flatnonzero(tasks == i)
        for start in range(0, len(indices), MAX_ROWS):
            group = indices[start:start + MAX_ROWS]
            output[group] = remote_predict(endpoints[i], i, x[group], key)

    with ThreadPoolExecutor(max_workers=EXPERTS) as pool:
        list(pool.map(run, range(EXPERTS)))
    return output


def train(directory, seed, epochs):
    from benchmark import MLP, data
    if epochs < 1:
        raise ValueError('Epoch count must be positive')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (x, t, y), (xt, tt, yt) = data(seed, False)
    for i in range(EXPERTS):
        model = MLP(DIM, 32, seed + 300 + i)
        model.fit(x[t == i], y[t == i], seed + 3 + i, epochs)
        Expert(model.p).save(directory / f'expert-{i}.npz')
    np.savez(directory / 'sample.npz', x=xt, t=tt, y=yt)


def endpoint(value):
    host, sep, port = value.rpartition(':')
    if not sep or not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise argparse.ArgumentTypeError('Expected HOST:PORT')
    return host, int(port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('train')
    p.add_argument('--output', default='models')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--epochs', type=int, default=35)
    p = commands.add_parser('serve')
    p.add_argument('--model', required=True)
    p.add_argument('--expert', type=int, choices=range(EXPERTS), required=True)
    p.add_argument('--listen', type=endpoint, required=True)
    p = commands.add_parser('predict')
    p.add_argument('--input', required=True)
    p.add_argument('--endpoints', type=endpoint, nargs=EXPERTS, required=True)
    p.add_argument('--output', default='predictions.npy')
    args = parser.parse_args()
    if args.command == 'train':
        train(args.output, args.seed, args.epochs)
    elif args.command == 'serve':
        with ExpertServer(args.listen, Expert.load(args.model), args.expert, auth_key()) as server:
            print(f'Expert {args.expert} listening on {args.listen}', flush=True)
            server.serve_forever()
    else:
        with np.load(args.input, allow_pickle=False) as f:
            z = predict(args.endpoints, f['x'], f['t'], auth_key())
            np.save(args.output, z)
            print(f'Predictions: {len(z)}')
            if 'y' in f:
                print(f'Accuracy: {np.mean((z > 0) == f["y"]):.6f}')


if __name__ == '__main__':
    main()
