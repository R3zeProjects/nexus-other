"""Independent expert node with bounded workers and resource budgets."""
import math
import os
import socket
import socketserver
import threading

import numpy as np

from .optimization import CompressionPolicy, RateLimiter, decode, encode
from .transport import (HELLO, REQUEST, RESPONSE, MAX_PAYLOAD, Stream, Traffic,
                        require_secure)


class Node(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False

    def __init__(self, address, experts, key, *, upload=0, download=0, workers=4,
                 max_rows=4096, max_weight_bytes=256*1024*1024, max_activation_bytes=64*1024*1024,
                 timeout=30, compress=True, tls=None, trusted=False):
        require_secure(address[0], tls, trusted)
        if (not experts or len(key) < 32 or workers < 1 or max_rows < 1 or not math.isfinite(timeout) or timeout <= 0
                or max_weight_bytes < 1 or max_activation_bytes < 1
                or any(not isinstance(i, int) or not 0 <= i < 2**32 for i in experts)):
            raise ValueError('Invalid node configuration')
        self.experts = dict(experts)
        self.weight_bytes = sum(e.weight_bytes for e in self.experts.values())
        if self.weight_bytes > max_weight_bytes:
            raise ValueError('Node weight budget exceeded')
        # Reserve a conservative budget for the two largest dense hidden arrays per worker.
        self.rows = {i: min(max_rows, MAX_PAYLOAD // (4*e.dim), MAX_PAYLOAD//4,
                            max_activation_bytes // (workers * 4 * (2*e.w.shape[1] + e.dim + 1)))
                     for i, e in self.experts.items()}
        if min(self.rows.values()) < 1:
            raise ValueError('Activation budget too small')
        self.key, self.timeout, self.compress, self.tls = key, timeout, compress, tls
        self.tx, self.rx = RateLimiter(upload), RateLimiter(download)
        self.traffic, self.slots = Traffic(), threading.BoundedSemaphore(workers)
        self.request_queue_size = workers * 2
        self.active, self.active_lock = set(), threading.Lock()
        super().__init__(address, Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        with self.active_lock:
            self.active.add(request)
        try:
            super().process_request(request, address)
        except BaseException:
            with self.active_lock:
                self.active.discard(request)
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            with self.active_lock:
                self.active.discard(request)
            self.slots.release()

    def server_close(self):
        super().server_close()
        with self.active_lock:
            for sock in self.active:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        sock, node = self.request, self.server
        sock.settimeout(node.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        stream = None
        try:
            if node.tls is not None:
                sock = node.tls.wrap_socket(sock, server_side=True)
                with node.active_lock:
                    node.active.add(sock)
            stream = Stream(sock, node.key, node.tx, node.rx, node.traffic)
            nonce = os.urandom(16)
            stream.send(HELLO, nonce, 0, 0, bytes(32), 0, 0)
            previous = 0
            codec = CompressionPolicy(node.compress, node.tx.rate)
            while True:
                kind, challenge, seq, expert_id, version, rows, flag, data = stream.receive()
                if kind != REQUEST or challenge != nonce or seq != previous + 1:
                    raise ValueError('Invalid request sequence')
                expert = node.experts.get(expert_id)
                if expert is None or expert.version != version or not 1 <= rows <= node.rows[expert_id]:
                    raise ValueError('Expert, version, or batch unavailable')
                previous = seq
                raw = decode(flag, data, rows * expert.dim * 4)
                result = expert.logits(np.frombuffer(raw, dtype='<f4').reshape(rows, expert.dim))
                flag, payload = (codec.pack(result.tobytes()) if node.tx.rate else
                                 encode(result.tobytes(), node.compress and flag == 1))
                stream.send(RESPONSE, nonce, seq, expert_id, version, rows, flag, payload)
        except (OSError, ValueError, OverflowError):
            pass
        finally:
            if stream is not None:
                stream.close()
            with node.active_lock:
                node.active.discard(sock)
