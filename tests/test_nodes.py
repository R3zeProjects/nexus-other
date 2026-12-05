"""Unit and loopback integration checks for the modular runtime."""
import os
from pathlib import Path
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib

import numpy as np

from nexus.expert import Expert
from nexus.node import Node
from nexus.optimization import AdaptiveBatch, CompressionPolicy, RateLimiter, ReplicaSelector, decode, encode
from nexus.router import Endpoint, Router
from nexus.transport import HEADER, MAX_PAYLOAD, HELLO, REQUEST, Stream, Traffic

KEY = b'x'*32


def expert(seed=3, dim=12, hidden=16):
    rng = np.random.default_rng(seed)
    return Expert([rng.normal(size=(dim, hidden)), np.zeros(hidden), rng.normal(size=hidden), np.zeros(1)])


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.nodes = []
        self.model = expert()
        self.x = np.random.default_rng(42).normal(size=(257, 12)).astype('f')
        self.t = np.zeros(len(self.x), dtype=int)

    def tearDown(self):
        for node, thread in self.nodes:
            node.shutdown()
            node.server_close()
            thread.join(2)

    def node(self, models=None, **kw):
        node = Node(('127.0.0.1', 0), models or {0: self.model}, KEY, **kw)
        thread = threading.Thread(target=node.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        thread.start()
        self.nodes.append((node, thread))
        return node

    def ep(self, node, model=None, rows=4096):
        return Endpoint(*node.server_address, (model or self.model).version, rows)

    def test_multiple_nodes_and_order(self):
        models = [expert(i) for i in range(4)]
        nodes = [self.node({i: m}) for i, m in enumerate(models)]
        routes = {i: [self.ep(n, m, 23)] for i, (n, m) in enumerate(zip(nodes, models))}
        tasks = np.arange(len(self.x)) % 4
        expected = np.empty(len(tasks), 'f')
        for i, m in enumerate(models):
            expected[tasks == i] = m.logits(self.x[tasks == i])
        with Router(routes, KEY, dim=12, workers=4) as router:
            result = router.predict(self.x, tasks)
            np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
            self.assertTrue(np.array_equal(result > 0, expected > 0))
            original = {k: p.stream.sock for k, p in router.peers.items()}
            router.predict(self.x, tasks)
            self.assertEqual(original, {k: p.stream.sock for k, p in router.peers.items()})

    def test_one_worker_multiple_experts(self):
        m2 = expert(4)
        node = self.node({0: self.model, 1: m2}, workers=1)
        with Router({0: [self.ep(node)], 1: [self.ep(node, m2)]}, KEY, dim=12) as router:
            tasks = np.arange(len(self.x)) % 2
            z = router.predict(self.x, tasks)
            np.testing.assert_allclose(z[tasks == 0], self.model.logits(self.x[tasks == 0]), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(z[tasks == 1], m2.logits(self.x[tasks == 1]), rtol=1e-5, atol=1e-5)
            self.assertEqual(len(router.peers), 1)

    def test_replica_failover_and_version(self):
        failed = self.node()
        replica = self.node()
        endpoint = self.ep(failed)
        failed.shutdown(); failed.server_close()
        self.nodes.pop(0)
        with Router({0: [endpoint, self.ep(replica)]}, KEY, dim=12, timeout=.5) as router:
            np.testing.assert_allclose(router.predict(self.x, self.t), self.model.logits(self.x), rtol=1e-5, atol=1e-5)
        with self.assertRaises(ValueError):
            Router({0: [endpoint, self.ep(replica, expert(99))]}, KEY, dim=12)
        with Router({0: [self.ep(replica, expert(99))]}, KEY, dim=12, timeout=.5) as router:
            with self.assertRaises(ConnectionError):
                router.predict(self.x, self.t)

    def test_disconnect_after_success(self):
        primary, replica = self.node(), self.node()
        with Router({0: [self.ep(primary), self.ep(replica)]}, KEY, dim=12, timeout=.5) as router:
            first = router.predict(self.x, self.t)
            primary.shutdown(); primary.server_close()
            self.nodes.pop(0)
            second = router.predict(self.x, self.t)
            np.testing.assert_array_equal(first, second)

    def test_wrong_key_and_invalid_inputs(self):
        node = self.node()
        with Router({0: [self.ep(node)]}, b'bad!'*8, dim=12, timeout=.5) as router:
            with self.assertRaises(ConnectionError):
                router.predict(self.x, self.t)
        with Router({0: [self.ep(node)]}, KEY, dim=12) as router:
            for x, t in [(self.x, self.t+1), (self.x[:, :2], self.t), (self.x, self.t.astype(float)), (self.x*np.nan, self.t)]:
                with self.assertRaises(ValueError):
                    router.predict(x, t)
            self.assertEqual(router.predict(self.x[:0], self.t[:0]).shape, (0,))

    def test_replay_rejected(self):
        node = self.node()
        with socket.create_connection(node.server_address, timeout=1) as sock:
            stream = Stream(sock, KEY)
            kind, nonce, *_ = stream.receive()
            self.assertEqual(kind, HELLO)
            raw = self.x[:1].astype('<f4').tobytes()
            stream.send(REQUEST, nonce, 1, 0, self.model.version, 1, 0, raw)
            stream.receive()
            stream.send(REQUEST, nonce, 1, 0, self.model.version, 1, 0, raw)
            with self.assertRaises(OSError):
                stream.receive()

    def test_malformed_and_oversized_frames(self):
        node = self.node()
        for payload in [struct.pack('!I', MAX_PAYLOAD + HEADER.size + 33), struct.pack('!I', 0)]:
            with socket.create_connection(node.server_address, timeout=1) as sock:
                Stream(sock, KEY).receive()
                sock.sendall(payload)
                self.assertEqual(sock.recv(1), b'')
        with socket.create_connection(node.server_address, timeout=1) as sock:
            stream = Stream(sock, KEY)
            _, nonce, *_ = stream.receive()
            stream.send(REQUEST, nonce, 1, 0, self.model.version, 1, 1, b'broken')
            with self.assertRaises(OSError):
                stream.receive()
        with Router({0: [self.ep(node)]}, KEY, dim=12) as router:
            self.assertEqual(len(router.predict(self.x, self.t)), len(self.x))

    def test_rate_limit_and_traffic(self):
        node = self.node(upload=.25, download=.25, compress=False)
        with Router({0: [self.ep(node, rows=64)]}, KEY, dim=12, upload=.25, download=.25, compress=False) as router:
            start = time.monotonic()
            z = router.predict(self.x, self.t)
            elapsed = time.monotonic()-start
            tx = router.traffic.snapshot()
            self.assertGreaterEqual(elapsed, tx['sent_bytes']/(.25*125000)*.98)
            self.assertEqual(tx['sent_bytes'], node.traffic.snapshot()['received_bytes'])
            self.assertEqual(tx['received_bytes'], node.traffic.snapshot()['sent_bytes'])
            np.testing.assert_allclose(z, self.model.logits(self.x), rtol=1e-5, atol=1e-5)

    def test_budgets_and_network_policy(self):
        with self.assertRaises(ValueError):
            Node(('127.0.0.1', 0), {0: self.model}, KEY, max_weight_bytes=1)
        with self.assertRaises(ValueError):
            Node(('127.0.0.1', 0), {0: self.model}, KEY, max_activation_bytes=1)
        with self.assertRaises(ValueError):
            Node(('0.0.0.0', 0), {0: self.model}, KEY)
        node = self.node(max_activation_bytes=4*4*(2*16+12+1)*7)
        self.assertEqual(node.rows[0], 7)
        with Router({0: [self.ep(node, rows=7)]}, KEY, dim=12) as router:
            np.testing.assert_allclose(router.predict(self.x, self.t), self.model.logits(self.x), rtol=1e-5, atol=1e-5)

    def test_tls_verified_peer(self):
        with tempfile.TemporaryDirectory() as d:
            cert, key = str(Path(d)/'cert.pem'), str(Path(d)/'key.pem')
            subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',key,'-out',cert,
                            '-days','1','-subj','/CN=localhost','-addext','subjectAltName=IP:127.0.0.1'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); tls.load_cert_chain(cert, key)
            node = self.node(tls=tls)
            client = ssl.create_default_context(cafile=cert)
            with Router({0: [self.ep(node)]}, KEY, dim=12, tls=client) as router:
                np.testing.assert_allclose(router.predict(self.x, self.t), self.model.logits(self.x), rtol=1e-5, atol=1e-5)
            with Router({0: [self.ep(node)]}, KEY, dim=12, tls=ssl.create_default_context(), timeout=.5) as router:
                with self.assertRaises(ConnectionError):
                    router.predict(self.x, self.t)

    def test_weight_roundtrip_and_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'model.npz'; self.model.save(p)
            copy = Expert.load(p)
            self.assertEqual(copy.version, self.model.version)
            np.testing.assert_array_equal(copy.logits(self.x), self.model.logits(self.x))
            with self.assertRaises(ValueError):
                copy.w[0, 0] = 0


class OptimizationTests(unittest.TestCase):
    def test_lossless_and_bounded_compression(self):
        raw = bytes(4096)
        flag, encoded = encode(raw)
        self.assertEqual(flag, 1)
        self.assertEqual(decode(flag, encoded, len(raw)), raw)
        self.assertLess(len(encoded), len(raw))
        with self.assertRaises(ValueError):
            decode(flag, encoded, 8)
        with self.assertRaises(ValueError):
            decode(flag, encoded + b'x', len(raw))
        with self.assertRaises(ValueError):
            decode(1, b'invalid', 10)
        noise = os.urandom(4096)
        self.assertEqual(encode(noise), (0, noise))

    def test_compression_policy_and_replica_backoff(self):
        codec = CompressionPolicy(True, 1250)
        raw = bytes(4096)
        flag, payload = codec.pack(raw)
        self.assertEqual(flag, 1)
        self.assertEqual(decode(flag, payload, len(raw)), raw)
        fast = CompressionPolicy(True)
        self.assertEqual(fast.pack(raw), (0, raw))
        selector = ReplicaSelector(2)
        selector.success(0, 100, .1)
        selector.success(1, 100, .01)
        self.assertEqual(selector.order()[0], 1)
        selector.failure(1)
        self.assertEqual(selector.order()[0], 0)

    def test_batch_adaptation(self):
        b = AdaptiveBatch(4096, 1, 50)
        self.assertEqual(b.rows(50), 125)
        b.observe(500, .1)
        self.assertEqual(b.rows(50), 5)
        b.observe(50000, .01)
        self.assertEqual(b.rows(50), 125)

    def test_aggregate_pacing(self):
        limit = RateLimiter(.4)
        start = time.monotonic()
        threads = [threading.Thread(target=limit.wait, args=(2500,)) for _ in range(4)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertGreaterEqual(time.monotonic()-start, .19)
        with self.assertRaises(ValueError):
            RateLimiter(-1)
        with self.assertRaises(ValueError):
            RateLimiter(float('nan'))


if __name__ == '__main__':
    unittest.main()
