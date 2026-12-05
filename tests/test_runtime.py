import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from nexus_runtime import Expert, ExpertServer, DIM, EXPERTS, predict, remote_predict


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.key = b'k' * 32
        rng = np.random.default_rng(42)
        self.models = [Expert([rng.normal(size=(DIM, 8)), np.zeros(8),
                               rng.normal(size=8), np.array([i])]) for i in range(EXPERTS)]
        self.servers = []
        for i, expert in enumerate(self.models):
            server = ExpertServer(('127.0.0.1', 0), expert, i, self.key)
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            self.servers.append((server, thread))
        self.endpoints = [s.server_address for s, _ in self.servers]
        self.x = rng.normal(size=(64, DIM)).astype('f')
        self.tasks = rng.integers(0, EXPERTS, size=len(self.x))

    def tearDown(self):
        for server, thread in self.servers:
            server.shutdown()
            server.server_close()
            thread.join(2)

    def test_batch_matches_local_and_keeps_order(self):
        actual = predict(self.endpoints, self.x, self.tasks, self.key)
        expected = np.empty(len(self.x), dtype='f')
        for i, expert in enumerate(self.models):
            expected[self.tasks == i] = expert.logits(self.x[self.tasks == i])
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_weight_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'weights.npz'
            self.models[0].save(path)
            np.testing.assert_array_equal(Expert.load(path).logits(self.x), self.models[0].logits(self.x))

    def test_wrong_key_rejected(self):
        with self.assertRaises((OSError, ValueError)):
            remote_predict(self.endpoints[0], 0, self.x, b'x' * 32)

    def test_wrong_expert_rejected(self):
        with self.assertRaises((OSError, ValueError)):
            remote_predict(self.endpoints[0], 1, self.x, self.key)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.endpoints, self.x, np.full(len(self.x), EXPERTS), self.key)
        with self.assertRaises(ValueError):
            remote_predict(self.endpoints[0], 0, np.full((1, DIM), np.nan), self.key)

    def test_empty_batch(self):
        result = predict(self.endpoints, np.empty((0, DIM)), np.empty(0, dtype=int), self.key)
        self.assertEqual(result.shape, (0,))


if __name__ == '__main__':
    unittest.main()
