"""Aggregate byte pacing and adaptive, lossless frame optimization."""
import math
import threading
import time
import zlib


class RateLimiter:
    """Pace framed application bytes across all connections; zero is unlimited."""
    def __init__(self, mbps=0):
        if not math.isfinite(mbps) or mbps < 0 or 0 < mbps < .01:
            raise ValueError('Rate must be zero or at least 0.01 Mbps')
        self.rate = mbps * 125000
        self.chunk = 16384 if not self.rate else max(1, min(16384, int(self.rate * .05)))
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self, size):
        if not self.rate or not size:
            return
        with self.lock:
            now = time.monotonic()
            self.next = max(now, self.next) + size / self.rate
            delay = self.next - now
        time.sleep(max(0, delay))


class AdaptiveBatch:
    """Use measured end-to-end goodput, not an assumed physical link speed."""
    def __init__(self, maximum, mbps=0, target_ms=50):
        if maximum < 1 or target_ms <= 0 or not math.isfinite(target_ms):
            raise ValueError('Invalid batch settings')
        self.maximum, self.seconds = maximum, target_ms / 1000
        self.cap = mbps * 125000
        self.goodput = None

    def rows(self, bytes_per_row):
        rate = self.goodput or self.cap
        if self.cap and rate:
            rate = min(rate, self.cap)
        if not rate:
            return self.maximum
        return max(1, min(self.maximum, int(rate * self.seconds / bytes_per_row)))

    def observe(self, size, seconds):
        if size > 0 and seconds > 0:
            rate = size / seconds
            self.goodput = rate if self.goodput is None else .75 * self.goodput + .25 * rate


def encode(data, enabled=True):
    if enabled and len(data) >= 256:
        compressed = zlib.compress(data, 1)
        if len(compressed) + 16 < len(data):
            return 1, compressed
    return 0, data


def decode(flag, data, expected):
    if flag == 0:
        if len(data) != expected:
            raise ValueError('Invalid raw payload size')
        return data
    if flag != 1:
        raise ValueError('Unknown compression')
    decoder = zlib.decompressobj()
    try:
        result = decoder.decompress(data, expected + 1)
    except zlib.error as exc:
        raise ValueError('Invalid compressed payload') from exc
    if len(result) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError('Invalid compressed payload size or stream')
    return result


class CompressionPolicy:
    """Compress only when estimated transmission savings exceed measured codec cost."""
    def __init__(self, enabled=True, byte_rate=0):
        self.enabled, self.cap = enabled, byte_rate
        self.goodput = None
        self.cost, self.saving = None, None
        self.calls = 0

    def observe(self, size, seconds):
        if size > 0 and seconds > 0:
            rate = size / seconds
            self.goodput = rate if self.goodput is None else .75*self.goodput + .25*rate

    def pack(self, data):
        self.calls += 1
        rate = self.cap or self.goodput
        if not self.enabled or not rate or len(data) < 256:
            return 0, data
        if (self.cost is not None and self.saving/rate <= 1.25*self.cost
                and self.calls % 16):
            return 0, data
        start = time.perf_counter()
        flag, payload = encode(data)
        duration = max(time.perf_counter()-start, 1e-9)
        self.cost = duration/len(data)
        self.saving = (len(data)-len(payload))/len(data)
        if not flag or self.saving/rate <= 1.25*self.cost:
            return 0, data
        return flag, payload


class ReplicaSelector:
    """Prefer observed goodput, probe unmeasured replicas and back off failed peers."""
    def __init__(self, count):
        self.rate = [None]*count
        self.retry_after = [0.0]*count
        self.calls = 0

    def order(self):
        self.calls += 1
        now = time.monotonic()
        ready = [i for i, t in enumerate(self.retry_after) if t <= now]
        waiting = [i for i, t in enumerate(self.retry_after) if t > now]
        ready.sort(key=lambda i: (self.rate[i] is not None, -(self.rate[i] or 0)))
        if self.calls % 16 == 0 and len(ready) > 1:
            ready.insert(0, ready.pop())
        return ready + sorted(waiting, key=lambda i: self.retry_after[i])

    def success(self, index, size, seconds):
        value = size / max(seconds, 1e-9)
        old = self.rate[index]
        self.rate[index] = value if old is None else .75*old + .25*value
        self.retry_after[index] = 0.0

    def failure(self, index):
        self.retry_after[index] = time.monotonic() + 2.0
