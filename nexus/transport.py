"""Versioned authenticated binary framing over persistent TCP streams."""
import hmac
import ipaddress
import os
import socket
import ssl
import struct
import threading

from .optimization import RateLimiter

HEADER = struct.Struct('!4sB16sII32sIB')
MAGIC = b'NXR2'
HELLO, REQUEST, RESPONSE = 0, 1, 2
TAG = 32
MAX_PAYLOAD = 4 * 1024 * 1024


def key_from_env():
    key = os.environ.get('NEXUS_AUTH_KEY', '').encode()
    if len(key) < 32:
        raise ValueError('NEXUS_AUTH_KEY must contain at least 32 bytes')
    return key


def loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == 'localhost'


def require_secure(host, tls, trusted):
    if not loopback(host) and tls is None and not trusted:
        raise ValueError('Non-loopback connections require TLS or explicit trusted-network mode')


class Traffic:
    def __init__(self):
        self.lock = threading.Lock()
        self.sent = self.received = 0

    def add(self, sent=0, received=0):
        with self.lock:
            self.sent += sent
            self.received += received

    def snapshot(self):
        with self.lock:
            return {'sent_bytes': self.sent, 'received_bytes': self.received}


class Stream:
    def __init__(self, sock, key, tx=None, rx=None, traffic=None):
        if len(key) < 32:
            raise ValueError('Authentication key is too short')
        self.sock, self.key = sock, key
        self.tx, self.rx = tx or RateLimiter(), rx or RateLimiter()
        self.traffic = traffic or Traffic()

    def write(self, data):
        for start in range(0, len(data), self.tx.chunk):
            chunk = data[start:start + self.tx.chunk]
            self.tx.wait(len(chunk))
            self.sock.sendall(chunk)
            self.traffic.add(sent=len(chunk))

    def read(self, size):
        data = bytearray()
        while len(data) < size:
            chunk = self.sock.recv(min(self.rx.chunk, size - len(data)))
            if not chunk:
                raise ConnectionError('Peer disconnected')
            self.rx.wait(len(chunk))
            self.traffic.add(received=len(chunk))
            data.extend(chunk)
        return bytes(data)

    def send(self, kind, nonce, seq, expert, version, rows, flag, payload=b''):
        if len(payload) > MAX_PAYLOAD:
            raise ValueError('Payload limit exceeded')
        body = HEADER.pack(MAGIC, kind, nonce, seq, expert, version, rows, flag) + payload
        frame = body + hmac.digest(self.key, body, 'sha256')
        self.write(struct.pack('!I', len(frame)) + frame)

    def receive(self):
        size = struct.unpack('!I', self.read(4))[0]
        if not HEADER.size + TAG <= size <= HEADER.size + TAG + MAX_PAYLOAD:
            raise ValueError('Invalid frame length')
        frame = self.read(size)
        body, tag = frame[:-TAG], frame[-TAG:]
        if not hmac.compare_digest(tag, hmac.digest(self.key, body, 'sha256')):
            raise ValueError('Invalid frame authentication')
        magic, *header = HEADER.unpack_from(body)
        if magic != MAGIC:
            raise ValueError('Unsupported protocol version')
        return (*header, body[HEADER.size:])

    def close(self):
        self.sock.close()


def connect(host, port, timeout, tls, trusted):
    require_secure(host, tls, trusted)
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if tls is not None:
            if tls.verify_mode != ssl.CERT_REQUIRED or not tls.check_hostname:
                raise ValueError('TLS peer and hostname verification are required')
            sock = tls.wrap_socket(sock, server_hostname=host)
        return sock
    except BaseException:
        sock.close()
        raise
