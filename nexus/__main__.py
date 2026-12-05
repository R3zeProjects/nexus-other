"""Command-line interface for training, serving, and routing experts."""
import argparse
import json
from pathlib import Path
import ssl

import numpy as np

from .expert import Expert
from .node import Node
from .router import Endpoint, Router
from .training import train
from .transport import key_from_env


def common(parser):
    parser.add_argument('--upload-mbps', type=float, default=0)
    parser.add_argument('--download-mbps', type=float, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-rows', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--no-compression', action='store_true')
    parser.add_argument('--trusted-network', action='store_true')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--output', default='models')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--dim', type=int, default=12)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--count', type=int, default=4)
    p = sub.add_parser('routes')
    p.add_argument('--manifest', required=True)
    p.add_argument('--endpoint', action='append', required=True, metavar='ID=HOST:PORT')
    p.add_argument('--max-rows', type=int, default=4096)
    p.add_argument('--output', default='routes.json')
    p = sub.add_parser('serve')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--expert', action='append', required=True, metavar='ID=FILE')
    p.add_argument('--weight-mib', type=int, default=256)
    p.add_argument('--activation-mib', type=int, default=64)
    p.add_argument('--cert')
    p.add_argument('--private-key')
    common(p)
    p = sub.add_parser('predict')
    p.add_argument('--routes', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', default='predictions.npy')
    p.add_argument('--ca')
    p.add_argument('--target-ms', type=float, default=50)
    common(p)
    a = parser.parse_args()
    if a.command == 'train':
        print(json.dumps(train(a.output, a.seed, a.epochs, a.dim, a.hidden, a.count), indent=2))
        return
    if a.command == 'routes':
        manifest = json.loads(Path(a.manifest).read_text(encoding='utf-8'))
        versions = {e['id']: e['version'] for e in manifest['experts']}
        routes = {}
        for item in a.endpoint:
            expert_id, address = item.split('=', 1)
            i = int(expert_id)
            host, port = address.rsplit(':', 1)
            entry = Endpoint(host, int(port), bytes.fromhex(versions[i]), a.max_rows)
            routes.setdefault(str(i), []).append({'host': entry.host, 'port': entry.port,
                                                  'version': entry.version.hex(), 'max_rows': entry.max_rows})
        if set(map(int, routes)) != set(versions):
            parser.error('Provide at least one endpoint for every expert in the manifest')
        Path(a.output).write_text(json.dumps({'dim': manifest['dim'], 'routes': routes}, indent=2)+'\n', encoding='utf-8')
        return
    settings = dict(upload=a.upload_mbps, download=a.download_mbps, workers=a.workers,
                    max_rows=a.max_rows, timeout=a.timeout, trusted=a.trusted_network,
                    compress=not a.no_compression)
    key = key_from_env()
    if a.command == 'serve':
        if bool(a.cert) != bool(a.private_key):
            parser.error('Both --cert and --private-key are required for TLS')
        tls = None
        if a.cert:
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.minimum_version = ssl.TLSVersion.TLSv1_2
            tls.load_cert_chain(a.cert, a.private_key)
        experts = {}
        for item in a.expert:
            expert_id, path = item.split('=', 1)
            if int(expert_id) in experts:
                parser.error('Duplicate expert ID')
            experts[int(expert_id)] = Expert.load(path)
        with Node((a.host, a.port), experts, key, tls=tls, max_weight_bytes=a.weight_mib*1024**2,
                  max_activation_bytes=a.activation_mib*1024**2, **settings) as node:
            print(json.dumps({'address': node.server_address, 'weight_bytes': node.weight_bytes,
                              'experts': {i: {'version': e.version.hex(), 'max_rows': node.rows[i]}
                                          for i, e in experts.items()}}), flush=True)
            try:
                node.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    cfg = json.loads(Path(a.routes).read_text(encoding='utf-8'))
    routes = {int(i): [Endpoint(e['host'], e['port'], bytes.fromhex(e['version']), e.get('max_rows', 4096))
                       for e in entries] for i, entries in cfg['routes'].items()}
    tls = ssl.create_default_context(cafile=a.ca) if a.ca else None
    if tls:
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
    with Router(routes, key, dim=cfg['dim'], tls=tls, target_ms=a.target_ms, **settings) as router:
        with np.load(a.input, allow_pickle=False) as f:
            z = router.predict(f['x'], f['t'])
            np.save(a.output, z)
            report = {'rows': len(z), **router.traffic.snapshot()}
            if 'y' in f:
                if f['y'].shape != z.shape:
                    raise ValueError('Invalid label shape')
                report['accuracy'] = float(np.mean((z > 0) == f['y']))
            print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
