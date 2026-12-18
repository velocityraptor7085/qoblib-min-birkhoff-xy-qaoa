"""Get only the pinned public QOBLIB data and checker sources. Never execute downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

REV = '55384509a610f040bea517a6c16079ce5c4edf0d'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('destination', type=Path)
    args = ap.parse_args()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = json.loads(Path(__file__).with_name('upstream-blobs.json').read_text())
    for name, expected in sorted(files.items(), key=lambda item: ('/instances/' in item[0], len(item[0]), item[0])):
        target = root / name
        if not target.resolve().is_relative_to(root):
            raise ValueError(name)
        if target.exists():
            data = target.read_bytes()
        else:
            url = f'repos/ZIB-AOPT/QOBLIB/contents/{name}?ref={REV}'
            with tempfile.TemporaryDirectory(dir=root) as temp:
                path = Path(temp) / 'download'
                with path.open('xb') as stream:
                    subprocess.run(['gh','api','--hostname','github.com','-H','Accept: application/vnd.github.raw+json',url], stdout=stream, check=True)
                data = path.read_bytes()
        header = f'blob {len(data)}\0'.encode()
        if hashlib.sha1(header + data).hexdigest() != expected:
            raise ValueError(f'Git blob hash mismatch: {name}')
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(data)
        print(name, len(data), flush=True)


if __name__ == '__main__':
    main()
