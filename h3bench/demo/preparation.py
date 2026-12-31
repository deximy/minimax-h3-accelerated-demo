"""Local NUMA memory and model page-cache preparation contracts."""

import os
from pathlib import Path
import re
import stat


def numa_memfree(root=Path('/sys/devices/system/node')):
    """Return MemFree bytes for every exposed NUMA node; missing data is fatal."""
    result = {}
    for node in sorted(Path(root).glob('node[0-9]*')):
        text = (node / 'meminfo').read_text()
        match = re.search(r'^Node \d+ MemFree:\s+(\d+) kB\s*$', text, re.MULTILINE)
        if match is None:
            raise ValueError(f'Missing MemFree for {node.name}')
        result[node.name] = int(match[1]) * 1024
    if not result:
        raise ValueError('No NUMA nodes found')
    return result


def evict_model_cache(config):
    """Advise eviction of each unique regular file, including snapshot blob links."""
    roots = {Path(config['model'])}
    roots.update(Path(item['path']).parent for item in config['predictors'].values())
    seen = set()
    count = size = 0
    directories = set()

    def walk(directory):
        identity = directory.resolve(strict=True)
        if identity in directories:
            return
        directories.add(identity)
        for entry in sorted(directory.iterdir()):
            target = entry.resolve(strict=True)
            if target.is_dir():
                yield from walk(target)
            elif target.is_file():
                yield target

    for root in sorted(roots):
        if not root.is_dir():
            raise ValueError(f'Model cache directory does not exist: {root}')
        for path in walk(root):
            with path.open('rb') as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f'Expected regular model file: {path}')
                identity = (info.st_dev, info.st_ino)
                if identity in seen:
                    continue
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                seen.add(identity)
                count += 1
                size += info.st_size
    return dict(files=count, bytes=size)
