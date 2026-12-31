#!/usr/bin/env bash
set -euo pipefail

task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
task_base="$task_root/.venv"
task_venv="$task_root/.venv-veda"
task_miowtion="$task_root/vendor/Miowtion"
task_sglang="$task_root/vendor/sglang-veda"
task_models="${H3_MODEL_ROOT:?Set H3_MODEL_ROOT to the target VM model directory}"

for task_unit in h3-benchmark.service h3-candidates.service h3-veda.service; do
  if systemctl is-active --quiet "$task_unit"; then
    echo "Finish $task_unit before installing an inference environment." >&2
    exit 1
  fi
done
if [[ ! -x "$task_base/bin/python" ]]; then
  echo "Install the validated base runtime first." >&2
  exit 1
fi
# Dedicated fresh VMs already isolate dependencies from the historical hosts.
# Explicitly opting into this mode avoids copying every small package file from
# a cold managed-disk snapshot. It is forbidden once this host has run a video.
if [[ ${H3_VEDA_DEDICATED_NODE:-0} == 1 ]]; then
  "$task_base/bin/python" - "$task_root" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
if any((root / 'results').rglob('result.json')):
    raise RuntimeError('Dedicated-node setup requires a host without benchmark runs')
venv = root / '.venv-veda'
if venv.is_symlink():
    if venv.resolve() != (root / '.venv').resolve():
        raise RuntimeError('Unexpected Veda environment symlink')
elif venv.exists():
    raise RuntimeError('Move the incomplete private copy aside before dedicated-node setup')
else:
    venv.symlink_to('.venv', target_is_directory=True)
PY
elif [[ ! -d "$task_venv" ]]; then
  task_partial="${task_venv}.partial"
  if [[ -e "$task_partial" ]]; then
    echo "An incomplete private copy exists at $task_partial; inspect it before retrying." >&2
    exit 1
  fi
  cp -a --reflink=auto -- "$task_base" "$task_partial"
  mv -- "$task_partial" "$task_venv"
fi
if [[ ! -d "$task_miowtion/.git" ]]; then
  git init "$task_miowtion"
  git -C "$task_miowtion" remote add origin https://github.com/veda-sparse/Miowtion.git
fi
task_actual_revision=$(git -C "$task_miowtion" rev-parse --verify HEAD 2>/dev/null || true)
if [[ "$task_actual_revision" != ffbb4c29d9b1f19f026dec0c0485840fffe4639f ]]; then
  for task_attempt in 1 2 3; do
    if timeout 180 git -c http.version=HTTP/1.1 -C "$task_miowtion" fetch --depth 1 origin ffbb4c29d9b1f19f026dec0c0485840fffe4639f; then
      break
    fi
    if [[ "$task_attempt" == 3 ]]; then
      echo "Unable to fetch pinned Miowtion; deliver a checksum-verified source archive." >&2
      exit 1
    fi
  done
  git -C "$task_miowtion" checkout --detach ffbb4c29d9b1f19f026dec0c0485840fffe4639f
fi
git -C "$task_miowtion" diff --quiet HEAD --
if [[ ! -d "$task_sglang" ]]; then
  git -C "$task_root/vendor/sglang" worktree add --detach "$task_sglang" a65f4ffba5ace0659986aace379c2a604b09edaa
fi
"$task_venv/bin/python" - "$task_root" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
config = json.loads((root / 'config/veda-scenarios.json').read_text())['extensions']['veda']
path = root / 'vendor/sglang-veda/python/pyproject.toml'
data = path.read_text()
if data.count('"apache-tvm-ffi==0.1.11"') == 1:
    data = data.replace('"apache-tvm-ffi==0.1.11"', '"apache-tvm-ffi==0.1.12"')
for requirement in ('sgl-deep-gemm==0.2.2', 'tilelang==0.1.12', 'tokenspeed_mla==0.1.8'):
    data = data.replace(f'  "{requirement}",\n', '')
if hashlib.sha256(data.encode()).hexdigest() != config['sglang_pyproject_sha256']:
    raise RuntimeError('Unexpected SGLang dependency manifest; refusing to patch')
path.write_text(data)
PY
SGLANG_BUILD_RUST_EXTS=none "$task_venv/bin/python" -m pip install --no-deps -e "$task_sglang/python" -e "$task_miowtion"
"$task_venv/bin/python" -m pip install --no-deps 'flash-attn-4==4.0.0b32' 'apache-tvm-ffi==0.1.12'
# These LLM-only backends pin the old TVM ABI. The dedicated H3 diffusion
# environment excludes them; the actual H3 import/kernel/video checks must pass.
"$task_venv/bin/python" -m pip uninstall -y sgl-deep-gemm tilelang tokenspeed-mla
"$task_venv/bin/python" -m pip install --no-deps 'pytest==8.4.2' 'iniconfig==2.1.0' 'pluggy==1.6.0'
"$task_venv/bin/python" -m pip check
"$task_venv/bin/python" - "$task_root" "$task_models" <<'PY'
import hashlib, json, os, sys, urllib.request
from pathlib import Path
root, models = map(Path, sys.argv[1:])
config = json.loads((root / 'config/veda-scenarios.json').read_text())['extensions']['veda']
path = models / 'veda' / config['predictor_revision'] / config['predictor_filename']
path.parent.mkdir(parents=True, exist_ok=True)
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()
if not path.exists() or digest(path) != config['predictor_sha256']:
    url = ('https://huggingface.co/' + config['predictor_repository'] + '/resolve/'
           + config['predictor_revision'] + '/' + config['predictor_filename'])
    temporary = path.with_suffix('.part')
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as stream:
        count = 0
        while chunk := response.read(8 * 1024 * 1024):
            stream.write(chunk)
            count += len(chunk)
            print(f'Predictor download: {count / 2**20:.0f} MiB', flush=True)
    if digest(temporary) != config['predictor_sha256']:
        raise RuntimeError('Released predictor checksum mismatch')
    os.replace(temporary, path)
print(f'VEDA_ENVIRONMENT_READY predictor={path}', flush=True)
PY
