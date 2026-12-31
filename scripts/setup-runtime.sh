#!/usr/bin/env bash
set -euo pipefail

task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
task_revision=a65f4ffba5ace0659986aace379c2a604b09edaa
task_checkout="$task_root/vendor/sglang"
task_python="${H3BENCH_PYTHON:-python3}"

if [[ ! -d "$task_checkout/.git" ]]; then
  mkdir -p -- "$task_checkout"
  git init "$task_checkout"
  git -C "$task_checkout" remote add origin https://github.com/sgl-project/sglang.git
elif [[ -n $(git -C "$task_checkout" status --porcelain) ]]; then
  echo "The SGLang checkout contains changes; use a clean checkout." >&2
  exit 1
fi
for task_attempt in 1 2 3; do
  if git -c http.version=HTTP/1.1 -C "$task_checkout" fetch --depth 1 --no-tags origin "$task_revision"; then
    break
  fi
  if [[ "$task_attempt" == 3 ]]; then
    echo "Unable to fetch the pinned runtime revision after three attempts." >&2
    exit 1
  fi
  sleep 5
done
git -C "$task_checkout" checkout --detach "$task_revision"
"$task_python" -m venv "$task_root/.venv"
"$task_root/.venv/bin/python" -m pip install --upgrade pip uv
SGLANG_BUILD_RUST_EXTS=none "$task_root/.venv/bin/uv" pip install --python "$task_root/.venv/bin/python" -e "$task_checkout/python[diffusion]" --prerelease=allow
echo "Activate with: source $task_root/.venv/bin/activate"
echo "The optional Rust serving extensions are excluded from this diffusion-only installation."
