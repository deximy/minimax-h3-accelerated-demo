#!/usr/bin/env bash
# One-time host preparation (run with sudo): NVIDIA driver 580, CUDA 13.0 compiler/libraries and build tools.
# Tested on Ubuntu 24.04 with 4x NVIDIA A100 80GB PCIe. Set CUDA_REPO_HOST=developer.download.nvidia.com
# outside mainland China (the default is the China mirror used for the reference deployment).
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run this script with sudo." >&2
  exit 1
fi
cuda_repo_host="${CUDA_REPO_HOST:-developer.download.nvidia.cn}"
admin_user="${H3_ADMIN_USER:-${SUDO_USER:?Set H3_ADMIN_USER to the account that will run the demo}}"
install -d -o "$admin_user" -g "$admin_user" /srv/h3 /srv/h3/models /srv/h3/demo

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  "linux-headers-$(uname -r)" nvidia-driver-580-server \
  build-essential python3-venv python3-dev git curl ca-certificates ffmpeg \
  pkg-config cmake ninja-build libsndfile1 libnuma-dev patch
apt-mark hold nvidia-driver-580-server
modprobe nvidia
nvidia-smi -pm 1

keyring=$(mktemp --suffix=.deb)
curl --fail --location --retry 3 --connect-timeout 15 --max-time 180 \
  "https://${cuda_repo_host}/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" --output "$keyring"
dpkg -i "$keyring"
rm -f "$keyring"
sed -i "s/developer.download.nvidia.com/${cuda_repo_host}/g" /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list
apt-get update
apt-get install -y --no-install-recommends cuda-compiler-13-0 cuda-libraries-dev-13-0 \
  cuda-cupti-dev-13-0 cuda-nvtx-13-0
cat > /etc/profile.d/h3-cuda.sh <<'PROFILE'
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=/usr/local/cuda-13.0/bin:$PATH
PROFILE
/usr/local/cuda-13.0/bin/nvcc --version
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m
