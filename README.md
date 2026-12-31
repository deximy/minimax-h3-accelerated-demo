# MiniMax H3 accelerated inference demo

English · [简体中文](README.zh-CN.md)

This demo pairs a password-protected web page with a four-GPU MiniMax H3 backend.
Generate video with audio from text (T2VA), first and last frames (FL2VA), or reference media (R2VA), and compare five acceleration switches.

## Requirements

| Component | Reference deployment |
| --- | --- |
| GPUs | 4 × NVIDIA A100 80 GB PCIe, with NVLink within each pair (GPU0 ↔ GPU1, GPU2 ↔ GPU3) and PCIe between pairs |
| Copy Engine transport | GPU0 ↔ GPU2 and GPU1 ↔ GPU3 must have **no CUDA peer (P2P) access** |
| System | Ubuntu 24.04, NVIDIA driver 580, CUDA 13.0, Python 3.12 |
| Host RAM | Copy Engine requires at least 96 GiB free **per NUMA node** by default (`copy_engine_min_numa_free_gib` in `config/demo.json`) |
| Disk | ~200 GB for models, ~30 GB for Python environments, plus space for outputs |
| Network | Install only: GitHub, Hugging Face (or [hf-mirror.com](https://hf-mirror.com)), `cdn.hailuoai.com` for examples, and Ubuntu, NVIDIA and Python package repositories |

Other hardware is untested. The backend checks that GPUs 0–3 are A100s and have no active compute jobs.

## Install and start

1. **Clone the repository.** Start as an administrator with Git and sudo. If the `h3` account and group don't exist, create them with `sudo useradd -m -U -s /bin/bash h3`.

   ```bash
   sudo install -d -o h3 -g h3 /srv/h3
   sudo -u h3 -H git clone https://github.com/deximy/minimax-h3-accelerated-demo.git /srv/h3/app
   cd /srv/h3/app
   ```

2. **Prepare the GPU host.** This installs the driver, CUDA, build tools, ffmpeg and ffprobe. Outside mainland China, add `CUDA_REPO_HOST=developer.download.nvidia.com` after `sudo` to use NVIDIA's global repository.

   ```bash
   sudo H3_ADMIN_USER=h3 scripts/setup-gpu-host.sh
   ```

   If the driver was newly installed or the script stopped while loading it, reboot, return to `/srv/h3/app` and rerun the command above. The script is safe to rerun and re-enables persistence mode.

3. **Switch to `h3`.** Stay in this shell through step 7.

   ```bash
   sudo -iu h3
   ```

4. **Download H3 and both Veda predictors.** To use the mirror, run `export HF_ENDPOINT=https://hf-mirror.com` first.

   ```bash
   cd /srv/h3/app
   H3_MODEL_ROOT=/srv/h3/models scripts/download-models.sh
   ```

   The default paths in [config/demo.json](config/demo.json) match the `/srv/h3` layout. Change `model` (snapshot directory), `predictors.general.path` and `predictors.r2va.path` (predictor files) only if you store them elsewhere.

5. **Build the Python environments.** The scripts install pinned revisions of SGLang and Miowtion in `.venv/` and `.venv-veda/`. `setup-veda.sh` reuses the general predictor downloaded in step 4.

   ```bash
   scripts/setup-runtime.sh
   H3_MODEL_ROOT=/srv/h3/models scripts/setup-veda.sh
   ```

   **Check CUDA peer access.** For Copy Engine transport, this must print `False False`:

   ```bash
   .venv-veda/bin/python -c "import torch; print(torch.cuda.can_device_access_peer(0, 2), torch.cuda.can_device_access_peer(1, 3))"
   ```

   If either value is `True`, keep **Copy Engine transport** off. This also turns off **Output Overlap** and **QKV Chunk Overlap**. Before startup, set `p2p`, `p2o` and `p2q` to `false` under `default_options` in `config/demo.json`. Parallel layout and Veda still work.

6. **Fetch the official examples and create a one-line password file.** The three media files go under `/srv/h3/demo/data/presets`.

   ```bash
   umask 077
   mkdir -p /srv/h3/demo/data /srv/h3/demo/secrets
   python3 scripts/fetch-demo-presets.py --data-dir /srv/h3/demo/data
   python3 -c 'import secrets; print(secrets.token_urlsafe(15))' > /srv/h3/demo/secrets/password
   chmod 600 /srv/h3/demo/secrets/password
   ```

7. **Start in the foreground** on a trusted network. This preloads T2VA with the configured defaults (all five switches on unless changed).

   ```bash
   .venv-veda/bin/python scripts/run-demo.py --data-dir /srv/h3/demo/data \
     --password-file /srv/h3/demo/secrets/password --host 0.0.0.0 --port 8765 --preload-default
   ```

8. **Optional: run under systemd instead.** Stop the foreground process with Ctrl+C and run `exit` to return to the administrator shell. Then run:

   ```bash
   cd /srv/h3/app
   sudo cp deploy/h3-demo.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now h3-demo
   ```

9. **Open** `http://<server>:8765/`. Use any username. Read the password from an administrator shell with `sudo cat /srv/h3/demo/secrets/password`. The page opens in Chinese by default; select **English** in the header to switch.

## Using the page

On **Create**, choose **Text to video**, **Keyframes FL2VA** (first frame, last frame or both) or **References R2VA** (images, video or audio).
Switching tabs automatically loads the task's official example: prompt, settings and media. Click **Load official example** to restore it.

Uploads are added to the list. Click **Remove** on each example file before uploading your own. Otherwise, the demo rejects a second first frame or keeps unwanted references. In the prompt, use the labels shown after upload, such as `<Picture 1>`, `<Video 1>` or `<Audio 1>`.

Turning a switch on enables its prerequisites. Turning it off disables any switches that depend on it.

| Switch | What it does | Output effect | Requires |
| --- | --- | --- | --- |
| Parallel layout | Tensor parallelism (TP2) within pairs, Ulysses sequence parallelism (SP2) across pairs | Rounding may differ | — |
| Veda Sparse Attention | Predicts which video attention blocks to keep (~10% with the general predictor) | Approximate; changes output | — |
| Copy Engine transport | Moves data between pairs via host RAM using GPU copy engines | Byte-identical | Parallel layout |
| Output Overlap | Sends the peer's half of the output while computing the local half | Byte-identical | Copy Engine + Veda |
| QKV Chunk Overlap | Overlaps projection and transfer across 8 token chunks | Byte-identical | Output Overlap |

Each time the inference server starts, the first request gives a deterministic result that differs from later identical requests. Compare first with first or later with later.

For R2VA with Veda on, choose **General Veda** or **R2VA Veda preview**. The preview's quality at 50 steps is unverified.
In **Advanced settings**, adjust duration (4–15 s), aspect ratio, short edge (768 px recommended), steps (1–50) and seed. Click **Generate video** to follow progress and play the result.

On the reference deployment, default T2VA (15 s, 16:9, 768p, 50 steps) took **1735.8 s** with four-GPU dense attention and **517.8 s** with all five switches on.
**Report reference** (报告参考) shows the time measured on the reference deployment for exactly the same configuration. You can ignore the slide number; it refers to our internal report.

In **Jobs**, select two or more completed jobs and click **Compare selected**. To undo a deletion, move `<data>/deleted/<id>` back into `<data>/jobs/` and restart the demo.

## Notes and troubleshooting

- **Access:** HTTP Basic authentication only, without TLS. Restrict port 8765 to trusted clients or put the demo behind an HTTPS reverse proxy.
- **Startup:** On the reference deployment, the first model load after boot took ~13 minutes. Switching inference configurations restarts the inference server (~1 minute with cached weights).
- **Queue:** Jobs run one at a time, first in, first out (FIFO).
- **After every reboot:** Re-enable GPU persistence mode with `sudo nvidia-smi -pm 1`.
- **Long prompts:** Above ~136,522 tokens at the default T2VA settings, the page disables Veda and its dependent switches. Consecutive near-limit prompts can exhaust GPU memory.
- **Logs:** Use `journalctl -u h3-demo` for systemd, `<data>/servers/<id>/engine.log` for the inference server and `<data>/jobs/<id>/request-engine.log` for a job. Here `<data>` is `/srv/h3/demo/data`.
- **Environment:** [environment/](environment/) lists the reference deployment's package versions and GPU topology.

## Licenses

The [MiniMax H3 Community License Agreement](licenses/MiniMax-H3-Community-License.txt) covers the MiniMax H3 model and official example prompts. It does not license their use in the EU, UK, South Korea or USA. See [NOTICE](NOTICE) for third-party notices.
