# MiniMax H3 加速推理 Demo

[English](README.md) · 简体中文

本 Demo 提供受密码保护的网页和运行在四块 GPU 上的 MiniMax H3 推理后端。
你可以用文本（T2VA）、首尾帧（FL2VA）或参考素材（R2VA）生成带声音的视频，并对比五项加速开关的效果。

## 环境要求

| 项目 | 参考部署 |
| --- | --- |
| GPU | 4 × NVIDIA A100 80 GB PCIe，GPU0 ↔ GPU1、GPU2 ↔ GPU3 两组各用 NVLink 互连，组间走 PCIe |
| Copy Engine 传输 | 要求 GPU0 ↔ GPU2、GPU1 ↔ GPU3 均无 CUDA 对等访问（P2P）能力 |
| 系统 | Ubuntu 24.04、NVIDIA 驱动 580、CUDA 13.0、Python 3.12 |
| 主机内存 | Copy Engine 默认要求**每个 NUMA 节点**至少有 96 GiB 空闲内存，可在 `config/demo.json` 中调整 `copy_engine_min_numa_free_gib` |
| 磁盘 | 模型约 200 GB，Python 环境约 30 GB，另需空间存放生成结果 |
| 网络 | 仅安装时需要访问 GitHub、Hugging Face（或 [hf-mirror.com](https://hf-mirror.com)）、示例素材站点 `cdn.hailuoai.com` 以及 Ubuntu、NVIDIA 和 Python 软件源 |

其他硬件未经测试。后端会检查 GPU 0–3 是否均为 A100，且没有其他计算任务占用。

## 安装与启动

1. **克隆仓库。** 确认主机已安装 Git，并使用有 sudo 权限的管理员账号。如果还没有 `h3` 账号和同名用户组，先运行 `sudo useradd -m -U -s /bin/bash h3` 创建。

   ```bash
   sudo install -d -o h3 -g h3 /srv/h3
   sudo -u h3 -H git clone https://github.com/deximy/minimax-h3-accelerated-demo.git /srv/h3/app
   cd /srv/h3/app
   ```

2. **准备 GPU 主机。** 脚本会安装驱动、CUDA、编译工具、ffmpeg 和 ffprobe。中国大陆以外的用户可在 `sudo` 后加上 `CUDA_REPO_HOST=developer.download.nvidia.com`，使用 NVIDIA 全球源。

   ```bash
   sudo H3_ADMIN_USER=h3 scripts/setup-gpu-host.sh
   ```

   如果刚安装了驱动，或脚本在加载驱动时中止，请重启主机，回到 `/srv/h3/app` 目录，重新执行上面的命令。脚本可安全重复运行，并会自动重新启用持久模式。

3. **切换到 `h3` 账号。** 直到第 7 步结束都在这个 shell 中操作。

   ```bash
   sudo -iu h3
   ```

4. **下载 H3 模型和两个 Veda 预测器。** 如需使用镜像，请先执行 `export HF_ENDPOINT=https://hf-mirror.com`。

   ```bash
   cd /srv/h3/app
   H3_MODEL_ROOT=/srv/h3/models scripts/download-models.sh
   ```

   [config/demo.json](config/demo.json) 中的默认路径已与 `/srv/h3` 目录结构匹配。仅在使用其他路径时，才需修改 `model`（模型快照目录）、`predictors.general.path` 和 `predictors.r2va.path`（预测器文件）。

5. **安装两个 Python 环境。** 脚本会创建 `.venv/` 和 `.venv-veda/`，并安装固定版本的 SGLang 和 Miowtion。`setup-veda.sh` 会复用第 4 步下载的通用预测器。

   ```bash
   scripts/setup-runtime.sh
   H3_MODEL_ROOT=/srv/h3/models scripts/setup-veda.sh
   ```

   **检查 CUDA 对等访问。** 要使用 Copy Engine 传输，以下命令必须输出 `False False`：

   ```bash
   .venv-veda/bin/python -c "import torch; print(torch.cuda.can_device_access_peer(0, 2), torch.cuda.can_device_access_peer(1, 3))"
   ```

   如果任一结果为 `True`，请保持「Copy Engine 传输」关闭，这也会关闭「Output Overlap」和「QKV Chunk Overlap」。启动前，请将 `config/demo.json` 中 `default_options` 下的 `p2p`、`p2o` 和 `p2q` 设为 `false`。并行布局和 Veda 仍可使用。

6. **下载官方示例并创建单行密码文件。** 三个示例素材会保存在 `/srv/h3/demo/data/presets` 下。

   ```bash
   umask 077
   mkdir -p /srv/h3/demo/data /srv/h3/demo/secrets
   python3 scripts/fetch-demo-presets.py --data-dir /srv/h3/demo/data
   python3 -c 'import secrets; print(secrets.token_urlsafe(15))' > /srv/h3/demo/secrets/password
   chmod 600 /srv/h3/demo/secrets/password
   ```

7. **在受信任的网络中前台启动。** 启动时会按默认配置预加载 T2VA（未修改配置时开启全部五项加速）。

   ```bash
   .venv-veda/bin/python scripts/run-demo.py --data-dir /srv/h3/demo/data \
     --password-file /srv/h3/demo/secrets/password --host 0.0.0.0 --port 8765 --preload-default
   ```

8. **可选：改用 systemd 运行。** 按 Ctrl+C 停止前台进程，运行 `exit` 返回管理员账号，然后执行：

   ```bash
   cd /srv/h3/app
   sudo cp deploy/h3-demo.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now h3-demo
   ```

9. **打开** `http://<server>:8765/`。用户名任意。用管理员账号执行 `sudo cat /srv/h3/demo/secrets/password` 查看密码。页面默认为中文，点击顶部的 **English** 可切换到英文。

## 使用页面

在「生成」页选择「文生视频」「首尾帧 FL2VA」（可只用首帧或尾帧，也可两者都用）或「参考 R2VA」（支持图片、视频和音频）。
切换任务标签页时，页面会自动载入该任务的官方示例，包括提示词、设置和素材。点击「载入官方示例」可恢复示例。

上传的素材会追加到列表中。上传自己的素材前，请逐一点击「移除」清空示例素材，否则系统会拒绝第二张首帧或保留不需要的参考素材。上传后，在提示词中用页面显示的 `<Picture 1>`、`<Video 1>` 或 `<Audio 1>` 等标签指代素材。

开启某项加速时，页面会自动开启它依赖的选项；关闭时，也会自动关闭依赖它的选项。

| 开关 | 作用 | 对输出的影响 | 依赖 |
| --- | --- | --- | --- |
| 并行布局 | 组内做张量并行（TP2），组间做 Ulysses 序列并行（SP2） | 浮点舍入结果可能不同 | 无 |
| Veda Sparse Attention | 预测并保留部分视频注意力块（通用预测器约保留 10%） | 近似计算，输出会变化 | 无 |
| Copy Engine 传输 | 通过 GPU 拷贝引擎和主机内存在两组 GPU 间传输数据 | 逐字节一致 | 并行布局 |
| Output Overlap | 发送对端需要的一半输出，同时计算本端的一半 | 逐字节一致 | Copy Engine 传输 + Veda |
| QKV Chunk Overlap | 将 QKV 按 token 分成 8 块，让投影计算和传输重叠 | 逐字节一致 | Output Overlap |

每次推理服务启动后，首次请求的结果可复现，但与后续相同请求的结果不同。逐字节比较时，首次请求只与首次请求比，后续请求只与后续请求比。

R2VA 任务开启 Veda 后，可选择「通用 Veda」或「R2VA Veda 预览版」。预览版在 50 步下的画质未经验证。
在「高级设置」中可调整时长（4–15 秒）、画幅、短边（推荐 768 像素）、步数（1–50）和随机种子。点击「生成视频」即可查看进度并在完成后播放结果。

在参考部署上，默认规格的 T2VA（15 秒、16:9、768p、50 步）使用四卡稠密注意力耗时 **1735.8 秒**，开启全部五项加速后耗时 **517.8 秒**。
「报告参考」显示参考部署上完全相同配置的实测耗时。「报告参考」后面的「第 N 页」是我们内部报告的页码，可忽略。

在「任务记录」页勾选至少两个已完成的任务，点击「对比所选」即可比较。要恢复已删除的任务，将 `<data>/deleted/<id>` 移回 `<data>/jobs/` 下并重启 Demo。

## 注意事项与故障排查

- **访问安全：** 仅提供 HTTP 基本认证，不带 TLS。请限制 8765 端口只允许受信任的客户端访问，或在服务前部署 HTTPS 反向代理。
- **启动耗时：** 参考部署上，开机后首次加载模型约需 13 分钟。切换推理配置会重启推理服务，模型已缓存时约需 1 分钟。
- **排队：** 按先进先出（FIFO）的顺序运行，一次只处理一个任务。
- **每次重启主机后：** 执行 `sudo nvidia-smi -pm 1` 重新启用 GPU 持久模式。
- **长提示词：** T2VA 默认规格下，提示词超过约 136,522 个 token 时，页面会自动关闭 Veda 及依赖它的选项。连续提交接近上限的提示词可能耗尽显存。
- **日志：** 用 `journalctl -u h3-demo` 查看 systemd 服务日志。推理服务日志在 `<data>/servers/<id>/engine.log`，单个任务的日志在 `<data>/jobs/<id>/request-engine.log`。这里的 `<data>` 指 `/srv/h3/demo/data`。
- **环境信息：** [environment/](environment/) 列出了参考部署的软件包版本和 GPU 拓扑。

## 许可协议

MiniMax H3 模型和官方示例提示词受 [MiniMax H3 社区许可协议](licenses/MiniMax-H3-Community-License.txt) 约束。该协议未授权在欧盟、英国、韩国或美国使用二者。第三方声明见 [NOTICE](NOTICE)。
