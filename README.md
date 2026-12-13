# FastRender PCFlow 2 · Wan2.2 第一阶段双路径训练

默认配置 `configs/train_stage1_p5_rgb.json` 训练 Wan2.2 TI2V-5B 的完整 DiT，冻结 VAE，并使用固定参考首帧和 BF16 零文本条件。训练用 9,600 对 Magpie 视频，每对划分 5 段。片段原生分辨率为 1344×768、24 FPS，31–32 帧复制尾帧补到 33 帧。

首个预测 A 与部署时的单步预测相同。每条样本独立采样 `t` 和 `epsilon`，构造经过 `s1` 和 `s2` 的两条路径。两个中间状态和两个共同进度状态均由模型的预测推进。五个终点 MSE 的权重依次为 `0.2`、`(2+epsilon)/10`、`(2-epsilon)/10`、`0.2`、`0.2`。潜变量误差跳过固定首位置，并按实际帧数折算最后一个时间位置。只解码 A，对包括首帧在内的有效 RGB 帧计算像素 L1，权重为 1。

端点插值和 latent 误差归约使用 FP32。DiT 前向、冻结 VAE、分片梯度、AdamW 和 EMA 沿用 BF16。两条路径和逐样本的 RGB 解码分别反传，累积其到 A 的梯度后重算 A。各片段时间独立，Wan 的时间条件按样本传入。默认配置每卡 batch 为 2，梯度累积为 1，八卡全局 batch 为 16，共 3,000 次更新。

### 上游基线

以下两阶段设置对应上游基线配置 `configs/train_magpie_large_pcflow_b32.json`。

| 配置 | 第一阶段 `short` | 第二阶段 `full` |
| --- | --- | --- |
| 原始视频数 | 9,600 | 20,997 |
| 训练片段 | 每条原视频分为 5 段，补齐到 33 帧 | 158 帧完整视频，补齐到 161 帧 |
| 分辨率 / 帧率 | 1344×768 / 24 FPS | 1344×768 / 24 FPS |
| GPU / 每卡 batch | 8 / 4 | 8 / 4 |
| 全局 batch / 梯度累积 | 32 / 1 | 32 / 1 |
| loss 前向分组 | 每卡逐条处理，4 次反向后更新一次 | 每卡逐条处理，4 次反向后更新一次 |
| 优化器步数 | 1,500 | 1,200 |
| 学习率 | 100 步线性预热至 2e-5，随后固定 | 固定 1e-5 |
| EMA | 0.995 | 0.995 |
| progress | 50% 取 p=0，其余均匀采样 [0,1) | 均匀采样 [0,0.95) |
| 训练目标 | `(1-p) × latent endpoint MSE` | `(1-p) × [LCFM + λ(p) × LCPL]` |

第二阶段 `LCFM = endpoint consistency MSE + 0.001 × velocity consistency MSE`，`λ(p)=max(0,p-0.5)`。Internal LCPL 比较 student 与 teacher 在冻结 Wan decoder 五层上的归一化特征，原始层权重为 `[1, 0.5, 0.25, 0.125, 1]`，计算前归一化。它不使用外部 LPIPS、DISTS 或图像梯度损失，也不使用梯度对齐。方程、取层与视频时间窗口适配见 [loss 说明](docs/pcflow_losses.md)。

## 显存与参数更新

模型权重、计算内核、FSDP 梯度归约、AdamW 一二阶矩和 EMA 权重使用 BF16。AdamW 对二阶矩、权重和 EMA 的小幅增量采用 BF16 随机舍入。PyTorch 内核的内部累加精度由算子决定。

每个 DiT block 使用 activation checkpointing。第一阶段对两条样本的 DiT 前向一起计算，RGB 解码逐条处理。默认保留 GPU 上的 VAE 因果缓存以减少重算。CUDA DiT 前向和反向的 SDPA 优先使用 PyTorch 内置 FlashAttention，条件不满足时回退到 memory-efficient SDPA。Internal LCPL 在最多 5 个连续 latent 时间位置上取特征，前缀用于建立因果缓存。全局梯度裁剪阈值为 1.0。

配置的显存检查上限为每卡 75 GiB，正式八卡训练前按下方命令检查当前设备。按 50 亿参数估算，一份完整 BF16 checkpoint 约 47 GiB，保留两个阶段并同时写入下一份 checkpoint 时预留约 140 GiB。

## 数据与环境

建议使用 Linux、Python 3.12 和匹配的 NVIDIA 驱动。先为目标 CUDA 环境安装 `requirements.txt` 指定版本的 PyTorch 与 torchvision，再安装其余依赖：

```bash
cd fastrender-pcflow2-stage1-wan22-5b
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 模型和数据目录

所有配置路径均相对于项目工作目录。可直接在 JSON 中改为自己的位置；启动脚本的缓存默认写入项目下 `.cache/`，也可通过 `TMPDIR`、`XDG_CACHE_HOME`、`TORCH_HOME`、`HF_HOME` 等环境变量覆盖。

```text
fastrender-pcflow2-stage1-wan22-5b/
├── configs/train_stage1_p5_rgb.json
├── configs/magpie_all_shards.json
├── models/Wan2.2-TI2V-5B/        # 自行准备原始模型 snapshot
└── data/FastRender/
    ├── train/magpie/             # 自行准备 Magpie tar 分片
    └── validation/              # 可选验证媒体，包内不提供
```

默认配置需要 DiT 的 safetensors index 与分片和 `Wan2.2_VAE.pth`。tar 样本包含同名前缀的 `condition.mp4`、`render.mp4`、`first_frame.png` 与 JSON 元数据。默认配置从 30,597 条原始视频中按 seed=42 划出第一阶段样本。

完整目录格式、自制数据约定和代理类型见 [数据说明](docs/data.md)。本压缩包不含模型权重、训练数据、validation 媒体、checkpoint 或训练日志。

### 上游文本配置的 prompt 索引

```bash
python prompt_rewrite.py --config configs/train_magpie_large_pcflow_b32.json
```

脚本从 tar 元数据提取正文并进行确定性的文本整理，使用本地 tokenizer 统计 token 长度，输出到配置中的 `prompt_index`。代理类型标签与固定说明在编码前加入；切片继承原视频的正文和类型。

### 准备验证媒体

`validation.py` 是验证逻辑源码，保留在包内；历史生成视频和媒体文件不在包中。需要默认 Magpie 验证集时可显式下载：

```bash
python validation.py --config configs/train_stage1_p5_rgb.json
```

不需要验证时，将配置中的 `validation` 设为 `null`。自备 case 时按 [数据说明](docs/data.md) 中的目录约定准备媒体并修改 `validation.cases`。

## 预检与启动

以下命令在项目根目录执行，默认使用项目的 `.venv/bin/python`，也可通过 `PYTHON` 环境变量选择解释器。只在显式执行命令时启动训练，包内不含服务器专用队列或后台监控任务。

```bash
# CPU 测试
python -m unittest discover -s tests -v

# 第一阶段真实 batch 的两步 GPU 预检，更新仅在内存中保留
bash scripts/train_pcflow_curriculum.sh preflight short 2

# 正式训练第一阶段
bash scripts/train_pcflow_curriculum.sh train
```

预检只在内存中更新模型。正式训练输出到 `output/fastrender-pcflow2-stage1-wan22-5b/short/`。每 100 个优化器步保存实况 DiT、EMA DiT 和训练状态，再用 EMA 对原有五个验证样本各生成一段完整视频和一段首个短片段视频。完整视频为 158 帧，短片为 32 帧。按上游规则保留最新完整 checkpoint 和历次验证视频。

中断后从最新完整检查点恢复实况 DiT、AdamW、EMA 和所有 rank 的随机状态。数据采样按固定种子和已完成步数定位。恢复时使用同一份训练配置、GPU 数量和顺序。若要在指定步暂停，用 `--stop-after-step` 保存后退出，再用 `--resume` 继续。

```bash
# 可选，在第 300 步保存并退出
bash scripts/train_pcflow_curriculum.sh train --stop-after-step 300

# 接着从第 301 步训练
bash scripts/train_pcflow_curriculum.sh train --resume
```

一步推理默认优先选 EMA，传 `--weights live` 可显式选实况权重。代理和首帧需为原始 1344×768。

```bash
python train_large.py render \
  --checkpoint output/fastrender-pcflow2-stage1-wan22-5b/short/last \
  --proxy examples/proxy.mp4 --reference examples/reference.png \
  --proxy-type graybox \
  --steps 1 --output output/prediction.mp4
```

## 代码与参考

- `train_large.py`、`large_dit.py`：完整 DiT 的 FSDP2 训练与 checkpoint。
- `stage1_p5_rgb.py` 和 `curriculum_bridge.py` 实现双路径和 RGB 像素监督，配置决定使用的训练目标。
- `pcflow_bridge.py`、`pcflow_losses.py`、`pcflow_decoder.py`：PCFlow 目标与 Internal LCPL。
- `forward_precision.py` 配置 BF16 旋转位置编码和融合注意力。`bf16_adamw.py` 和 `training_microbatch.py` 管理参数更新与前向分组。
- `solar_pairs.py`、`prompt_rewrite.py`、`validation.py`：数据、文本与可选验证。

项目基于 [FastRender PCFlow 2](https://github.com/ShanwenTan/fastrender-pcflow2/tree/8b79dbf28842a7a664bc626d9ce599d8645575f4)。上游 PCFlow 目标参考 [论文](https://arxiv.org/abs/2608.10544v1) 和 [官方实现](https://github.com/aiimaginglab/PCFlow)，参考 commit 为 `2028210a4252a088891744e35a6e47778c1d7266`。
