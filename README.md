# FastRender PCFlow 2 · Stage 1 P5 RGB

基于 Wan2.2 TI2V-5B 的代理视频到 RGB 视频训练代码。输入逐帧对齐的结构代理、RGB 首帧和文本，训练完整 DiT；VAE 与文本编码器保持冻结。代理类型支持 `graybox`、`semantic`、`depth` 和 `coarse_mesh`。

默认配置 `configs/train_stage1_p5_rgb.json` 只训练第一阶段。每卡 batch 为 **2**，八卡全局 batch 为 **16**。每条视频先走固定 `p=0`，再走 4 个均匀采样的 `p∈[0,1)`。每个起点保留原有的 `(1-p) × latent endpoint MSE`，取五项平均。

固定起点的预测 latent 由冻结的 Wan VAE 解码，与全部真实 RGB 帧计算像素 L1，权重为 `1.0`。四个随机起点的速度分别与固定起点的速度做余弦方向约束，固定起点的速度在这一项停止梯度，方向项均值的权重为 `0.01`。每个起点前向后立即反传，下一起点共用该条样本已编码的输入。

训练仍使用 1344×768、24 FPS、BF16 和 1,500 个优化器步。训练片段为 31–32 帧，模型输入补齐到 33 帧。验证与推理仍用一步 Euler。训练时显存检查上限按配置与物理显存的较小值执行。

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

DiT、冻结文本编码器、VAE（含 Internal LCPL decoder）、前向与反向、FSDP 梯度归约、损失、AdamW 一二阶矩和 EMA 权重均使用 BF16。AdamW 对二阶矩、权重和 EMA 的小幅增量采用 BF16 随机舍入。PyTorch 内核的内部累加精度由算子决定。

每个 DiT block 使用 BF16 activation checkpointing。原始分辨率下每卡逐条反向，4 条样本共享该卡本次更新的训练 progress。各条损失按样本数加权，仍每卡 4 条更新一次。CUDA DiT 前向和反向的 SDPA 优先使用 PyTorch 内置 FlashAttention，条件不满足时回退到 memory-efficient SDPA。Internal LCPL 在最多 5 个连续 latent 时间位置上取特征，前缀用于建立因果缓存。全局梯度裁剪阈值为 1.0。

配置的显存检查上限为每卡 75 GiB，两阶段均需在实际八卡环境预检。按 50 亿参数估算，一份完整 BF16 checkpoint 约 47 GiB，保留两个阶段并同时写入下一份 checkpoint 时预留约 140 GiB。

## 数据与环境

建议使用 Linux、Python 3.12 和匹配的 NVIDIA 驱动。先为目标 CUDA 环境安装 `requirements.txt` 指定版本的 PyTorch 与 torchvision，再安装其余依赖：

```bash
cd fastrender-pcflow2-stage1-p5-rgb
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 模型和数据目录

所有配置路径均相对于项目工作目录。可直接在 JSON 中改为自己的位置；启动脚本的缓存默认写入项目下 `.cache/`，也可通过 `TMPDIR`、`XDG_CACHE_HOME`、`TORCH_HOME`、`HF_HOME` 等环境变量覆盖。

```text
fastrender_large_pcflow_bs32/
├── configs/train_magpie_large_pcflow_b32.json
├── configs/magpie_all_shards.json
├── models/Wan2.2-TI2V-5B/        # 自行准备原始模型 snapshot
└── data/FastRender/
    ├── train/magpie/             # 自行准备 Magpie tar 分片
    ├── magpie_prompts.jsonl      # 运行 prompt_rewrite.py 生成
    └── validation/              # 可选验证媒体，包内不提供
```

模型目录需要 DiT 的 safetensors index 与分片、`Wan2.2_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/` tokenizer。tar 样本包含同名前缀的 `condition.mp4`、`render.mp4`、`first_frame.png` 与 JSON 元数据。默认配置检查 30,597 条原始视频，并按 seed=42 稳定划分两个阶段。

完整目录格式、自制数据约定和代理类型见 [数据说明](docs/data.md)。本压缩包不含模型权重、训练数据、validation 媒体、checkpoint 或训练日志。

### 生成 FastRender 的 prompt 索引

```bash
python prompt_rewrite.py --config configs/train_stage1_p5_rgb.json
```

脚本从 tar 元数据提取正文并进行确定性的文本整理，使用本地 tokenizer 统计 token 长度，输出到配置中的 `prompt_index`。代理类型标签与固定说明在编码前加入；切片继承原视频的正文和类型。

### 准备验证媒体

`validation.py` 是验证逻辑源码，保留在包内；历史生成视频和媒体文件不在包中。需要默认 Magpie 验证集时可显式下载：

```bash
python validation.py --config configs/train_stage1_p5_rgb.json
```

不需要验证时，将配置中的 `validation` 设为 `null`。自备 case 时按 [数据说明](docs/data.md) 中的目录约定准备媒体并修改 `validation.cases`。

## 预检与启动

以下命令在项目根目录执行，使用已激活环境中的 `python`；也可通过 `PYTHON` 环境变量选择解释器。只在显式执行命令时启动训练，包内不含服务器专用队列或后台监控任务。

```bash
# CPU 测试
python -m unittest discover -s tests -v

# 第一阶段真实 batch 的两步 GPU 预检，更新仅在内存中保留
bash scripts/train_pcflow_curriculum.sh preflight short 2

# 正式训练第一阶段
bash scripts/train_pcflow_curriculum.sh train
```

预检只在内存中更新模型。正式训练输出到 `output/fastrender-pcflow2-stage1-p5-rgb/short/`。每 100 个优化器步保存实况 DiT、EMA DiT 和训练状态，再用 EMA 对原有五个验证样本各生成一段完整视频和一段首个短片段视频。完整视频为 158 帧，短片为 32 帧。按上游规则保留最新完整 checkpoint 和历次验证视频。

中断后可以从最新检查点恢复 AdamW、EMA、随机状态和预热步数。恢复时使用原来的配置和卡数。

```bash
torchrun --standalone --nproc_per_node=8 train_large.py train --stage short --resume
```

一步推理默认优先选 EMA，传 `--weights live` 可显式选实况权重。代理和首帧需为原始 1344×768。

```bash
python train_large.py render \
  --checkpoint output/fastrender-pcflow2-stage1-p5-rgb/short/last \
  --proxy examples/proxy.mp4 --reference examples/reference.png \
  --prompt "A camera moves through the scene." --proxy-type graybox \
  --steps 1 --output output/prediction.mp4
```

## 代码与参考

- `train_large.py`、`large_dit.py`：完整 DiT 的 FSDP2 训练与 checkpoint。
- `stage1_p5_rgb.py` 和 `curriculum_bridge.py` 实现五起点和 RGB 像素监督，配置决定使用的训练目标。
- `pcflow_bridge.py`、`pcflow_losses.py`、`pcflow_decoder.py`：PCFlow 目标与 Internal LCPL。
- `forward_precision.py` 配置 BF16 旋转位置编码和融合注意力。`bf16_adamw.py` 和 `training_microbatch.py` 管理参数更新与前向分组。
- `solar_pairs.py`、`prompt_rewrite.py`、`validation.py`：数据、文本与可选验证。

项目基于 [FastRender PCFlow 2](https://github.com/ShanwenTan/fastrender-pcflow2/tree/8b79dbf28842a7a664bc626d9ce599d8645575f4)。上游 PCFlow 目标参考 [论文](https://arxiv.org/abs/2608.10544v1) 和 [官方实现](https://github.com/aiimaginglab/PCFlow)，参考 commit 为 `2028210a4252a088891744e35a6e47778c1d7266`。
