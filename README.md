# RVQ: Residual Vector Quantization Audio Autoencoder

本仓库包含两套实现：

- 单文件版本：`rvq.py` — 便于快速阅读与参考。
- 模块化版本：`rvq_core/` + `tools/train.py` — 结构清晰、便于扩展与复用，推荐使用。

## 特色
- 编码器/解码器 + 残差向量量化（RVQ）
- GAN 判别器与多分辨率 STFT 损失
- `accelerate` 多设备训练、`tensorboard` 日志

## 安装
建议 Python 3.9+。

方式一：直接安装依赖

```bash
pip install -r requirements.txt
```

方式二：可编辑安装（便于导入 `rvq_core` 和命令行）

```bash
pip install -e .
```

> 若需 GPU，请根据系统与 CUDA 版本选择合适的 PyTorch 轮子：参考 https://pytorch.org/get-started/locally/

## 数据准备
`AudioDataset` 会递归扫描 `--data_dir` 下的 `.wav` 文件；若采样率与 `--sample_rate` 不一致将自动重采样；每个样本会随机裁剪或零填充到 `--segment_length`。

```
<data_dir>/
  ├─ speaker_a/clip1.wav
  ├─ speaker_a/clip2.wav
  └─ speaker_b/clip3.wav
```

## 训练（模块化版本）
方式一：通过模块运行

```bash
python -m tools.train \
  --data_dir /path/to/data \
  --ckpt_dir runs/rvq_exp \
  --epochs 200 \
  --batch_size 32 \
  --segment_length 24000 \
  --sample_rate 24000
```

方式二：安装后使用命令行（安装 `-e .` 后）

```bash
rvq-train --data_dir /path/to/data --ckpt_dir runs/rvq_exp
```

## 单文件版本
`rvq.py` 为最初的单文件实现，便于对照阅读；推荐在模块化版本上进行训练与开发。

## 代码结构
```
rvq_core/
  data/               # 数据集与载入
  engine/             # 训练循环与配置
  losses/             # STFT / GAN / 辅助损失
  models/             # 编码器/解码器/量化器/判别器
  optim/              # 学习率调度等
tools/
  train.py            # 训练入口（也暴露为 rvq-train）
rvq.py                # 单文件版本（保留）
```
