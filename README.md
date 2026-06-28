# BA-LMUNet

BA-LMUNet 是一个面向医学图像分割的边界感知轻量级 Mamba 风格网络实现。本仓库是从实验工作区整理出的轻量发布版本，仅保留模型定义、BUSI 数据集预处理、训练、测试和指标统计所需代码。

当前默认模型 `ba_lmunet` 采用 encoder-prior 边界先验设计，对应实验脚本 `medical_seg_exp_encoder_boundary.py` 的数据流：网络从编码器多尺度特征 `F1-F4` 中重建边界先验 `P_b`，再通过 BAFF 模块将该边界先验注入解码器多尺度特征。旧的 decoder-side boundary 版本仍保留为 `ba_lmunet_decoder`，仅用于对照或消融。

## 目录结构

```text
ba-lmunet-github/
  ba_lmunet/
    dataset.py      # BUSI 数据集读取与 5-fold 划分
    losses.py       # Dice+BCE 与辅助边界监督
    metrics.py      # Dice、IoU、Precision、Recall、HD95、Boundary IoU/F1
    models.py       # BA-LMUNet 与轻量级 Mamba 风格骨干
    utils.py        # 随机种子、配置、checkpoint 与效率统计工具
  configs/
    busi_ba_lmunet.yaml
  scripts/
    run_busi_5fold.sh
  prepare_busi.py
  train.py
  test.py
  requirements.txt
```

## 方法概述

BA-LMUNet 的主要流程如下：

```text
输入图像
  ↓
轻量级 Mamba 编码器
  ↓
F1, F2, F3, F4, F5
  ↓
F1-F4 → 1×1 Conv → 尺度对齐 → concat → boundary_fuse
  ↓
边界先验 P_b
  ↓
Decoder:
  D4 = Up(F5, F4) → BAFF(D4, P_b)
  D3 = Up(D4, F3) → BAFF(D3, P_b)
  D2 = Up(D3, F2) → BAFF(D2, P_b)
  D1 = Up(D2, F1) → BAFF(D1, P_b)
  ↓
1×1 Conv
  ↓
分割结果
```

模型输出为：

```python
{
    "mask": mask_logits,
    "boundary": boundary_prior_logits,
}
```

其中：

- `mask` 用于最终二分类分割；
- `boundary` 由编码器 `F1-F4` 重建得到，用于辅助边界监督；
- `P_b` 同时作为 BAFF 的边界调制信号，注入解码阶段多尺度特征。

## 数据集准备

请将 BUSI 数据集压缩包放置为：

```text
<workspace>/dataset/archive.zip
```

压缩包中应包含 `Dataset_BUSI_with_GT`，并具有 `benign`、`malignant` 和 `normal` 三类文件夹。

执行预处理：

```bash
python prepare_busi.py --root /path/to/workspace --size 512 --folds 5 --seed 2026
```

该命令会生成：

```text
<workspace>/data/BUSI_512/images/
<workspace>/data/BUSI_512/masks/
<workspace>/splits_final.json
```

## 训练

先修改 `configs/busi_ba_lmunet.yaml` 中的 `root`，使其指向你的工作目录。

默认配置为：

```yaml
model_name: ba_lmunet
input_size: 512
batch_size: 8
epochs: 200
learning_rate: 0.0001
weight_decay: 0.0001
selection_metric: dice
boundary_weight: 0.5
boundary_kernel: 5
```

训练单个 fold：

```bash
python train.py --config configs/busi_ba_lmunet.yaml --fold 0
```

训练 5-fold：

```bash
bash scripts/run_busi_5fold.sh configs/busi_ba_lmunet.yaml
```

checkpoint 保存到：

```text
<workspace>/experiments/checkpoints/ba_lmunet/foldX/
```

默认使用验证集 Dice 选择 `best.pth` 和 `best_dice.pth`。同时也会保存 `best_hd95.pth`，便于边界距离分析。

## 测试

测试单个 fold：

```bash
python test.py --config configs/busi_ba_lmunet.yaml --fold 0
```

指定 checkpoint：

```bash
python test.py \
  --config configs/busi_ba_lmunet.yaml \
  --fold 0 \
  --ckpt /path/to/best.pth
```

测试输出：

```text
<workspace>/experiments/results/ba_lmunet/foldX/metrics.csv
<workspace>/experiments/results/ba_lmunet/foldX/summary.json
<workspace>/experiments/results/ba_lmunet/foldX/predictions/
```

汇总 5-fold：

```bash
python test.py --config configs/busi_ba_lmunet.yaml --summarize
```

## 指标

代码默认统计：

- Dice
- IoU
- Precision
- Recall
- HD95
- Boundary IoU
- Boundary F1

边界指标通过形态学边界带计算。边界标签由真实 mask 生成：

```text
Y_b = dilate(Y, k) - erode(Y, k)
```

其中 `k` 由配置项 `boundary_kernel` 控制，默认值为 `5`。

## 模型入口

默认模型：

```python
from ba_lmunet.models import build_model

model = build_model("ba_lmunet")
```

可用模型名：

```text
ba_lmunet          # 默认，encoder F1-F4 边界先验重建 + BAFF 注入
ba_lmunet_encprior # 与 ba_lmunet 等价
ba_lmunet_decoder  # 旧版 decoder-side boundary head，仅用于对照
```

## 说明

- 本仓库默认采用 Dice 作为 checkpoint 选择准则，因为医学图像分割的主任务仍是区域分割。
- HD95、Boundary IoU 和 Boundary F1 作为边界质量分析指标报告。
- 当前实现中的 `LiteMambaBlock` 是轻量二维空间状态混合近似模块，避免依赖额外 CUDA 扩展，便于复现和部署。
- 本仓库主要面向 BUSI 二分类病灶分割实验，迁移到其他数据集时需要根据数据格式调整 dataset 和 split 文件。
