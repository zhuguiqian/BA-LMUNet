# BA-LMUNet

Clean PyTorch implementation of **BA-LMUNet**, a boundary-aware lightweight
Mamba-style network for medical image segmentation.

This repository is a lightweight release version extracted from the experiment
workspace. It keeps only the code required for model definition, BUSI data
preparation, training, inference, and metric reporting.

## Structure

```text
ba-lmunet-github/
  ba_lmunet/
    dataset.py      # BUSI dataset and 5-fold split preparation
    losses.py       # Dice+BCE and boundary supervision
    metrics.py      # Dice, IoU, Precision, Recall, HD95, Boundary IoU/F1
    models.py       # BA-LMUNet and lightweight Mamba-style backbone
    utils.py        # seed, config, checkpoint helpers
  configs/
    busi_ba_lmunet.yaml
  scripts/
    run_busi_5fold.sh
  prepare_busi.py
  train.py
  test.py
  requirements.txt
```

## Dataset

The BUSI archive should be placed as:

```text
<workspace>/dataset/archive.zip
```

The archive is expected to contain `Dataset_BUSI_with_GT` with `benign`,
`malignant`, and `normal` folders.

Prepare resized images, binary masks, and 5-fold splits:

```bash
python prepare_busi.py --root /path/to/workspace --size 512 --folds 5 --seed 2026
```

This creates:

```text
<workspace>/data/BUSI_512/images/
<workspace>/data/BUSI_512/masks/
<workspace>/splits_final.json
```

## Training

Edit `configs/busi_ba_lmunet.yaml` and set `root` to your workspace path.

Train one fold:

```bash
python train.py --config configs/busi_ba_lmunet.yaml --fold 0
```

Run all five folds:

```bash
bash scripts/run_busi_5fold.sh configs/busi_ba_lmunet.yaml
```

Checkpoints are saved to:

```text
<workspace>/experiments/checkpoints/ba_lmunet/foldX/
```

`best.pth` and `best_dice.pth` use validation Dice selection by default.

## Testing

```bash
python test.py --config configs/busi_ba_lmunet.yaml --fold 0
```

Outputs:

```text
<workspace>/experiments/results/ba_lmunet/foldX/metrics.csv
<workspace>/experiments/results/ba_lmunet/foldX/summary.json
<workspace>/experiments/results/ba_lmunet/foldX/predictions/
```

## Notes

- The released code uses Dice as the default checkpoint selection criterion,
  because medical image segmentation is primarily an area segmentation task.
- HD95 and boundary metrics are reported as boundary quality analysis metrics.
- Boundary labels are generated from ground-truth masks using morphological
  gradient with kernel size `boundary_kernel`.

