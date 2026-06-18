import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ba_lmunet.dataset import BUSIDataset
from ba_lmunet.models import build_model
from ba_lmunet.utils import count_params, ensure_dir, estimate_flops, load_config, measure_fps, save_json
from train import evaluate, write_metrics_csv


def run_test(args):
    cfg = load_config(args.config)
    root = Path(cfg["root"])
    fold = int(args.fold)
    size = int(cfg.get("input_size", 512))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = cfg.get("model_name", "ba_lmunet")
    model = build_model(model_name).to(device)
    ckpt = Path(args.ckpt) if args.ckpt else root / "experiments" / "checkpoints" / model_name / f"fold{fold}" / "best.pth"
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])

    ds = BUSIDataset(root, root / "splits_final.json", fold, train=False, size=size, augment=False)
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, int(cfg.get("num_workers", 4)) // 2),
        pin_memory=True,
    )
    result_dir = root / "experiments" / "results" / model_name / f"fold{fold}"
    pred_dir = result_dir / "predictions"
    avg, rows = evaluate(model, loader, device, int(cfg.get("boundary_kernel", 5)), pred_dir)

    write_metrics_csv(result_dir / "metrics.csv", rows)
    summary = {
        "model": model_name,
        "fold": fold,
        **avg,
        "params_m": count_params(model),
        "flops_g": estimate_flops(model, size),
        "fps": measure_fps(model, device, size),
        "ckpt": str(ckpt),
        "ckpt_epoch": int(state.get("epoch", -1)),
    }
    save_json(result_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def summarize(root, model_name="ba_lmunet", folds=5):
    root = Path(root)
    rows = []
    for fold in range(folds):
        path = root / "experiments" / "results" / model_name / f"fold{fold}" / "summary.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise FileNotFoundError("No fold summary files found.")
    keys = ["dice", "iou", "precision", "recall", "hd95", "boundary_iou", "boundary_f1", "params_m", "flops_g", "fps"]
    summary = {"model": model_name, "folds": len(rows)}
    for key in keys:
        vals = [float(r[key]) for r in rows]
        summary[f"{key}_mean"] = sum(vals) / len(vals)
        summary[f"{key}_std"] = (sum((v - summary[f"{key}_mean"]) ** 2 for v in vals) / len(vals)) ** 0.5

    out = root / "experiments" / "tables" / f"{model_name}_summary.csv"
    ensure_dir(out.parent)
    with open(out, "w", newline="") as f:
        fieldnames = list(summary.keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(summary)
    print(json.dumps(summary, indent=2))
    print(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--ckpt")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.summarize:
        summarize(cfg["root"], cfg.get("model_name", "ba_lmunet"))
    else:
        run_test(args)


if __name__ == "__main__":
    main()

