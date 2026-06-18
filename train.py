import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from ba_lmunet.dataset import BUSIDataset
from ba_lmunet.losses import segmentation_loss
from ba_lmunet.metrics import binary_metrics
from ba_lmunet.models import build_model
from ba_lmunet.utils import count_params, ensure_dir, estimate_flops, load_config, save_json, seed_everything


@torch.no_grad()
def evaluate(model, loader, device, boundary_kernel: int = 5, save_dir=None):
    model.eval()
    rows = []
    if save_dir is not None:
        ensure_dir(save_dir)
    for image, mask, case_id in loader:
        image = image.to(device, non_blocking=True)
        output = model(image)
        logits = output["mask"] if isinstance(output, dict) else output
        prob = torch.sigmoid(logits).detach().cpu().numpy()[:, 0]
        gt = mask.numpy()[:, 0]
        for idx, cid in enumerate(case_id):
            pred = (prob[idx] >= 0.5).astype(np.uint8)
            target = (gt[idx] >= 0.5).astype(np.uint8)
            metrics = binary_metrics(pred, target, boundary_kernel)
            metrics["case"] = cid
            rows.append(metrics)
            if save_dir is not None:
                Image.fromarray(pred * 255).save(Path(save_dir) / f"{cid}.png")
    avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "case"}
    return avg, rows


def write_metrics_csv(path, rows):
    ensure_dir(Path(path).parent)
    fieldnames = ["case", "dice", "iou", "precision", "recall", "hd95", "boundary_iou", "boundary_f1"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["root"])
    fold = args.fold
    seed_everything(int(cfg.get("seed", 2026)) + fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    size = int(cfg.get("input_size", 512))
    train_ds = BUSIDataset(root, root / "splits_final.json", fold, train=True, size=size, augment=True)
    val_ds = BUSIDataset(root, root / "splits_final.json", fold, train=False, size=size, augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 4)),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, int(cfg.get("num_workers", 4)) // 2),
        pin_memory=True,
    )

    model = build_model(cfg.get("model_name", "ba_lmunet")).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 1e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(cfg.get("epochs", 200))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    model_name = cfg.get("model_name", "ba_lmunet")
    ckpt_dir = root / "experiments" / "checkpoints" / model_name / f"fold{fold}"
    log_dir = root / "experiments" / "logs" / model_name / f"fold{fold}"
    ensure_dir(ckpt_dir)
    ensure_dir(log_dir)
    log_path = log_dir / "train.log"

    best_dice = -1.0
    best_hd95 = float("inf")
    best_selected = -1.0
    selection_metric = cfg.get("selection_metric", "dice")
    boundary_weight = float(cfg.get("boundary_weight", 0.5))
    boundary_kernel = int(cfg.get("boundary_kernel", 5))

    with open(log_path, "a", buffering=1) as log:
        log.write(
            f"model={model_name} fold={fold} paramsM={count_params(model):.3f} "
            f"flopsG={estimate_flops(model, size):.3f} selection_metric={selection_metric}\n"
        )
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"{model_name} fold{fold} epoch{epoch}", leave=False)
            for image, mask, _case_id in pbar:
                image = image.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    output = model(image)
                    loss = segmentation_loss(output, mask, boundary_weight, boundary_kernel)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach().cpu()))
            scheduler.step()

            if epoch == 1 or epoch % int(cfg.get("val_interval", 5)) == 0 or epoch == epochs:
                avg, _ = evaluate(model, val_loader, device, boundary_kernel)
                state = {"model": model.state_dict(), "epoch": epoch, "metrics": avg, "cfg": cfg}
                torch.save(state, ckpt_dir / "last.pth")
                if avg["dice"] > best_dice:
                    best_dice = avg["dice"]
                    torch.save(state, ckpt_dir / "best_dice.pth")
                if avg["hd95"] < best_hd95:
                    best_hd95 = avg["hd95"]
                    torch.save(state, ckpt_dir / "best_hd95.pth")
                selected = avg["dice"] if selection_metric == "dice" else -avg["hd95"]
                if selected > best_selected:
                    best_selected = selected
                    torch.save(state, ckpt_dir / "best.pth")
                line = (
                    f"epoch={epoch} loss={np.mean(losses):.5f} dice={avg['dice']:.5f} "
                    f"iou={avg['iou']:.5f} precision={avg['precision']:.5f} "
                    f"recall={avg['recall']:.5f} hd95={avg['hd95']:.3f} "
                    f"boundary_f1={avg['boundary_f1']:.5f}\n"
                )
                print(line.strip())
                log.write(line)

    # Evaluate best checkpoint after training.
    import test as test_module

    test_args = argparse.Namespace(config=args.config, fold=fold, ckpt=str(ckpt_dir / "best.pth"))
    test_module.run_test(test_args)


if __name__ == "__main__":
    main()

