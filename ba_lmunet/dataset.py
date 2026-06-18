import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_image(path, size: int = 512, mask: bool = False):
    if mask:
        arr = np.array(Image.open(path).convert("L"))
        arr = (arr > 0).astype(np.uint8) * 255
        interpolation = cv2.INTER_NEAREST
    else:
        arr = np.array(Image.open(path).convert("RGB"))
        interpolation = cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interpolation)


def find_busi_root(root):
    matches = list(Path(root).rglob("Dataset_BUSI_with_GT"))
    return matches[0] if matches else None


def prepare_busi(root, size: int = 512, folds: int = 5, seed: int = 2026):
    root = Path(root)
    archive = root / "dataset" / "archive.zip"
    raw_dir = root / "data" / "BUSI_raw"
    proc_dir = root / "data" / f"BUSI_{size}"
    image_dir = proc_dir / "images"
    mask_dir = proc_dir / "masks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    if archive.exists() and find_busi_root(raw_dir) is None:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw_dir)

    busi_root = find_busi_root(raw_dir)
    if busi_root is None:
        raise FileNotFoundError(
            f"Dataset_BUSI_with_GT not found. Put BUSI archive at {archive} or extract it under {raw_dir}."
        )

    cases = []
    for cls in ["benign", "malignant", "normal"]:
        cls_dir = busi_root / cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.png")):
            if "mask" in img_path.stem:
                continue
            mask_paths = sorted(cls_dir.glob(img_path.stem + "_mask*.png"))
            img = read_image(img_path, size=size, mask=False)
            mask = np.zeros((size, size), dtype=np.uint8)
            for mask_path in mask_paths:
                mask = np.maximum(mask, read_image(mask_path, size=size, mask=True))
            case_id = f"{cls}_{len(cases):04d}"
            Image.fromarray(img).save(image_dir / f"{case_id}.png")
            Image.fromarray(mask).save(mask_dir / f"{case_id}.png")
            cases.append(case_id)

    cases = sorted(cases)
    rng = random.Random(seed)
    rng.shuffle(cases)
    fold_ids = [[] for _ in range(folds)]
    for idx, case_id in enumerate(cases):
        fold_ids[idx % folds].append(case_id)

    splits = []
    for fold in range(folds):
        val = sorted(fold_ids[fold])
        train = sorted([case_id for idx, ids in enumerate(fold_ids) if idx != fold for case_id in ids])
        splits.append({"fold": fold, "train": train, "test": val})

    split_path = root / "splits_final.json"
    split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return {"num_cases": len(cases), "data_dir": str(proc_dir), "split_path": str(split_path)}


class BUSIDataset(Dataset):
    def __init__(self, root, split_json, fold: int, train: bool, size: int = 512, augment: bool = True):
        self.root = Path(root)
        self.data_dir = self.root / "data" / f"BUSI_{size}"
        splits = json.loads(Path(split_json).read_text(encoding="utf-8"))
        split = [x for x in splits if x["fold"] == fold][0]
        self.ids = split["train"] if train else split["test"]
        self.size = size
        self.augment = augment and train

    def __len__(self):
        return len(self.ids)

    def _augment(self, img, mask):
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1])
            mask = np.ascontiguousarray(mask[::-1])
        if random.random() < 0.5:
            angle = random.uniform(-20, 20)
            scale = random.uniform(0.85, 1.15)
            matrix = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), angle, scale)
            img = cv2.warpAffine(
                img,
                matrix,
                (self.size, self.size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            mask = cv2.warpAffine(
                mask,
                matrix,
                (self.size, self.size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        if random.random() < 0.5:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return img, mask

    def __getitem__(self, index):
        case_id = self.ids[index]
        img = read_image(self.data_dir / "images" / f"{case_id}.png", self.size, mask=False)
        mask = read_image(self.data_dir / "masks" / f"{case_id}.png", self.size, mask=True)
        if self.augment:
            img, mask = self._augment(img, mask)
        img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy((mask > 0).astype(np.float32))[None]
        return img, mask, case_id

