import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml


def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def estimate_flops(model, size: int = 512):
    flops = 0.0
    hooks = []
    device = next(model.parameters()).device
    was_training = model.training

    def hook(module, _inp, out):
        nonlocal flops
        if isinstance(module, nn.Conv2d):
            _b, out_channels, height, width = out.shape
            kh, kw = module.kernel_size
            in_channels = module.in_channels
            groups = module.groups
            flops += out_channels * height * width * (in_channels / groups) * kh * kw / 1e9
        elif isinstance(module, nn.ConvTranspose2d):
            _b, out_channels, height, width = out.shape
            kh, kw = module.kernel_size
            flops += out_channels * height * width * module.in_channels * kh * kw / 1e9
        elif isinstance(module, nn.Linear):
            flops += np.prod(out.shape) * module.in_features / 1e9

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            hooks.append(module.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, size, size, device=device))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return float(flops)


@torch.no_grad()
def measure_fps(model, device, size: int = 512, warmup: int = 10, repeats: int = 50):
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeats):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return repeats / (time.time() - start)

