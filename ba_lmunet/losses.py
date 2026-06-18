import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps: float = 1e-6):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(2, 3))
    denom = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def boundary_from_mask(mask, kernel_size: int = 5):
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


def segmentation_loss(output, target, boundary_weight: float = 0.5, boundary_kernel: int = 5):
    logits = output["mask"] if isinstance(output, dict) else output
    loss = dice_loss(logits, target)
    loss = loss + F.binary_cross_entropy_with_logits(logits, target)

    if isinstance(output, dict) and "boundary" in output and boundary_weight > 0:
        boundary_target = boundary_from_mask(target, boundary_kernel)
        loss = loss + boundary_weight * F.binary_cross_entropy_with_logits(output["boundary"], boundary_target)
    return loss

