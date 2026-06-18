import cv2
import numpy as np
from scipy.spatial.distance import cdist


def _boundary(mask, kernel_size: int = 5):
    mask = mask.astype(np.uint8)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=1)
    eroded = cv2.erode(mask, kernel, iterations=1)
    return (dilated - eroded).astype(bool)


def binary_metrics(pred, gt, boundary_kernel: int = 5):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    if pred.sum() == 0 and gt.sum() == 0:
        hd95 = 0.0
    elif pred.sum() == 0 or gt.sum() == 0:
        hd95 = float(max(gt.shape))
    else:
        pred_pts = np.argwhere(pred)
        gt_pts = np.argwhere(gt)
        if len(pred_pts) > 4000:
            pred_pts = pred_pts[np.linspace(0, len(pred_pts) - 1, 4000).astype(int)]
        if len(gt_pts) > 4000:
            gt_pts = gt_pts[np.linspace(0, len(gt_pts) - 1, 4000).astype(int)]
        d1 = cdist(pred_pts, gt_pts).min(axis=1)
        d2 = cdist(gt_pts, pred_pts).min(axis=1)
        hd95 = float(np.percentile(np.concatenate([d1, d2]), 95))

    pred_b = _boundary(pred, boundary_kernel)
    gt_b = _boundary(gt, boundary_kernel)
    btp = np.logical_and(pred_b, gt_b).sum()
    bfp = np.logical_and(pred_b, ~gt_b).sum()
    bfn = np.logical_and(~pred_b, gt_b).sum()
    boundary_iou = btp / (btp + bfp + bfn + 1e-8)
    boundary_precision = btp / (btp + bfp + 1e-8)
    boundary_recall = btp / (btp + bfn + 1e-8)
    boundary_f1 = 2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall + 1e-8)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "hd95": float(hd95),
        "boundary_iou": float(boundary_iou),
        "boundary_f1": float(boundary_f1),
    }

