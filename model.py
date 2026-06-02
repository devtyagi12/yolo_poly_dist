import argparse
import math
import os
import time
import yaml
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from model   import YOLOv8CustomModel
from loss    import CombinedLoss
from dataset import build_datasets, collate_fn, PIXEL_STRIDES


# ---------------------------------------------------------------------------
# LR schedule: linear warmup + cosine decay (YOLOv8 style)
# ---------------------------------------------------------------------------

def build_scheduler(optimizer, cfg, num_batches_per_epoch):
    warmup_epochs = cfg.get("warmup_epochs", 3)
    total_epochs  = cfg["epochs"]
    lrf           = cfg.get("lrf", 0.01)   # final lr factor

    warmup_iters  = warmup_epochs * num_batches_per_epoch
    total_iters   = total_epochs  * num_batches_per_epoch

    def lr_lambda(it):
        if it &lt; warmup_iters:
            return (it + 1) / warmup_iters
        t = (it - warmup_iters) / max(total_iters - warmup_iters, 1)
        return lrf + 0.5 * (1 - lrf) * (1 + math.cos(math.pi * t))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Prepare per-stride polygon targets from collated batch
# ---------------------------------------------------------------------------

def select_poly_targets_for_stride(batch, stride_idx):
    """
    The collated batch stores poly targets for all 3 strides.
    This returns the (B, max_det, *) slice for one stride index.
    """
    return {
        "gt_labels":       batch["gt_labels"],
        "gt_bboxes":       batch["gt_bboxes"],
        "mask_gt":         batch["mask_gt"],
        "gt_log_dist":     batch["gt_log_dist"],
        # index stride dimension (dim=1 in the (B,3,D,*) tensors)
        "gt_poly_origins": batch["gt_poly_origins"][:, stride_idx],
        "gt_poly_dist":    batch["gt_poly_dist"]   [:, stride_idx],
        "gt_poly_frac":    batch["gt_poly_frac"]   [:, stride_idx],
        "gt_poly_conf":    batch["gt_poly_conf"]   [:, stride_idx],
    }


def merge_poly_targets(batch):
    """
    CombinedLoss needs one set of GT polygon tensors (B, max_det, 24).
    We pick the stride-0 (stride=8) targets for the assigner, since the
    assigner maps anchors to GTs and then loss.py uses gt_idx to gather
    the right per-object targets regardless of scale.

    For the multi-scale case the loss code must select the appropriate
    stride slice per anchor. Here we pass all strides stacked on dim=1
    and let CombinedLoss index by stride level via gt_idx.
    """
    return {
        "gt_labels":       batch["gt_labels"],
        "gt_bboxes":       batch["gt_bboxes"],
        "mask_gt":         batch["mask_gt"],
        "gt_log_dist":     batch["gt_log_dist"],
        "gt_poly_origins": batch["gt_poly_origins"],  # (B,3,D,2)
        "gt_poly_dist":    batch["gt_poly_dist"],     # (B,3,D,24)
        "gt_poly_frac":    batch["gt_poly_frac"],     # (B,3,D,24)
        "gt_poly_conf":    batch["gt_poly_conf"],     # (B,3,D,24)
    }


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train(cfg: dict):
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    save_dir = Path(cfg.get("save_dir", "runs/train"))
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── datasets &amp; loaders ──────────────────────────────────────────────────
    train_ds = build_datasets(cfg, split="train")
    val_ds   = build_datasets({
        "poly_img_dir":   cfg.get("val_poly_img_dir",   cfg["poly_img_dir"]),
        "poly_label_dir": cfg.get("val_poly_label_dir", cfg["poly_label_dir"]),
        "dist_img_dir":   cfg.get("val_dist_img_dir",   cfg["dist_img_dir"]),
        "dist_label_dir": cfg.get("val_dist_label_dir", cfg["dist_label_dir"]),
        "img_size":       cfg.get("img_size", 640),
    }, split="val")

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg.get("batch_size", 16),
        shuffle     = True,
        num_workers = cfg.get("num_workers", 4),
        pin_memory  = True,
        collate_fn  = collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg.get("batch_size", 16),
        shuffle     = False,
        num_workers = cfg.get("num_workers", 4),
        pin_memory  = True,
        collate_fn  = collate_fn,
    )

    # ── model ────────────────────────────────────────────────────────────────
    model = YOLOv8CustomModel(
        nc         = cfg["nc"],
        num_points = 12,
        reg_max    = cfg.get("reg_max", 16),
        w          = cfg.get("width_mult", 0.50),
        d          = cfg.get("depth_mult", 0.33),
    ).to(device)

    if cfg.get("pretrained"):
        model.load_yolov8s_weights(cfg["pretrained"])

    # ── loss ─────────────────────────────────────────────────────────────────
    criterion = CombinedLoss(
        model,
        strides          = cfg.get("strides", [8, 16, 32]),
        img_size         = cfg.get("img_size", 640),
        lambda_box       = cfg.get("lambda_box",        7.5),
        lambda_cls       = cfg.get("lambda_cls",        0.5),
        lambda_dfl       = cfg.get("lambda_dfl",        1.5),
        lambda_dist      = cfg.get("lambda_dist",       1.0),
        lambda_poly_dist = cfg.get("lambda_poly_dist",  1.0),
        lambda_poly_angle= cfg.get("lambda_poly_angle", 1.0),
        lambda_poly_conf = cfg.get("lambda_poly_conf",  1.0),
    ).to(device)

    # ── optimiser ────────────────────────────────────────────────────────────
    # Separate weight-decay groups (no decay on BN / bias)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim &lt; 2 or "bn" in name or "bias" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    optimizer = torch.optim.AdamW([
        {"params": decay,    "weight_decay": cfg.get("weight_decay", 5e-4)},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=cfg.get("lr0", 1e-3))

    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    scaler    = GradScaler(enabled=cfg.get("amp", True))

    # ── training loop ────────────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_losses = {}
        t0 = time.time()

        for batch in train_loader:
            images  = batch["image"].to(device, non_blocking=True)
            targets = {k: v.to(device, non_blocking=True)
                       for k, v in batch.items() if k != "image"}

            optimizer.zero_grad()

            with autocast(enabled=cfg.get("amp", True)):
                det_preds, dist_preds, poly_preds = model(images)
                loss, loss_dict = criterion(
                    det_preds, dist_preds, poly_preds, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v

        # ── epoch summary ────────────────────────────────────────────────────
        n = len(train_loader)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1}/{cfg['epochs']}  "
              f"lr={lr_now:.6f}  "
              f"time={time.time()-t0:.1f}s  " +
              "  ".join(f"{k}={v/n:.4f}" for k, v in epoch_losses.items()))

        # ── validation ───────────────────────────────────────────────────────
        val_loss = evaluate(model, criterion, val_loader, device,
                             cfg.get("amp", True))
        print(f"  val_loss={val_loss:.4f}")

        # ── checkpoint ───────────────────────────────────────────────────────
        ckpt = {
            "epoch":      epoch + 1,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "val_loss":   val_loss,
            "cfg":        cfg,
        }
        torch.save(ckpt, save_dir / "last.pt")
        if val_loss &lt; best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, save_dir / "best.pt")
            print(f"  ✓ best model saved (val_loss={best_val_loss:.4f})")


# ---------------------------------------------------------------------------
# Validation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, criterion, loader, device, amp=True):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        images  = batch["image"].to(device, non_blocking=True)
        targets = {k: v.to(device, non_blocking=True)
                   for k, v in batch.items() if k != "image"}
        with autocast(enabled=amp):
            det_preds, dist_preds, poly_preds = model(images)
            loss, _ = criterion(det_preds, dist_preds, poly_preds, targets)
        total += loss.item()
        n     += 1
    return total / max(n, 1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg)
