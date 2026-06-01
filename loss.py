"""
Loss functions for YOLOv8Custom:
  - BboxLoss (DFL + CIoU, standard YOLOv8)
  - DistanceLoss (SmoothL1, masked on valid samples)
  - PolygonLoss (SmoothL1 on 12-point polygon coords)
  - CombinedLoss (task assigner + all three losses)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def bbox_iou(b1: torch.Tensor, b2: torch.Tensor,
             xywh: bool = True, eps: float = 1e-7) -> torch.Tensor:
    """CIoU between two sets of boxes (both same shape)."""
    if xywh:
        x1, y1, w1, h1 = b1.unbind(-1)
        x2, y2, w2, h2 = b2.unbind(-1)
        b1x1, b1y1 = x1 - w1 / 2, y1 - h1 / 2
        b1x2, b1y2 = x1 + w1 / 2, y1 + h1 / 2
        b2x1, b2y1 = x2 - w2 / 2, y2 - h2 / 2
        b2x2, b2y2 = x2 + w2 / 2, y2 + h2 / 2
    else:
        b1x1, b1y1, b1x2, b1y2 = b1.unbind(-1)
        b2x1, b2y1, b2x2, b2y2 = b2.unbind(-1)
        w1, h1 = b1x2 - b1x1, b1y2 - b1y1
        w2, h2 = b2x2 - b2x1, b2y2 - b2y1

    inter_x1 = torch.max(b1x1, b2x1)
    inter_y1 = torch.max(b1y1, b2y1)
    inter_x2 = torch.min(b1x2, b2x2)
    inter_y2 = torch.min(b1y2, b2y2)
    inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

    union = w1 * h1 + w2 * h2 - inter + eps
    iou   = inter / union

    cw = torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1)
    ch = torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)
    c2 = cw ** 2 + ch ** 2 + eps

    cx_diff = ((b2x1 + b2x2) - (b1x1 + b1x2)) ** 2
    cy_diff = ((b2y1 + b2y2) - (b1y1 + b1y2)) ** 2
    rho2    = (cx_diff + cy_diff) / 4

    v = (4 / math.pi ** 2) * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))

    return iou - (rho2 / c2 + v * alpha)


def make_anchors(feats: List[torch.Tensor], strides: List[int],
                 offset: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate anchor points from feature maps."""
    anchor_points, stride_tensors = [], []
    for feat, stride in zip(feats, strides):
        _, _, h, w = feat.shape
        sx = torch.arange(w, device=feat.device, dtype=feat.dtype) + offset
        sy = torch.arange(h, device=feat.device, dtype=feat.dtype) + offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack([sx, sy], -1).reshape(-1, 2))
        stride_tensors.append(torch.full((h * w, 1), stride, device=feat.device, dtype=feat.dtype))
    return torch.cat(anchor_points), torch.cat(stride_tensors)


def dist2bbox(distance: torch.Tensor, anchor_points: torch.Tensor,
              xywh: bool = True, dim: int = -1) -> torch.Tensor:
    """Convert (l, t, r, b) distance to bbox (cx, cy, w, h) or (x1,y1,x2,y2)."""
    lt, rb = distance.split(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh   = x2y2 - x1y1
        return torch.cat([c_xy, wh], dim)
    return torch.cat([x1y1, x2y2], dim)


# ---------------------------------------------------------------------------
# Task-aligned assigner  (simplified version)
# ---------------------------------------------------------------------------

class TaskAlignedAssigner(nn.Module):
    """
    Assigns GT boxes to anchor points using alignment metric
    (cls score × IoU)^alpha.
    """

    def __init__(self, topk: int = 13, nc: int = 80, alpha: float = 0.5, beta: float = 6.0):
        super().__init__()
        self.topk  = topk
        self.nc    = nc
        self.alpha = alpha
        self.beta  = beta
        self.eps   = 1e-9

    @torch.no_grad()
    def forward(self, pd_scores: torch.Tensor, pd_bboxes: torch.Tensor,
                anc_points: torch.Tensor, gt_labels: torch.Tensor,
                gt_bboxes: torch.Tensor, mask_gt: torch.Tensor):
        """
        pd_scores:  (B, N, nc)
        pd_bboxes:  (B, N, 4)  xyxy
        anc_points: (N, 2)
        gt_labels:  (B, max_gt, 1)
        gt_bboxes:  (B, max_gt, 4)  xyxy
        mask_gt:    (B, max_gt, 1)  valid GT mask

        Returns:
            target_labels  (B, N)
            target_bboxes  (B, N, 4)
            target_scores  (B, N, nc)
            fg_mask        (B, N)
        """
        B, max_gt, _ = gt_bboxes.shape
        N = anc_points.shape[0]
        device = pd_scores.device

        # anchor-in-gt mask
        lt  = anc_points.unsqueeze(0).unsqueeze(0) - gt_bboxes[..., :2].unsqueeze(2)  # (B, max_gt, N, 2)
        rb  = gt_bboxes[..., 2:].unsqueeze(2) - anc_points.unsqueeze(0).unsqueeze(0)
        mask_in_gt = (lt.amin(-1) > 0) & (rb.amin(-1) > 0)                            # (B, max_gt, N)
        mask_in_gt = mask_in_gt & mask_gt.squeeze(-1).unsqueeze(-1)                   # (B, max_gt, N)

        # alignment metric
        gt_cls_idx = gt_labels.long().clamp(0, self.nc - 1).squeeze(-1)               # (B, max_gt)
        pd_cls_at_gt = pd_scores[:, :, :].permute(0, 2, 1)                            # (B, nc, N)
        # gather cls score per GT class, per anchor
        align_cls = torch.zeros(B, max_gt, N, device=device)
        for b in range(B):
            for g in range(max_gt):
                if mask_gt[b, g, 0] > 0:
                    align_cls[b, g] = pd_cls_at_gt[b, gt_cls_idx[b, g]]

        # IoU between pred boxes and GT boxes
        pd_exp = pd_bboxes.unsqueeze(2).expand(B, N, max_gt, 4)
        gt_exp = gt_bboxes.unsqueeze(1).expand(B, N, max_gt, 4)
        iou    = bbox_iou(pd_exp, gt_exp, xywh=False).clamp(0)                        # (B, N, max_gt)
        iou    = iou.permute(0, 2, 1)                                                  # (B, max_gt, N)

        align_metric = (align_cls.sigmoid() ** self.alpha) * (iou ** self.beta)
        align_metric = align_metric * mask_in_gt

        # top-k selection per GT
        topk_metric, _ = align_metric.topk(self.topk, dim=-1, largest=True)
        topk_mask = align_metric >= topk_metric.amin(-1, keepdim=True) - self.eps

        # if anchor assigned to multiple GTs → pick highest alignment
        assignment     = topk_mask * mask_in_gt                                       # (B, max_gt, N)
        max_assign, _  = assignment.max(1, keepdim=True)                              # (B, 1, N)
        assignment     = assignment * (assignment == max_assign)

        fg_mask        = assignment.any(1)                                             # (B, N)
        gt_idx         = assignment.float().argmax(1)                                  # (B, N)

        # build targets
        batch_idx   = torch.arange(B, device=device)[:, None].expand(B, N)
        target_labels = gt_labels[batch_idx, gt_idx, 0].long()
        target_bboxes = gt_bboxes[batch_idx, gt_idx]

        target_scores = torch.zeros(B, N, self.nc, device=device)
        target_scores[fg_mask, target_labels[fg_mask]] = 1.0

        return target_labels, target_bboxes, target_scores, fg_mask


# ---------------------------------------------------------------------------
# Bbox Loss (DFL + CIoU)
# ---------------------------------------------------------------------------

class BboxLoss(nn.Module):
    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, pred_dist: torch.Tensor, pred_bboxes: torch.Tensor,
                anchor_points: torch.Tensor, target_bboxes: torch.Tensor,
                target_scores_sum: torch.Tensor, fg_mask: torch.Tensor,
                stride_tensor: torch.Tensor):
        """
        pred_dist:   (B, N, 4*reg_max)  raw DFL logits
        pred_bboxes: (B, N, 4)          decoded xyxy
        """
        weight = target_scores_sum[fg_mask] + 1e-6

        # CIoU
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask] / stride_tensor[fg_mask], xywh=False)
        loss_iou = ((1.0 - iou) * weight).sum() / weight.sum()

        # DFL
        target_ltrb = self._bbox2dist(anchor_points, target_bboxes / stride_tensor, self.reg_max - 1)
        loss_dfl = self._dfl_loss(pred_dist[fg_mask], target_ltrb[fg_mask]) * weight
        loss_dfl = loss_dfl.sum() / weight.sum()

        return loss_iou, loss_dfl

    @staticmethod
    def _bbox2dist(anchor_points: torch.Tensor, bbox: torch.Tensor, reg_max: float):
        x1y1, x2y2 = bbox.split(2, -1)
        lt = anchor_points - x1y1
        rb = x2y2 - anchor_points
        return torch.cat([lt, rb], -1).clamp(0, reg_max)

    @staticmethod
    def _dfl_loss(pred_dist: torch.Tensor, target: torch.Tensor):
        tl = target.long()
        tr = tl + 1
        wl = tr.float() - target
        wr = 1 - wl
        pred = pred_dist.reshape(-1, pred_dist.shape[-1] // 4, 4).permute(2, 0, 1)  # (4, N, reg_max)
        loss = (
            F.cross_entropy(pred.reshape(4, -1, pred.shape[-1]).permute(0, 2, 1).reshape(-1, pred.shape[-1]),
                            tl.reshape(-1), reduction="none") * wl.reshape(-1) +
            F.cross_entropy(pred.reshape(4, -1, pred.shape[-1]).permute(0, 2, 1).reshape(-1, pred.shape[-1]),
                            tr.clamp(0, pred.shape[-1] - 1).reshape(-1), reduction="none") * wr.reshape(-1)
        )
        return loss.reshape(target.shape[0], -1).mean(-1)


# ---------------------------------------------------------------------------
# Distance Loss
# ---------------------------------------------------------------------------

class DistanceLoss(nn.Module):
    """
    SmoothL1 loss on distance predictions.
    Skips anchors where ground-truth distance == DUMMY_DISTANCE (-10.0).
    """
    DUMMY = -10.0

    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.beta = beta

    def forward(self, dist_preds: List[torch.Tensor],
                gt_dist_map: List[torch.Tensor]) -> torch.Tensor:
        """
        dist_preds:   list[3] of (B, 1, H, W)
        gt_dist_map:  list[3] of (B, 1, H, W)  — dummy=-10 for no-distance samples
        """
        total_loss = torch.tensor(0.0, device=dist_preds[0].device)
        total_n    = 0

        for pred, gt in zip(dist_preds, gt_dist_map):
            valid = (gt > self.DUMMY + 1.0)                     # (B, 1, H, W)
            if valid.any():
                loss = F.smooth_l1_loss(pred[valid], gt[valid], beta=self.beta, reduction="sum")
                total_loss = total_loss + loss
                total_n   += valid.sum().item()

        return total_loss / max(total_n, 1)


# ---------------------------------------------------------------------------
# Polygon Loss
# ---------------------------------------------------------------------------

class PolygonLoss(nn.Module):
    """
    SmoothL1 loss on polygon coordinate predictions (24 values per anchor).
    Only computed on foreground anchors.
    """

    def __init__(self, beta: float = 0.1):
        super().__init__()
        self.beta = beta

    def forward(self, poly_preds: List[torch.Tensor],
                target_polys: torch.Tensor,
                fg_mask: torch.Tensor) -> torch.Tensor:
        """
        poly_preds:   list[3] of (B, N_i, 24)
        target_polys: (B, N_total, 24)  — concatenated across scales
        fg_mask:      (B, N_total)
        """
        pred_cat = torch.cat(poly_preds, dim=1)          # (B, N_total, 24)

        if fg_mask.any():
            pred_fg = pred_cat[fg_mask]                  # (M, 24)
            gt_fg   = target_polys[fg_mask]              # (M, 24)
            return F.smooth_l1_loss(pred_fg, gt_fg, beta=self.beta)
        return pred_cat.sum() * 0.0


# ---------------------------------------------------------------------------
# Combined Loss
# ---------------------------------------------------------------------------

class CombinedLoss(nn.Module):
    """
    Orchestrates task assignment and all three losses.

    Weights:
        lambda_box, lambda_cls, lambda_dfl  — detection
        lambda_dist                          — distance regression
        lambda_poly                          — polygon regression
    """

    def __init__(self, model, strides=(8, 16, 32),
                 lambda_box: float = 7.5, lambda_cls: float = 0.5,
                 lambda_dfl: float = 1.5, lambda_dist: float = 1.0,
                 lambda_poly: float = 1.0):
        super().__init__()
        self.nc       = model.nc
        self.reg_max  = model.reg_max
        self.strides  = list(strides)

        self.assigner   = TaskAlignedAssigner(topk=13, nc=self.nc)
        self.bbox_loss  = BboxLoss(self.reg_max)
        self.dist_loss  = DistanceLoss()
        self.poly_loss  = PolygonLoss()
        self.bce        = nn.BCEWithLogitsLoss(reduction="none")

        self.dfl_conv   = model.detect_head.dfl

        self.lw_box   = lambda_box
        self.lw_cls   = lambda_cls
        self.lw_dfl   = lambda_dfl
        self.lw_dist  = lambda_dist
        self.lw_poly  = lambda_poly

    # ------------------------------------------------------------------
    def _decode_preds(self, det_preds: List[torch.Tensor],
                      anchor_points: torch.Tensor,
                      stride_tensor: torch.Tensor):
        """Decode raw det_preds → (cls_logits, bbox_xyxy, dist_logits)."""
        cls_list, box_list, dfl_list = [], [], []
        for pred in det_preds:
            B, _, H, W = pred.shape
            pred_flat = pred.view(B, -1, H * W).permute(0, 2, 1)       # (B, N, nc+4*reg_max)
            box_raw = pred_flat[..., :4 * self.reg_max]
            cls_raw = pred_flat[..., 4 * self.reg_max:]
            dfl_list.append(box_raw)
            cls_list.append(cls_raw)

        cls_all = torch.cat(cls_list, 1)                                # (B, N, nc)
        dfl_all = torch.cat(dfl_list, 1)                                # (B, N, 4*reg_max)

        # decode box via DFL
        B, N, _ = dfl_all.shape
        dist = self.dfl_conv(dfl_all.view(B * N, 4 * self.reg_max, 1))
        dist = dist.view(B, N, 4)
        bboxes = dist2bbox(dist, anchor_points, xywh=False) * stride_tensor

        return cls_all, bboxes, dfl_all

    # ------------------------------------------------------------------
    def forward(self, det_preds: List[torch.Tensor],
                dist_preds: List[torch.Tensor],
                poly_preds: List[torch.Tensor],
                targets: dict) -> Tuple[torch.Tensor, dict]:
        """
        targets keys:
          gt_labels:   (B, max_gt, 1)       int class ids
          gt_bboxes:   (B, max_gt, 4)       xyxy, pixel coords
          mask_gt:     (B, max_gt, 1)       1 = valid GT
          gt_polys:    (B, max_gt, 24)      polygon coords (relative to box)
          gt_dist_map: list[3] (B,1,H,W)   distance GT (−10 = dummy)
        """
        device = det_preds[0].device
        B      = det_preds[0].shape[0]

        # anchor grid
        anchor_pts, stride_t = make_anchors(det_preds, self.strides)
        anchor_pts = anchor_pts.to(device)
        stride_t   = stride_t.to(device)

        # decode
        cls_all, bboxes_all, dfl_all = self._decode_preds(det_preds, anchor_pts, stride_t)

        # task assignment
        t_labels, t_bboxes, t_scores, fg_mask = self.assigner(
            cls_all.sigmoid().detach(),
            bboxes_all.detach(),
            anchor_pts,
            targets["gt_labels"].to(device),
            targets["gt_bboxes"].to(device),
            targets["mask_gt"].to(device),
        )

        t_scores_sum = t_scores.sum()

        # cls loss
        loss_cls = self.bce(cls_all, t_scores).sum() / max(t_scores_sum.item(), 1)

        # box + dfl loss
        if fg_mask.any():
            loss_iou, loss_dfl = self.bbox_loss(
                dfl_all, bboxes_all, anchor_pts.unsqueeze(0).expand(B, -1, -1),
                t_bboxes, t_scores.max(-1).values, fg_mask, stride_t.unsqueeze(0).expand(B, -1, -1)
            )
        else:
            loss_iou = loss_dfl = torch.tensor(0.0, device=device)

        # distance loss
        gt_dist_map = [d.to(device) for d in targets["gt_dist_map"]]
        loss_dist   = self.dist_loss(dist_preds, gt_dist_map)

        # polygon loss  — assign GT polygons to foreground anchors
        gt_polys_assigned = self._assign_polys(
            targets["gt_polys"].to(device), targets["gt_bboxes"].to(device),
            targets["mask_gt"].to(device), bboxes_all.detach(), fg_mask, device
        )
        loss_poly = self.poly_loss(poly_preds, gt_polys_assigned, fg_mask)

        loss = (self.lw_box  * loss_iou  +
                self.lw_cls  * loss_cls  +
                self.lw_dfl  * loss_dfl  +
                self.lw_dist * loss_dist +
                self.lw_poly * loss_poly)

        return loss, {
            "box": loss_iou.item(), "cls": loss_cls.item(),
            "dfl": loss_dfl.item(), "dist": loss_dist.item(),
            "poly": loss_poly.item(), "total": loss.item(),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _assign_polys(gt_polys, gt_bboxes, mask_gt, pred_bboxes, fg_mask, device):
        """
        For each foreground anchor, assign the closest GT polygon.
        Returns (B, N_total, 24).
        """
        B, N, _ = pred_bboxes.shape
        out = torch.zeros(B, N, 24, device=device)

        for b in range(B):
            fg_idx = fg_mask[b].nonzero(as_tuple=True)[0]
            if len(fg_idx) == 0:
                continue
            valid = mask_gt[b, :, 0].bool()
            if not valid.any():
                continue
            pb = pred_bboxes[b][fg_idx]           # (M, 4)
            gb = gt_bboxes[b][valid]               # (G, 4)
            gp = gt_polys[b][valid]                # (G, 24)

            # match by IoU
            iou = bbox_iou(
                pb.unsqueeze(1).expand(-1, gb.shape[0], 4),
                gb.unsqueeze(0).expand(pb.shape[0], -1, 4),
                xywh=False
            )                                      # (M, G)
            best = iou.argmax(-1)                  # (M,)
            out[b][fg_idx] = gp[best]

        return out
