"""
loss.py
=======
All losses for YOLOv8Custom:

  1. Box + Cls   — standard YOLOv8 (CIoU + DFL + BCE), unchanged
  2. Distance    — L1 in log-space, fg anchors only, sentinel -10.0 masked out
  3. Polygon     — 3 sub-losses (dist MSE, angle BCE, conf BCE)
                   all normalised by num_vertices then num_objects
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

from polygon_utils import build_polygon_targets_for_anchors, NUM_BINS

DIST_SENTINEL = -10.0


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def bbox_iou(b1, b2, xywh=True, eps=1e-7):
    if xywh:
        x1, y1, w1, h1 = b1.unbind(-1)
        x2, y2, w2, h2 = b2.unbind(-1)
        b1x1, b1y1 = x1 - w1/2, y1 - h1/2
        b1x2, b1y2 = x1 + w1/2, y1 + h1/2
        b2x1, b2y1 = x2 - w2/2, y2 - h2/2
        b2x2, b2y2 = x2 + w2/2, y2 + h2/2
    else:
        b1x1, b1y1, b1x2, b1y2 = b1.unbind(-1)
        b2x1, b2y1, b2x2, b2y2 = b2.unbind(-1)
        w1, h1 = b1x2-b1x1, b1y2-b1y1
        w2, h2 = b2x2-b2x1, b2y2-b2y1

    inter = ((torch.min(b1x2,b2x2)-torch.max(b1x1,b2x1)).clamp(0) *
             (torch.min(b1y2,b2y2)-torch.max(b1y1,b2y1)).clamp(0))
    union = w1*h1 + w2*h2 - inter + eps
    iou   = inter / union
    cw    = torch.max(b1x2,b2x2) - torch.min(b1x1,b2x1)
    ch    = torch.max(b1y2,b2y2) - torch.min(b1y1,b2y1)
    c2    = cw**2 + ch**2 + eps
    rho2  = ((b2x1+b2x2-b1x1-b1x2)**2 + (b2y1+b2y2-b1y1-b1y2)**2) / 4
    v     = (4/math.pi**2)*(torch.atan(w2/(h2+eps))-torch.atan(w1/(h1+eps)))**2
    with torch.no_grad():
        alpha = v / (v - iou + 1 + eps)
    return iou - (rho2/c2 + v*alpha)


def make_anchors(feats, strides, offset=0.5):
    pts, strt = [], []
    for feat, s in zip(feats, strides):
        _, _, h, w = feat.shape
        sx = torch.arange(w, device=feat.device, dtype=feat.dtype) + offset
        sy = torch.arange(h, device=feat.device, dtype=feat.dtype) + offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        pts.append(torch.stack([sx, sy], -1).reshape(-1, 2))
        strt.append(torch.full((h*w, 1), s, device=feat.device, dtype=feat.dtype))
    return torch.cat(pts), torch.cat(strt)


def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    lt, rb = distance.split(2, dim)
    x1y1   = anchor_points - lt
    x2y2   = anchor_points + rb
    if xywh:
        return torch.cat([(x1y1+x2y2)/2, x2y2-x1y1], dim)
    return torch.cat([x1y1, x2y2], dim)


# ---------------------------------------------------------------------------
# Task-aligned assigner
# ---------------------------------------------------------------------------

class TaskAlignedAssigner(nn.Module):
    def __init__(self, topk=13, nc=80, alpha=0.5, beta=6.0):
        super().__init__()
        self.topk  = topk
        self.nc    = nc
        self.alpha = alpha
        self.beta  = beta
        self.eps   = 1e-9

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points,
                gt_labels, gt_bboxes, mask_gt):
        B, max_gt, _ = gt_bboxes.shape
        N      = anc_points.shape[0]
        device = pd_scores.device

        lt = anc_points[None, None] - gt_bboxes[..., :2].unsqueeze(2)
        rb = gt_bboxes[..., 2:].unsqueeze(2) - anc_points[None, None]
        mask_in_gt = (lt.amin(-1) > 0) & (rb.amin(-1) > 0)
        mask_in_gt = mask_in_gt & mask_gt.squeeze(-1).unsqueeze(-1)

        gt_cls_idx = gt_labels.long().clamp(0, self.nc-1).squeeze(-1)
        pd_cls_t   = pd_scores.permute(0, 2, 1)
        align_cls  = torch.zeros(B, max_gt, N, device=device)
        for b in range(B):
            for g in range(max_gt):
                if mask_gt[b, g, 0] > 0:
                    align_cls[b, g] = pd_cls_t[b, gt_cls_idx[b, g]]

        pd_exp = pd_bboxes.unsqueeze(2).expand(B, N, max_gt, 4)
        gt_exp = gt_bboxes.unsqueeze(1).expand(B, N, max_gt, 4)
        iou    = bbox_iou(pd_exp, gt_exp, xywh=False).clamp(0).permute(0, 2, 1)

        align_metric = (align_cls.sigmoid()**self.alpha) * (iou**self.beta) * mask_in_gt
        topk_v, _    = align_metric.topk(min(self.topk, N), dim=-1, largest=True)
        topk_mask    = align_metric >= (topk_v.amin(-1, keepdim=True) - self.eps)
        assignment   = topk_mask * mask_in_gt
        max_val, _   = assignment.max(1, keepdim=True)
        assignment   = assignment * (assignment == max_val)

        fg_mask = assignment.any(1)
        gt_idx  = assignment.float().argmax(1)

        batch_idx     = torch.arange(B, device=device)[:, None].expand(B, N)
        target_labels = gt_labels[batch_idx, gt_idx, 0].long()
        target_bboxes = gt_bboxes[batch_idx, gt_idx]
        target_scores = torch.zeros(B, N, self.nc, device=device)
        target_scores[fg_mask, target_labels[fg_mask]] = 1.0

        return target_labels, target_bboxes, target_scores, fg_mask, gt_idx


# ---------------------------------------------------------------------------
# 1. Bbox Loss — standard YOLOv8
# ---------------------------------------------------------------------------

class BboxLoss(nn.Module):
    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, pred_dist, pred_bboxes, anchor_points,
                target_bboxes, target_scores_sum, fg_mask, stride_tensor):
        weight   = target_scores_sum[fg_mask] + 1e-6
        iou      = bbox_iou(
            pred_bboxes[fg_mask],
            target_bboxes[fg_mask] / stride_tensor[fg_mask],
            xywh=False)
        loss_iou = ((1.0 - iou) * weight).sum() / weight.sum()

        target_ltrb = self._bbox2dist(
            anchor_points, target_bboxes / stride_tensor, self.reg_max - 1)
        loss_dfl = (
            self._dfl_loss(pred_dist[fg_mask], target_ltrb[fg_mask]) * weight
        ).sum() / weight.sum()
        return loss_iou, loss_dfl

    @staticmethod
    def _bbox2dist(anc, bbox, reg_max):
        lt = anc - bbox[..., :2]
        rb = bbox[..., 2:] - anc
        return torch.cat([lt, rb], -1).clamp(0, reg_max)

    @staticmethod
    def _dfl_loss(pred, target):
        tl  = target.long()
        tr  = (tl + 1).clamp(max=pred.shape[-1]//4 - 1)
        wl  = tr.float() - target
        wr  = 1.0 - wl
        B   = pred.shape[0]
        p   = pred.view(B, -1, 4).permute(2, 0, 1)
        rm  = p.shape[-1]
        loss = (
            F.cross_entropy(p.reshape(-1,rm), tl.reshape(-1), reduction="none") * wl.reshape(-1) +
            F.cross_entropy(p.reshape(-1,rm), tr.reshape(-1), reduction="none") * wr.reshape(-1)
        )
        return loss.view(B, -1).mean(-1)


# ---------------------------------------------------------------------------
# 2. Distance Loss
# ---------------------------------------------------------------------------

class DistanceLoss(nn.Module):
    """
    L1 in log-space.
    Masked: foreground anchors where gt_log_dist > SENTINEL.
    Normalised by number of valid objects.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred_dist, gt_log_dist, fg_mask):
        """
        pred_dist   : (B, N, 1)  raw model output
        gt_log_dist : (B, N)     log(dist_m) clipped, or SENTINEL
        fg_mask     : (B, N)     bool
        """
        valid = fg_mask & (gt_log_dist > DIST_SENTINEL + 1.0)
        num_objects = valid.sum().clamp(min=1).float()
        if not valid.any():
            return pred_dist.sum() * 0.0
        pred = pred_dist.squeeze(-1)[valid]
        gt   = gt_log_dist[valid]
        return F.l1_loss(pred, gt, reduction="sum") / num_objects


# ---------------------------------------------------------------------------
# 3. Polygon Loss
# ---------------------------------------------------------------------------

class PolygonLoss(nn.Module):
    """
    loss_dist  : MSE( softplus(pred_dist),  target_dist )
                 masked by fg_mask & target_conf
                 normalised by num_vertices / num_objects

    loss_angle : BCEWithLogits( pred_angle, target_frac )
                 masked by fg_mask & target_conf
                 normalised by num_vertices / num_objects

    loss_conf  : BCEWithLogits( pred_conf,  target_conf )
                 masked by fg_mask (all 24 bins, both 0 and 1 targets)
                 normalised by NUM_BINS * num_objects
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, pred_dist, pred_angle, pred_conf,
                gt_dist, gt_frac, gt_conf, fg_mask):
        """
        All tensors: (B, N, 24)
        fg_mask    : (B, N)
        """
        B, N, _ = pred_dist.shape
        device   = pred_dist.device

        fg_exp      = fg_mask.unsqueeze(-1).expand(B, N, NUM_BINS)   # (B,N,24)
        vertex_mask = fg_exp & (gt_conf > 0.5)                        # (B,N,24)
        num_objects = fg_mask.sum().clamp(min=1).float()

        # ── dist loss ────────────────────────────────────────────────────────
        if vertex_mask.any():
            num_verts  = vertex_mask.sum().clamp(min=1).float()
            pred_d_act = F.softplus(pred_dist[vertex_mask])
            loss_dist  = (
                F.mse_loss(pred_d_act, gt_dist[vertex_mask], reduction="sum")
                / num_verts / num_objects
            )
        else:
            loss_dist = pred_dist.sum() * 0.0

        # ── angle loss ───────────────────────────────────────────────────────
        if vertex_mask.any():
            loss_angle = (
                self.bce(pred_angle[vertex_mask], gt_frac[vertex_mask]).sum()
                / num_verts / num_objects
            )
        else:
            loss_angle = pred_angle.sum() * 0.0

        # ── conf loss ────────────────────────────────────────────────────────
        if fg_exp.any():
            loss_conf = (
                self.bce(pred_conf[fg_exp], gt_conf[fg_exp]).sum()
                / (NUM_BINS * num_objects)
            )
        else:
            loss_conf = pred_conf.sum() * 0.0

        return loss_dist, loss_angle, loss_conf


# ---------------------------------------------------------------------------
# Combined Loss
# ---------------------------------------------------------------------------

class CombinedLoss(nn.Module):
    """
    Weighted sum of all task losses.

    Hyperparameters (all tunable):
      lambda_box, lambda_cls, lambda_dfl      — detection
      lambda_dist                              — depth
      lambda_poly_dist, lambda_poly_angle,
      lambda_poly_conf                         — polygon
    """

    def __init__(self, model,
                 strides=(8, 16, 32),
                 img_size=640,
                 lambda_box=7.5,
                 lambda_cls=0.5,
                 lambda_dfl=1.5,
                 lambda_dist=1.0,
                 lambda_poly_dist=1.0,
                 lambda_poly_angle=1.0,
                 lambda_poly_conf=1.0):
        super().__init__()
        self.nc       = model.nc
        self.reg_max  = model.reg_max
        self.strides  = list(strides)
        self.img_size = img_size

        self.assigner  = TaskAlignedAssigner(topk=13, nc=self.nc)
        self.bbox_loss = BboxLoss(self.reg_max)
        self.dist_loss = DistanceLoss()
        self.poly_loss = PolygonLoss()
        self.bce       = nn.BCEWithLogitsLoss(reduction="none")
        self.dfl_conv  = model.detect_head.dfl

        self.lw_box         = lambda_box
        self.lw_cls         = lambda_cls
        self.lw_dfl         = lambda_dfl
        self.lw_dist        = lambda_dist
        self.lw_poly_dist   = lambda_poly_dist
        self.lw_poly_angle  = lambda_poly_angle
        self.lw_poly_conf   = lambda_poly_conf

    # ------------------------------------------------------------------
    def _decode_det(self, det_preds, anchor_pts, stride_t):
        cls_list, dfl_list = [], []
        for pred in det_preds:
            B, _, H, W = pred.shape
            p = pred.view(B, -1, H * W).permute(0, 2, 1)
            dfl_list.append(p[..., :4 * self.reg_max])
            cls_list.append(p[..., 4 * self.reg_max:])
        cls_all = torch.cat(cls_list, 1)
        dfl_all = torch.cat(dfl_list, 1)
        B, N, _ = dfl_all.shape
        dist    = self.dfl_conv(
            dfl_all.view(B * N, 4 * self.reg_max, 1)).view(B, N, 4)
        bboxes  = dist2bbox(dist, anchor_pts, xywh=False) * stride_t
        return cls_all, bboxes, dfl_all

    # ------------------------------------------------------------------
    def _assign_log_dist(self, gt_log_dist, gt_idx, fg_mask, B, N, device):
        """
        gt_log_dist : (B, max_gt)
        Returns     : (B, N)  — per-anchor log-distance target
        """
        batch_idx    = torch.arange(B, device=device)[:, None].expand(B, N)
        anc_log_dist = gt_log_dist[batch_idx, gt_idx]           # (B, N)
        # mask background with sentinel
        anc_log_dist = torch.where(fg_mask, anc_log_dist,
                                   torch.full_like(anc_log_dist, DIST_SENTINEL))
        return anc_log_dist

    # ------------------------------------------------------------------
    def forward(self, det_preds, dist_preds, poly_preds, targets):
        """
        Parameters
        ----------
        det_preds  : list[3]  (B, nc+4*reg_max, H, W)
        dist_preds : list[3]  (B, 1, H, W)
        poly_preds : list[3]  each a tuple/list of
                      (pred_dist (B,N_i,24), pred_angle (B,N_i,24), pred_conf (B,N_i,24))

        targets keys
        ------------
        gt_labels       : (B, max_gt, 1)
        gt_bboxes       : (B, max_gt, 4)   xyxy normalised
        mask_gt         : (B, max_gt, 1)
        gt_log_dist     : (B, max_gt)      log(dist) or SENTINEL
        gt_poly_origins : (B, max_gt, 2)   centroid in feature space (for reference)
        gt_poly_dist    : (B, max_gt, 24)  sqrt(dx²+dy²)
        gt_poly_frac    : (B, max_gt, 24)  fractional angle ∈ [0,1)
        gt_poly_conf    : (B, max_gt, 24)  0 or 1
        """
        device = det_preds[0].device
        B      = det_preds[0].shape[0]

        anchor_pts, stride_t = make_anchors(det_preds, self.strides)
        anchor_pts = anchor_pts.to(device)
        stride_t   = stride_t.to(device)
        N          = anchor_pts.shape[0]

        cls_all, bboxes_all, dfl_all = self._decode_det(
            det_preds, anchor_pts, stride_t)

        # ── assignment ───────────────────────────────────────────────────────
        t_labels, t_bboxes, t_scores, fg_mask, gt_idx = self.assigner(
            cls_all.sigmoid().detach(),
            bboxes_all.detach(),
            anchor_pts,
            targets["gt_labels"].to(device),
            targets["gt_bboxes"].to(device),
            targets["mask_gt"].to(device),
        )
        t_scores_sum = t_scores.sum().clamp(min=1)

        # ── 1. cls loss ──────────────────────────────────────────────────────
        loss_cls = self.bce(cls_all, t_scores).sum() / t_scores_sum

        # ── 2. box + dfl loss ────────────────────────────────────────────────
        if fg_mask.any():
            anc_exp    = anchor_pts.unsqueeze(0).expand(B, -1, -1)
            stride_exp = stride_t.unsqueeze(0).expand(B, -1, -1)
            loss_iou, loss_dfl = self.bbox_loss(
                dfl_all, bboxes_all, anc_exp, t_bboxes,
                t_scores.max(-1).values, fg_mask, stride_exp)
        else:
            loss_iou = loss_dfl = torch.tensor(0.0, device=device)

        # ── 3. distance loss ─────────────────────────────────────────────────
        # flatten: list[3] (B,1,H,W) → (B, N, 1)
        dist_flat = torch.cat(
            [d.flatten(2).permute(0, 2, 1) for d in dist_preds], dim=1)

        anc_log_dist = self._assign_log_dist(
            targets["gt_log_dist"].to(device), gt_idx, fg_mask, B, N, device)
        loss_dist = self.dist_loss(dist_flat, anc_log_dist, fg_mask)

        # ── 4. polygon loss ──────────────────────────────────────────────────
        poly_dist_all  = torch.cat([p[0] for p in poly_preds], dim=1)  # (B,N,24)
        poly_angle_all = torch.cat([p[1] for p in poly_preds], dim=1)
        poly_conf_all  = torch.cat([p[2] for p in poly_preds], dim=1)

        _, anc_gdist, anc_gfrac, anc_gconf, _ = build_polygon_targets_for_anchors(
            targets["gt_poly_origins"].to(device),
            targets["gt_poly_dist"].to(device),
            targets["gt_poly_frac"].to(device),
            targets["gt_poly_conf"].to(device),
            gt_idx, fg_mask,
        )

        loss_pd, loss_pa, loss_pc = self.poly_loss(
            poly_dist_all, poly_angle_all, poly_conf_all,
            anc_gdist, anc_gfrac, anc_gconf, fg_mask)

        # ── weighted total ───────────────────────────────────────────────────
        loss = (
            self.lw_box        * loss_iou  +
            self.lw_cls        * loss_cls  +
            self.lw_dfl        * loss_dfl  +
            self.lw_dist       * loss_dist +
            self.lw_poly_dist  * loss_pd   +
            self.lw_poly_angle * loss_pa   +
            self.lw_poly_conf  * loss_pc
        )

        return loss, {
            "box":        loss_iou.item(),
            "cls":        loss_cls.item(),
            "dfl":        loss_dfl.item(),
            "dist":       loss_dist.item(),
            "poly_dist":  loss_pd.item(),
            "poly_angle": loss_pa.item(),
            "poly_conf":  loss_pc.item(),
            "total":      loss.item(),
        }
