"""
polygon_utils.py
================
Pre-processing  : raw variable-length polygon → 24-bin polar target tensor
Post-processing : model outputs (poly_dist, poly_angle, poly_conf)
                  → absolute polygon vertices in feature / pixel / image space

Coordinate conventions
----------------------
- Dataset coords   : normalised [0, 1]
- Feature space    : grid-cell units  (normalised / norm_stride)
                     norm_stride = pixel_stride / img_size
                     e.g. stride 8 on 640px → norm_stride = 8/640 = 0.0125
- Pixel space      : feature * norm_stride          → normalised [0,1]
                   : then * img_size                 → actual pixels

Polygon encoding per bin
------------------------
  origin_x = cx / norm_stride          (cx is normalised centroid)
  origin_y = cy / norm_stride
  dx_i     = (cx - vx) / norm_stride   (centroid MINUS vertex)
  dy_i     = (cy - vy) / norm_stride
  conf_i   = 1 if bin occupied else 0

  target_dist_i  = sqrt(dx_i² + dy_i²)
  target_angle_i = atan2(dy_i, dx_i) mapped to [0, 2π)
  target_frac_i  = (target_angle_i - bin_idx * angle_step) / angle_step  ∈ [0,1)
"""

import math
import torch
import numpy as np
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Constants  (change ANGLE_OFFSET to 0.0 to use (-π, π] instead of [0, 2π))
# ---------------------------------------------------------------------------
NUM_BINS    = 24
ANGLE_STEP  = 2 * math.pi / NUM_BINS          # 15° in radians = π/12
ANGLE_OFFSET = math.pi                         # shifts atan2 (-π,π] → [0, 2π)
                                               # set to 0.0 to keep (-π, π]

# Pre-computed bin-centre angles and bin-index tensor (registered once)
BIN_INDICES = torch.arange(NUM_BINS, dtype=torch.float32)   # [0..23]


# ---------------------------------------------------------------------------
# Helper: angle → bin index
# ---------------------------------------------------------------------------

def angle_to_bin(angle_rad: torch.Tensor) -> torch.Tensor:
    """Map angle in [0, 2π) to bin index [0, 23]."""
    return (angle_rad / ANGLE_STEP).floor().long().clamp(0, NUM_BINS - 1)


def angle_to_bin_np(angle_rad: float) -> int:
    return int(math.floor(angle_rad / ANGLE_STEP)) % NUM_BINS


# ---------------------------------------------------------------------------
# PRE-PROCESSING
# ---------------------------------------------------------------------------

def polygon_to_target(
    vertices: np.ndarray,        # (V, 2)  normalised [0,1], (x, y)
    cx: float,                   # normalised centroid x
    cy: float,                   # normalised centroid y
    norm_stride: float,          # pixel_stride / img_size
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Convert a variable-length polygon to the 24-bin fixed representation.

    Returns
    -------
    target_dist  : (24,)  float32  Euclidean distance in feature space
    target_frac  : (24,)  float32  fractional angle within bin  ∈ [0, 1)
    target_conf  : (24,)  float32  1 = occupied, 0 = empty
    origin_x     : float  centroid in feature space
    origin_y     : float  centroid in feature space
    """
    origin_x = cx / norm_stride
    origin_y = cy / norm_stride

    # Offsets in feature space  (centroid - vertex)
    dx_all = (cx - vertices[:, 0]) / norm_stride   # (V,)
    dy_all = (cy - vertices[:, 1]) / norm_stride   # (V,)

    # Euclidean distance from centroid for each vertex
    r_all = np.sqrt(dx_all ** 2 + dy_all ** 2)    # (V,)

    # Absolute angle in [0, 2π)  (ANGLE_OFFSET = π → shifts from (-π,π])
    theta_all = np.arctan2(dy_all, dx_all) + ANGLE_OFFSET   # (V,)
    theta_all = theta_all % (2 * math.pi)                    # ensure [0, 2π)

    # Bin assignment
    bin_ids = np.floor(theta_all / ANGLE_STEP).astype(np.int32) % NUM_BINS  # (V,)

    target_dist = np.zeros(NUM_BINS, dtype=np.float32)
    target_frac = np.zeros(NUM_BINS, dtype=np.float32)
    target_conf = np.zeros(NUM_BINS, dtype=np.float32)

    for b in range(NUM_BINS):
        mask = bin_ids == b
        if not mask.any():
            # Empty bin — conf=0, dist=0, frac=0 (frac target unused in loss)
            continue

        # Pick vertex with maximum Euclidean distance from centroid
        best = int(np.argmax(r_all[mask]))
        idx  = np.where(mask)[0][best]

        dx_b = dx_all[idx]
        dy_b = dy_all[idx]
        r_b  = r_all[idx]
        t_b  = theta_all[idx]

        frac_b = (t_b - b * ANGLE_STEP) / ANGLE_STEP   # ∈ [0, 1)

        target_dist[b] = float(r_b)
        target_frac[b] = float(np.clip(frac_b, 0.0, 1.0 - 1e-6))
        target_conf[b] = 1.0

    return target_dist, target_frac, target_conf, origin_x, origin_y


def batch_polygon_to_target(
    polygons: List[np.ndarray],  # list of (V_i, 2) normalised arrays
    bboxes:   np.ndarray,        # (N, 4)  xyxy normalised
    norm_stride: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Process all objects in one image for a given FPN stride.

    Returns
    -------
    origins      : (N, 2)   [origin_x, origin_y] in feature space
    all_dist     : (N, 24)
    all_frac     : (N, 24)
    all_conf     : (N, 24)
    """
    N = len(polygons)
    origins  = np.zeros((N, 2),  dtype=np.float32)
    all_dist = np.zeros((N, NUM_BINS), dtype=np.float32)
    all_frac = np.zeros((N, NUM_BINS), dtype=np.float32)
    all_conf = np.zeros((N, NUM_BINS), dtype=np.float32)

    for i, (verts, bbox) in enumerate(zip(polygons, bboxes)):
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        dist, frac, conf, ox, oy = polygon_to_target(verts, cx, cy, norm_stride)
        origins[i]  = [ox, oy]
        all_dist[i] = dist
        all_frac[i] = frac
        all_conf[i] = conf

    return origins, all_dist, all_frac, all_conf


# ---------------------------------------------------------------------------
# POST-PROCESSING
# ---------------------------------------------------------------------------

def decode_polygon_predictions(
    pred_dist:   torch.Tensor,    # (B, N, 24)  raw logits
    pred_angle:  torch.Tensor,    # (B, N, 24)  raw logits
    pred_conf:   torch.Tensor,    # (B, N, 24)  raw logits
    pred_bboxes: torch.Tensor,    # (B, N, 4)   xyxy  in normalised coords
    norm_stride: float,
    img_size:    int    = 640,
    conf_thresh: float  = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decode polygon head outputs to vertices.

    Parameters
    ----------
    pred_dist    : (B, N, 24)  — raw, will be passed through softplus
    pred_angle   : (B, N, 24)  — raw, will be passed through sigmoid
    pred_conf    : (B, N, 24)  — raw, will be passed through sigmoid
    pred_bboxes  : (B, N, 4)   — xyxy normalised (from detection head)
    norm_stride  : pixel_stride / img_size
    img_size     : e.g. 640
    conf_thresh  : threshold for active bins

    Returns
    -------
    vertices_norm  : (B, N, 24, 2)  polygon vertices in normalised [0,1] coords
    conf_scores    : (B, N, 24)     per-bin confidence after sigmoid
    """
    device = pred_dist.device

    # --- activations ---
    dist  = torch.nn.functional.softplus(pred_dist)         # (B, N, 24)  ≥ 0
    frac  = torch.sigmoid(pred_angle)                       # (B, N, 24)  ∈ (0,1)
    conf  = torch.sigmoid(pred_conf)                        # (B, N, 24)  ∈ (0,1)

    # --- absolute angle per bin ---
    bin_idx = BIN_INDICES.to(device)                        # (24,)
    # angle = (frac + bin_idx) * angle_step  →  ∈ [0, 2π)
    angle = (frac + bin_idx) * ANGLE_STEP                   # (B, N, 24)

    # --- polar → cartesian offsets in feature space ---
    dx = dist * torch.cos(angle)                            # (B, N, 24)
    dy = dist * torch.sin(angle)                            # (B, N, 24)

    # --- centroid from predicted bbox (normalised) ---
    cx = ((pred_bboxes[..., 0] + pred_bboxes[..., 2]) / 2).unsqueeze(-1)  # (B, N, 1)
    cy = ((pred_bboxes[..., 1] + pred_bboxes[..., 3]) / 2).unsqueeze(-1)  # (B, N, 1)

    # Convert centroid to feature space
    origin_x = cx / norm_stride                             # (B, N, 1)
    origin_y = cy / norm_stride                             # (B, N, 1)

    # --- reconstruct vertex in feature space ---
    # Encoding was: dx = (cx - vx) / stride  →  vx_feat = origin_x - dx
    vx_feat = origin_x - dx                                 # (B, N, 24)
    vy_feat = origin_y - dy                                 # (B, N, 24)

    # --- feature space → normalised image coords ---
    vx_norm = vx_feat * norm_stride                         # (B, N, 24)
    vy_norm = vy_feat * norm_stride

    # --- normalised → pixel coords ---
    vx_pixel = vx_norm * img_size                           # (B, N, 24)
    vy_pixel = vy_norm * img_size

    vertices_pixel = torch.stack([vx_pixel, vy_pixel], dim=-1)  # (B, N, 24, 2)

    # Also return normalised for loss computation
    vertices_norm  = torch.stack([vx_norm,  vy_norm],  dim=-1)  # (B, N, 24, 2)

    return vertices_norm, vertices_pixel, conf


def filter_polygon_vertices(
    vertices_pixel: torch.Tensor,   # (24, 2)
    conf_scores:    torch.Tensor,   # (24,)
    conf_thresh:    float = 0.5,
) -> np.ndarray:
    """
    For a single detection, filter to active bins and return
    vertices sorted by angle (for correct winding order).

    Returns (M, 2) numpy array of pixel-space polygon vertices.
    """
    active = conf_scores >= conf_thresh                      # (24,)
    if not active.any():
        return np.empty((0, 2), dtype=np.float32)

    verts = vertices_pixel[active].cpu().numpy()            # (M, 2)

    # Sort by bin index (already ordered 0→23 by construction, but
    # filtering may leave gaps — re-sort by angle for clean polygon)
    angles = np.arctan2(verts[:, 1], verts[:, 0])
    order  = np.argsort(angles)
    return verts[order]


# ---------------------------------------------------------------------------
# LOSS TARGETS  (called inside CombinedLoss to build polygon targets)
# ---------------------------------------------------------------------------

def build_polygon_targets_for_anchors(
    gt_origins:   torch.Tensor,   # (B, max_gt, 2)   feature-space centroid
    gt_dist:      torch.Tensor,   # (B, max_gt, 24)
    gt_frac:      torch.Tensor,   # (B, max_gt, 24)
    gt_conf:      torch.Tensor,   # (B, max_gt, 24)
    gt_idx:       torch.Tensor,   # (B, N)   which GT each anchor is assigned to
    fg_mask:      torch.Tensor,   # (B, N)   bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Gather GT polygon targets for each foreground anchor.

    Returns
    -------
    anc_origins   : (B, N, 2)
    anc_dist      : (B, N, 24)
    anc_frac      : (B, N, 24)
    anc_conf      : (B, N, 24)
    conf_mask     : (B, N, 24)  bool — fg_mask expanded & target_conf==1
    """
    B, N = fg_mask.shape
    device = fg_mask.device

    batch_idx = torch.arange(B, device=device)[:, None].expand(B, N)

    anc_origins = gt_origins[batch_idx, gt_idx]    # (B, N, 2)
    anc_dist    = gt_dist   [batch_idx, gt_idx]    # (B, N, 24)
    anc_frac    = gt_frac   [batch_idx, gt_idx]    # (B, N, 24)
    anc_conf    = gt_conf   [batch_idx, gt_idx]    # (B, N, 24)

    # conf_mask: fg anchor AND bin is occupied in GT
    fg_exp   = fg_mask.unsqueeze(-1).expand(B, N, NUM_BINS)   # (B, N, 24)
    conf_mask = fg_exp & (anc_conf > 0.5)

    return anc_origins, anc_dist, anc_frac, anc_conf, conf_mask
