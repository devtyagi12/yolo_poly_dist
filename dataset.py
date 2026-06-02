"""
dataset.py
==========
PolygonDataset      — large dataset, polygons only (no distance).
PolygonDistDataset  — small dataset, polygons + distance labels.

Label format (one .txt per image):
  Each row: class_id x1 y1 x2 y2 ... xV yV [dist_m]
  Coords normalised [0,1]. V is variable (>=3 vertices).
  PolygonDistDataset has one extra float at the end of each row.

Polygon encoding (per FPN stride):
  Bins: 24 x 15deg. For each bin pick vertex with max Euclidean dist
  from centroid. Store (target_dist, target_frac, target_conf) per bin.
  dx = (cx - vx) / norm_stride,  dy = (cy - vy) / norm_stride
  target_dist = sqrt(dx^2 + dy^2)
  target_frac = (angle - bin_idx * angle_step) / angle_step  in [0,1)
  target_conf = 1 if bin occupied else 0

Distance encoding:
  log(dist_m) clipped to [log(0.5), log(10)], or SENTINEL=-10 if absent.
"""

import os
import math
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

NUM_BINS     = 24
ANGLE_STEP   = 2 * math.pi / NUM_BINS   # 15 deg in radians
ANGLE_OFFSET = math.pi                   # shift atan2 (-pi,pi] -> [0,2pi)
SENTINEL     = -10.0
LOG_DIST_MIN = math.log(0.5)
LOG_DIST_MAX = math.log(10.0)
IMG_SIZE     = 640
PIXEL_STRIDES = [8, 16, 32]


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def get_train_transforms(img_size=IMG_SIZE):
    return A.Compose([
        A.LongestMaxSize(img_size),
        A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT, value=114),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
        A.GaussNoise(p=0.1),
        A.Normalize(mean=(0.,0.,0.), std=(1.,1.,1.)),
        ToTensorV2(),
    ], keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))


def get_val_transforms(img_size=IMG_SIZE):
    return A.Compose([
        A.LongestMaxSize(img_size),
        A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT, value=114),
        A.Normalize(mean=(0.,0.,0.), std=(1.,1.,1.)),
        ToTensorV2(),
    ], keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))


# ---------------------------------------------------------------------------
# Label reader
# ---------------------------------------------------------------------------

def read_label_file(path, has_distance):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path) as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 7:
                continue
            cls    = int(vals[0])
            coords = np.array(vals[1:], dtype=np.float32)
            if has_distance:
                dist_m = float(coords[-1])
                coords = coords[:-1]
            else:
                dist_m = float("nan")
            if len(coords) % 2 != 0 or len(coords) < 6:
                continue
            rows.append({"class_id": cls,
                          "vertices": coords.reshape(-1, 2),
                          "dist_m":   dist_m})
    return rows


# ---------------------------------------------------------------------------
# Polygon encoder (single object, one stride)
# ---------------------------------------------------------------------------

def encode_polygon(vertices, cx, cy, norm_stride):
    """
    vertices    : (V, 2) normalised [0,1]
    cx, cy      : normalised centroid
    norm_stride : pixel_stride / img_size

    Returns
    -------
    target_dist  : (NUM_BINS,) float32   sqrt(dx^2+dy^2) in feature space
    target_frac  : (NUM_BINS,) float32   fractional angle in [0,1)
    target_conf  : (NUM_BINS,) float32   1=occupied 0=empty
    origin_x     : float   cx / norm_stride
    origin_y     : float   cy / norm_stride
    """
    origin_x = cx / norm_stride
    origin_y = cy / norm_stride

    # offsets in feature space: centroid minus vertex
    dx_all = (cx - vertices[:, 0]) / norm_stride
    dy_all = (cy - vertices[:, 1]) / norm_stride

    # Euclidean distance from centroid for each vertex
    r_all  = np.sqrt(dx_all**2 + dy_all**2)

    # absolute angle in [0, 2pi)
    theta  = (np.arctan2(dy_all, dx_all) + ANGLE_OFFSET) % (2 * math.pi)

    # bin assignment
    bin_ids = np.floor(theta / ANGLE_STEP).astype(np.int32) % NUM_BINS

    t_dist = np.zeros(NUM_BINS, dtype=np.float32)
    t_frac = np.zeros(NUM_BINS, dtype=np.float32)
    t_conf = np.zeros(NUM_BINS, dtype=np.float32)

    for b in range(NUM_BINS):
        mask = bin_ids == b
        if not mask.any():
            continue                        # empty bin: conf=0, rest=0
        best = int(np.argmax(r_all[mask]))  # max Euclidean distance
        idx  = np.where(mask)[0][best]

        t_b  = theta[idx]
        frac = (t_b - b * ANGLE_STEP) / ANGLE_STEP

        t_dist[b] = float(r_all[idx])
        t_frac[b] = float(np.clip(frac, 0.0, 1.0 - 1e-6))
        t_conf[b] = 1.0

    return t_dist, t_frac, t_conf, origin_x, origin_y


# ---------------------------------------------------------------------------
# Base dataset
# ---------------------------------------------------------------------------

class _BaseDetDataset(Dataset):
    def __init__(self, img_dir, label_dir, has_distance,
                 transforms=None, img_size=IMG_SIZE, max_det=100):
        self.img_dir      = img_dir
        self.label_dir    = label_dir
        self.has_distance = has_distance
        self.transforms   = transforms
        self.img_size     = img_size
        self.max_det      = max_det

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.samples = sorted(
            f for f in os.listdir(img_dir) if f.lower().endswith(exts))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name  = self.samples[idx]
        img   = cv2.cvtColor(
            cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        lbls  = read_label_file(
            os.path.join(self.label_dir, os.path.splitext(name)[0] + ".txt"),
            self.has_distance)

        H, W = img.shape[:2]

        # flatten all vertices for albumentations keypoint API
        kps_flat, kp_meta = [], []
        for obj in lbls:
            verts_px = obj["vertices"] * np.array([[W, H]], dtype=np.float32)
            for x, y in verts_px:
                kps_flat.append((float(x), float(y)))
            kp_meta.append({"class_id": obj["class_id"],
                             "dist_m":   obj["dist_m"],
                             "num_pts":  len(obj["vertices"])})

        if self.transforms:
            res     = self.transforms(image=img, keypoints=kps_flat)
            img_t   = res["image"]
            new_kps = res["keypoints"]
        else:
            img_t   = torch.from_numpy(img.transpose(2,0,1)).float() / 255.0
            new_kps = kps_flat

        _, H2, W2 = img_t.shape

        # rebuild normalised vertices after augmentation
        aug_objects, ptr = [], 0
        for meta in kp_meta:
            n   = meta["num_pts"]
            pts = new_kps[ptr: ptr + n]
            ptr += n
            if len(pts) < 3:
                continue
            verts_norm = np.array([[p[0]/W2, p[1]/H2] for p in pts],
                                   dtype=np.float32)
            aug_objects.append({"class_id": meta["class_id"],
                                 "vertices": verts_norm,
                                 "dist_m":   meta["dist_m"]})

        # ── GT tensors ───────────────────────────────────────────────────────
        D = self.max_det
        gt_classes  = np.zeros((D,),      dtype=np.int64)
        gt_bboxes   = np.zeros((D, 4),    dtype=np.float32)
        gt_log_dist = np.full( (D,), SENTINEL, dtype=np.float32)
        mask_gt     = np.zeros((D,),      dtype=np.float32)

        # polygon arrays indexed by stride level
        p_origins = np.zeros((3, D, 2),        dtype=np.float32)
        p_dist    = np.zeros((3, D, NUM_BINS),  dtype=np.float32)
        p_frac    = np.zeros((3, D, NUM_BINS),  dtype=np.float32)
        p_conf    = np.zeros((3, D, NUM_BINS),  dtype=np.float32)

        for i, obj in enumerate(aug_objects[:D]):
            verts = obj["vertices"]
            xs, ys = verts[:, 0], verts[:, 1]
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            if (x2 - x1) < 1e-4 or (y2 - y1) < 1e-4:
                continue

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            gt_classes[i] = obj["class_id"]
            gt_bboxes[i]  = [x1, y1, x2, y2]
            mask_gt[i]    = 1.0

            dm = obj["dist_m"]
            if not math.isnan(dm) and dm > 0:
                gt_log_dist[i] = float(
                    np.clip(math.log(dm), LOG_DIST_MIN, LOG_DIST_MAX))

            for si, s in enumerate(PIXEL_STRIDES):
                norm_s = s / self.img_size
                td, tf, tc, ox, oy = encode_polygon(verts, cx, cy, norm_s)
                p_origins[si, i] = [ox, oy]
                p_dist   [si, i] = td
                p_frac   [si, i] = tf
                p_conf   [si, i] = tc

        return {
            "image":           img_t,
            "gt_labels":       torch.from_numpy(gt_classes).unsqueeze(-1),  # (D,1)
            "gt_bboxes":       torch.from_numpy(gt_bboxes),                  # (D,4)
            "mask_gt":         torch.from_numpy(mask_gt).unsqueeze(-1),      # (D,1)
            "gt_log_dist":     torch.from_numpy(gt_log_dist),                # (D,)
            "gt_poly_origins": torch.from_numpy(p_origins),  # (3,D,2)
            "gt_poly_dist":    torch.from_numpy(p_dist),     # (3,D,24)
            "gt_poly_frac":    torch.from_numpy(p_frac),     # (3,D,24)
            "gt_poly_conf":    torch.from_numpy(p_conf),     # (3,D,24)
        }


# ---------------------------------------------------------------------------
# Public classes
# ---------------------------------------------------------------------------

class PolygonDataset(_BaseDetDataset):
    def __init__(self, img_dir, label_dir, transforms=None, **kw):
        super().__init__(img_dir, label_dir, has_distance=False,
                         transforms=transforms, **kw)


class PolygonDistDataset(_BaseDetDataset):
    def __init__(self, img_dir, label_dir, transforms=None, **kw):
        super().__init__(img_dir, label_dir, has_distance=True,
                         transforms=transforms, **kw)


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def collate_fn(batch):
    """
    After collate shapes (B = batch size, D = max_det):
      image            (B, 3, H, W)
      gt_labels        (B, D, 1)
      gt_bboxes        (B, D, 4)
      mask_gt          (B, D, 1)
      gt_log_dist      (B, D)
      gt_poly_origins  (B, 3, D, 2)
      gt_poly_dist     (B, 3, D, 24)
      gt_poly_frac     (B, 3, D, 24)
      gt_poly_conf     (B, 3, D, 24)
    """
    keys = ["image", "gt_labels", "gt_bboxes", "mask_gt", "gt_log_dist",
            "gt_poly_origins", "gt_poly_dist", "gt_poly_frac", "gt_poly_conf"]
    return {k: torch.stack([b[k] for b in batch]) for k in keys}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_datasets(cfg, split="train"):
    img_size = cfg.get("img_size", IMG_SIZE)
    tfm = (get_train_transforms(img_size) if split == "train"
           else get_val_transforms(img_size))
    ds_poly = PolygonDataset(
        cfg["poly_img_dir"], cfg["poly_label_dir"], transforms=tfm, img_size=img_size)
    ds_dist = PolygonDistDataset(
        cfg["dist_img_dir"], cfg["dist_label_dir"], transforms=tfm, img_size=img_size)
    return ConcatDataset([ds_poly, ds_dist])
