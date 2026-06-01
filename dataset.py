"""
Dataset loaders:

  PolygonDataset      — large dataset with polygon labels, no distance.
                        Provides dummy distance (-10.0).

  PolygonDistDataset  — smaller dataset with polygon + distance labels.

  ConcatDetDataset    — concatenation wrapper used by the DataLoader.

Label format on disk (one .txt per image, YOLO-style):
  Each row:  <class_id> <x1> <y1> <x2> <y2> ... <x12> <y12>
               = 1 + 24 floats (normalised 0–1)
  For PolygonDistDataset an extra column is appended:
             <class_id> <x1> <y1> ... <x12> <y12> <distance_m>

Bounding box is derived from the polygon's axis-aligned bounding rectangle.
"""

import os
import cv2
import math
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset
from typing import List, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2

DUMMY_DIST = -10.0          # sentinel for "no distance label"
NUM_PTS    = 12             # polygon vertices
IMG_SIZE   = 640            # training resolution


# ---------------------------------------------------------------------------
# Augmentation pipelines
# ---------------------------------------------------------------------------

def get_train_transforms(img_size: int = IMG_SIZE):
    return A.Compose([
        A.LongestMaxSize(img_size),
        A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT, value=114),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
        A.GaussNoise(p=0.1),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ToTensorV2(),
    ], keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))


def get_val_transforms(img_size: int = IMG_SIZE):
    return A.Compose([
        A.LongestMaxSize(img_size),
        A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT, value=114),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ToTensorV2(),
    ], keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def poly_to_xyxy(poly_norm: np.ndarray, w: int, h: int) -> np.ndarray:
    """(24,) normalised → xyxy pixel bbox."""
    xs = poly_norm[0::2] * w
    ys = poly_norm[1::2] * h
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def read_label_file(path: str, has_distance: bool = False):
    """
    Returns list of dicts:
      {'class_id': int, 'poly': (24,) float32 normalised,
       'distance': float  (DUMMY_DIST if not has_distance)}
    """
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 25:
                continue
            cls  = int(vals[0])
            poly = np.array(vals[1:25], dtype=np.float32)
            dist = float(vals[25]) if (has_distance and len(vals) > 25) else DUMMY_DIST
            rows.append({"class_id": cls, "poly": poly, "distance": dist})
    return rows


# ---------------------------------------------------------------------------
# Base Dataset
# ---------------------------------------------------------------------------

class _BaseDetDataset(Dataset):
    def __init__(self, img_dir: str, label_dir: str,
                 has_distance: bool, transforms=None,
                 img_size: int = IMG_SIZE, max_det: int = 100):
        self.img_dir      = img_dir
        self.label_dir    = label_dir
        self.has_distance = has_distance
        self.transforms   = transforms
        self.img_size     = img_size
        self.max_det      = max_det
        self.strides      = [8, 16, 32]

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.samples = sorted([
            f for f in os.listdir(img_dir) if f.lower().endswith(exts)
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_name   = self.samples[idx]
        img_path   = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir,
                                  os.path.splitext(img_name)[0] + ".txt")

        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        labels = read_label_file(label_path, self.has_distance)

        # build keypoints list for albumentations (NUM_PTS per object)
        keypoints, kp_meta = [], []
        for obj in labels:
            xs = obj["poly"][0::2] * W
            ys = obj["poly"][1::2] * H
            for x, y in zip(xs, ys):
                keypoints.append((float(x), float(y)))
            kp_meta.append({"class_id": obj["class_id"], "distance": obj["distance"]})

        if self.transforms:
            res       = self.transforms(image=img, keypoints=keypoints)
            img_t     = res["image"]                         # (3, H', W')
            new_kps   = res["keypoints"]
        else:
            img_t   = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
            new_kps = keypoints

        _, H2, W2 = img_t.shape

        # reconstruct polygons from transformed keypoints
        n_obj   = len(labels)
        gt_cls  = np.zeros((self.max_det,), dtype=np.int64)
        gt_bbox = np.zeros((self.max_det, 4), dtype=np.float32)
        gt_poly = np.zeros((self.max_det, 24), dtype=np.float32)
        gt_dist = np.full((self.max_det,), DUMMY_DIST, dtype=np.float32)
        mask_gt = np.zeros((self.max_det,), dtype=np.float32)

        for i, meta in enumerate(kp_meta):
            if i >= self.max_det:
                break
            kp_start = i * NUM_PTS
            pts = new_kps[kp_start: kp_start + NUM_PTS]
            if len(pts) < NUM_PTS:
                continue
            xs  = np.array([p[0] for p in pts], dtype=np.float32)
            ys  = np.array([p[1] for p in pts], dtype=np.float32)
            poly_flat = np.empty(24, dtype=np.float32)
            poly_flat[0::2] = xs / W2
            poly_flat[1::2] = ys / H2

            bbox = poly_to_xyxy(poly_flat, W2, H2)
            if (bbox[2] - bbox[0]) < 1 or (bbox[3] - bbox[1]) < 1:
                continue

            gt_cls[i]    = meta["class_id"]
            gt_bbox[i]   = bbox
            gt_poly[i]   = poly_flat
            gt_dist[i]   = meta["distance"]
            mask_gt[i]   = 1.0

        # distance map (for distance loss, assigned to stride-grid)
        gt_dist_map = self._build_dist_maps(gt_dist, gt_bbox, mask_gt, H2, W2)

        return {
            "image":      img_t,
            "gt_labels":  torch.from_numpy(gt_cls).unsqueeze(-1),     # (max_det, 1)
            "gt_bboxes":  torch.from_numpy(gt_bbox),                   # (max_det, 4)
            "gt_polys":   torch.from_numpy(gt_poly),                   # (max_det, 24)
            "mask_gt":    torch.from_numpy(mask_gt).unsqueeze(-1),     # (max_det, 1)
            "gt_dist_map": [dm.unsqueeze(0) for dm in gt_dist_map],    # list[3] (1, H_s, W_s)
        }

    def _build_dist_maps(self, gt_dist, gt_bbox, mask_gt, H, W):
        """
        For each stride, create a (1, H/s, W/s) map.
        Grid cells whose centre falls inside a valid GT bbox get the GT distance.
        Others get DUMMY_DIST.
        """
        maps = []
        for s in self.strides:
            gh, gw = H // s, W // s
            dmap = np.full((gh, gw), DUMMY_DIST, dtype=np.float32)
            for i in range(len(gt_dist)):
                if mask_gt[i] < 0.5:
                    continue
                if gt_dist[i] <= DUMMY_DIST + 1.0:
                    continue
                x1, y1, x2, y2 = gt_bbox[i]
                # grid cells whose centres are inside the box
                xs = (np.arange(gw) + 0.5) * s
                ys = (np.arange(gh) + 0.5) * s
                col_mask = (xs >= x1) & (xs <= x2)
                row_mask = (ys >= y1) & (ys <= y2)
                dmap[np.ix_(row_mask, col_mask)] = gt_dist[i]
            maps.append(torch.from_numpy(dmap))
        return maps


# ---------------------------------------------------------------------------
# Public Dataset classes
# ---------------------------------------------------------------------------

class PolygonDataset(_BaseDetDataset):
    """Large dataset — polygons only, no distance labels."""
    def __init__(self, img_dir, label_dir, transforms=None, **kw):
        super().__init__(img_dir, label_dir, has_distance=False,
                         transforms=transforms, **kw)


class PolygonDistDataset(_BaseDetDataset):
    """Smaller dataset — polygons + distance labels."""
    def __init__(self, img_dir, label_dir, transforms=None, **kw):
        super().__init__(img_dir, label_dir, has_distance=True,
                         transforms=transforms, **kw)


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def collate_fn(batch):
    """
    Pads gt_dist_map lists to same spatial size per scale and stacks.
    """
    images     = torch.stack([b["image"] for b in batch])
    gt_labels  = torch.stack([b["gt_labels"] for b in batch])
    gt_bboxes  = torch.stack([b["gt_bboxes"] for b in batch])
    gt_polys   = torch.stack([b["gt_polys"] for b in batch])
    mask_gt    = torch.stack([b["mask_gt"] for b in batch])

    # dist_maps: list[scale] of (B, 1, H_s, W_s)
    n_scales = len(batch[0]["gt_dist_map"])
    gt_dist_map = []
    for s in range(n_scales):
        maps = [b["gt_dist_map"][s] for b in batch]
        gt_dist_map.append(torch.stack(maps))   # (B, 1, H_s, W_s)

    return {
        "image":       images,
        "gt_labels":   gt_labels,
        "gt_bboxes":   gt_bboxes,
        "gt_polys":    gt_polys,
        "mask_gt":     mask_gt,
        "gt_dist_map": gt_dist_map,
    }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_datasets(cfg: dict, split: str = "train"):
    """
    cfg expected keys:
      poly_img_dir, poly_label_dir
      dist_img_dir, dist_label_dir
      img_size (optional)
    """
    img_size = cfg.get("img_size", IMG_SIZE)
    tfm = get_train_transforms(img_size) if split == "train" else get_val_transforms(img_size)

    ds_poly = PolygonDataset(
        cfg["poly_img_dir"], cfg["poly_label_dir"], transforms=tfm, img_size=img_size)
    ds_dist = PolygonDistDataset(
        cfg["dist_img_dir"], cfg["dist_label_dir"], transforms=tfm, img_size=img_size)

    return ConcatDataset([ds_poly, ds_dist])
