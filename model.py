"""
YOLOv8s with Distance Head + Polygon Heads

Architecture:
  - Standard YOLOv8s backbone + neck (P3/P4/P5 feature maps)
  - Detection head  (cls + box, standard)
  - Distance head   (1 value per anchor, fed from neck outputs)
  - Polygon heads   (3 heads × (B, N, 24) output, fed from box-head conv2)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Primitive blocks
# ---------------------------------------------------------------------------

class ConvBN(nn.Module):
    """Conv2d + BatchNorm2d + SiLU (default) activation."""

    def __init__(self, in_c: int, out_c: int, k: int = 1, s: int = 1,
                 p: int = -1, act: bool = True):
        super().__init__()
        pad = p if p >= 0 else k // 2
        self.conv = nn.Conv2d(in_c, out_c, k, s, pad, bias=False)
        self.bn   = nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.03)
        self.act  = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c: int, shortcut: bool = True, e: float = 0.5):
        super().__init__()
        h = int(c * e)
        self.cv1 = ConvBN(c, h, 3)
        self.cv2 = ConvBN(h, c, 3)
        self.add = shortcut

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions (YOLOv8 C2f)."""

    def __init__(self, in_c: int, out_c: int, n: int = 1, shortcut: bool = False, e: float = 0.5):
        super().__init__()
        h = int(out_c * e)
        self.cv1 = ConvBN(in_c, 2 * h, 1)
        self.cv2 = ConvBN((2 + n) * h, out_c, 1)
        self.m   = nn.ModuleList(Bottleneck(h, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).split(self.cv1.conv.out_channels // 2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 5):
        super().__init__()
        h = in_c // 2
        self.cv1 = ConvBN(in_c, h, 1)
        self.cv2 = ConvBN(h * 4, out_c, 1)
        self.m   = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))


class DFL(nn.Module):
    """Distribution Focal Loss conv layer."""

    def __init__(self, c: int = 16):
        super().__init__()
        self.c = c
        self.conv = nn.Conv2d(c, 1, 1, bias=False)
        x = torch.arange(c, dtype=torch.float32)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c, 1, 1))
        self.conv.weight.requires_grad = False

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c, a).transpose(2, 1).softmax(1)).view(b, 4, a)


# ---------------------------------------------------------------------------
# Backbone  (YOLOv8s scale: width=0.50, depth=0.33)
# ---------------------------------------------------------------------------

class YOLOv8Backbone(nn.Module):
    def __init__(self, w: float = 0.50, d: float = 0.33):
        super().__init__()
        def c(base): return max(round(base * w), 1)
        def n(base): return max(round(base * d), 1)

        self.p1 = ConvBN(3,    c(64),  3, 2)          # stride 2  → /2
        self.p2 = nn.Sequential(
            ConvBN(c(64),  c(128), 3, 2),              # /4
            C2f(c(128), c(128), n(3), shortcut=True),
        )
        self.p3 = nn.Sequential(
            ConvBN(c(128), c(256), 3, 2),              # /8
            C2f(c(256), c(256), n(6), shortcut=True),
        )
        self.p4 = nn.Sequential(
            ConvBN(c(256), c(512), 3, 2),              # /16
            C2f(c(512), c(512), n(6), shortcut=True),
        )
        self.p5 = nn.Sequential(
            ConvBN(c(512), c(512), 3, 2),              # /32
            C2f(c(512), c(512), n(3), shortcut=True),
            SPPF(c(512), c(512)),
        )

    def forward(self, x):
        x  = self.p1(x)
        p2 = self.p2(x)
        p3 = self.p3(p2)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        return p3, p4, p5


# ---------------------------------------------------------------------------
# Neck  (PAN-FPN, YOLOv8s)
# ---------------------------------------------------------------------------

class YOLOv8Neck(nn.Module):
    def __init__(self, w: float = 0.50, d: float = 0.33):
        super().__init__()
        def c(base): return max(round(base * w), 1)
        def n(base): return max(round(base * d), 1)

        # top-down
        self.up        = nn.Upsample(scale_factor=2, mode="nearest")
        self.n3_c2f    = C2f(c(512) + c(256), c(256), n(3))
        self.n4_c2f    = C2f(c(256) + c(128), c(128), n(3))
        # bottom-up
        self.n5_conv   = ConvBN(c(128), c(128), 3, 2)
        self.n5_c2f    = C2f(c(128) + c(256), c(256), n(3))
        self.n6_conv   = ConvBN(c(256), c(256), 3, 2)
        self.n6_c2f    = C2f(c(256) + c(512), c(512), n(3))

        self.out_channels = [c(128), c(256), c(512)]

    def forward(self, p3, p4, p5):
        # top-down
        n3 = self.n3_c2f(torch.cat([self.up(p5), p4], 1))
        n4 = self.n4_c2f(torch.cat([self.up(n3), p3], 1))
        # bottom-up
        n5 = self.n5_c2f(torch.cat([self.n5_conv(n4), n3], 1))
        n6 = self.n6_c2f(torch.cat([self.n6_conv(n5), p5], 1))
        return n4, n5, n6          # strides: 8, 16, 32


# ---------------------------------------------------------------------------
# Detection Head (standard YOLOv8 decoupled head)
# ---------------------------------------------------------------------------

class DetectHead(nn.Module):
    """
    Standard YOLOv8 decoupled head.
    Returns raw tensors; decoding is done in post-processing.
    box_conv2_outputs: list of 3 tensors — fed to polygon heads.
    """

    def __init__(self, nc: int, ch: Tuple[int, ...], reg_max: int = 16):
        super().__init__()
        self.nc      = nc
        self.reg_max = reg_max
        self.no      = nc + 4 * reg_max        # outputs per anchor
        self.dfl     = DFL(reg_max)

        c2 = max(16, ch[0] // 4, reg_max * 4)
        c3 = max(ch[0], min(nc, 100))

        # box branch  (2 ConvBN layers per scale)
        self.box_cv1 = nn.ModuleList(ConvBN(x, c2, 3) for x in ch)
        self.box_cv2 = nn.ModuleList(ConvBN(c2, c2, 3) for x in ch)
        self.box_out = nn.ModuleList(nn.Conv2d(c2, 4 * reg_max, 1) for _ in ch)

        # cls branch
        self.cls_cv1 = nn.ModuleList(ConvBN(x, c3, 3) for x in ch)
        self.cls_cv2 = nn.ModuleList(ConvBN(c3, c3, 3) for _ in ch)
        self.cls_out = nn.ModuleList(nn.Conv2d(c3, nc, 1) for _ in ch)

    def forward(self, feats: List[torch.Tensor]):
        """
        Returns:
            preds        list[Tensor]  each (B, no, H, W)
            box_cv2_out  list[Tensor]  each (B, c2, H, W)  ← for polygon heads
        """
        box_cv2_out = []
        preds       = []

        for i, x in enumerate(feats):
            bx = self.box_cv1[i](x)
            bx = self.box_cv2[i](bx)
            box_cv2_out.append(bx)

            cx = self.cls_cv1[i](x)
            cx = self.cls_cv2[i](cx)

            pred = torch.cat([self.box_out[i](bx), self.cls_out[i](cx)], 1)
            preds.append(pred)

        return preds, box_cv2_out


# ---------------------------------------------------------------------------
# Distance Head
# ---------------------------------------------------------------------------

class DistanceHead(nn.Module):
    """
    Two ConvBN layers (one per scale fused together) → 1 distance per anchor.
    Input:  3 neck feature maps  (B, C_i, H_i, W_i)
    Output: list of 3 Tensors  (B, 1, H_i, W_i)
    """

    def __init__(self, ch: Tuple[int, ...], hidden: int = 64):
        super().__init__()
        self.cv1 = nn.ModuleList(ConvBN(c, hidden, 3) for c in ch)
        self.cv2 = nn.ModuleList(ConvBN(hidden, 1, 1, act=False) for _ in ch)

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        return [self.cv2[i](self.cv1[i](f)) for i, f in enumerate(feats)]


# ---------------------------------------------------------------------------
# Polygon Head
# ---------------------------------------------------------------------------

class PolygonHead(nn.Module):
    """
    Takes one scale's box_cv2 output → (B, N_anchors, 24).
    The 24 values represent 12 (x, y) polygon vertices (relative offsets).
    """

    def __init__(self, in_c: int, num_points: int = 12):
        super().__init__()
        self.num_points = num_points
        self.out = nn.Conv2d(in_c, num_points * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        B, _, H, W = x.shape
        out = self.out(x)                         # (B, 24, H, W)
        out = out.permute(0, 2, 3, 1)             # (B, H, W, 24)
        return out.reshape(B, H * W, 24)          # (B, N, 24)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class YOLOv8CustomModel(nn.Module):
    """
    YOLOv8s + distance head + polygon heads.

    Args:
        nc:          number of classes
        num_points:  polygon vertices (default 12 → 24 coords)
        reg_max:     DFL bins
        w, d:        width / depth multipliers (0.50 / 0.33 for YOLOv8s)
    """

    def __init__(self, nc: int = 80, num_points: int = 12,
                 reg_max: int = 16, w: float = 0.50, d: float = 0.33):
        super().__init__()
        self.nc         = nc
        self.num_points = num_points
        self.reg_max    = reg_max

        self.backbone = YOLOv8Backbone(w, d)
        self.neck     = YOLOv8Neck(w, d)

        neck_ch = tuple(self.neck.out_channels)       # (c128, c256, c512)
        self.detect_head  = DetectHead(nc, neck_ch, reg_max)
        self.dist_head    = DistanceHead(neck_ch)

        # polygon head needs to know the c2 dim used inside DetectHead
        c2 = max(16, neck_ch[0] // 4, reg_max * 4)
        self.poly_heads = nn.ModuleList(
            PolygonHead(c2, num_points) for _ in neck_ch
        )

        self._initialize_biases()

    # ------------------------------------------------------------------
    def _initialize_biases(self):
        for head, s in zip(self.detect_head.cls_out, [8, 16, 32]):
            head.bias.data[:] = math.log(5 / (self.nc * (640 / s) ** 2))
        for head in self.detect_head.box_out:
            head.bias.data[:] = 1.0

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Returns:
            det_preds   list[3] of (B, nc+4*reg_max, H, W)
            dist_preds  list[3] of (B, 1, H, W)
            poly_preds  list[3] of (B, N, 24)
        """
        p3, p4, p5 = self.backbone(x)
        n4, n5, n6 = self.neck(p3, p4, p5)

        feats = [n4, n5, n6]
        det_preds, box_cv2_out = self.detect_head(feats)
        dist_preds = self.dist_head(feats)
        poly_preds = [self.poly_heads[i](box_cv2_out[i]) for i in range(3)]

        return det_preds, dist_preds, poly_preds

    # ------------------------------------------------------------------
    def load_yolov8s_weights(self, ckpt_path: str, strict: bool = False):
        """Load official YOLOv8s weights (backbone + neck only)."""
        state = torch.load(ckpt_path, map_location="cpu")
        if "model" in state:
            state = state["model"].float().state_dict()
        missing, unexpected = self.load_state_dict(state, strict=strict)
        print(f"Loaded {ckpt_path}  |  missing={len(missing)}  unexpected={len(unexpected)}")
