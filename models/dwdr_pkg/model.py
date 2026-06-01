"""Verbatim port of ``RefPaperMethod/DWDR-main/model.py`` — only the pieces
the swin-b + DWDR variant actually uses (ft_net_swin + ClassBlock + the
decouple_loss helpers). The big ft_net / ft_net_LPN / VGG / two_view_net /
three_view_net classes from the upstream model.py are unused in this variant
and are intentionally not copied (to keep models/dwdr_pkg/ minimal); the
upstream file remains intact under RefPaperMethod/DWDR-main/model.py for
reference.

Differences vs upstream:
  - ``_pool_swin_features`` extracted to handle timm >= 0.6 returning
    ``(B, H, W, C)`` from ``forward_features`` (upstream's ``mean(dim=1)``
    only worked for the older 3D ``(B, N, C)`` layout). Same fix the
    RefPaperMethod reproduction needed.

Public surface (mirrors upstream):
  - ``ft_net_swin(class_num, droprate=0.75, decouple=False)`` — Swin-B body
    + BatchNorm1d(1024) + ClassBlock(1024 → 512 → class_num).
  - ``ClassBlock(input_dim, class_num, droprate, ..., num_bottleneck=512)``.
  - ``decouple_loss(y1, y2, scale_loss, lambd, e1=1, e2=1)`` and
    ``off_diagonal(x)`` — Barlow-Twins-style decouple loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import init
import timm


# ─── weight init (verbatim) ───────────────────────────────────────────────────
def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, std=0.001)
        init.constant_(m.bias.data, 0.0)


# ─── ClassBlock (verbatim) ────────────────────────────────────────────────────
class ClassBlock(nn.Module):
    """Verbatim from DWDR-main/model.py::ClassBlock — drop-in 1:1."""

    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True,
                 num_bottleneck=512, linear=True, mid_dim=256):
        super().__init__()
        self.Linear = nn.Linear(input_dim, num_bottleneck)
        self.bnorm = nn.BatchNorm1d(num_bottleneck)
        init.kaiming_normal_(self.Linear.weight.data, a=0, mode='fan_out')
        init.constant_(self.Linear.bias.data, 0.0)
        init.normal_(self.bnorm.weight.data, 1.0, 0.02)
        init.constant_(self.bnorm.bias.data, 0.0)

        classifier = []
        if droprate > 0:
            classifier += [nn.Dropout(p=droprate)]
        classifier += [nn.Linear(num_bottleneck, class_num)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)
        self.classifier = classifier

    def forward(self, x):
        x = self.Linear(x)
        x = self.bnorm(x)
        x = self.classifier(x)
        return x


# ─── timm-version-tolerant swin pooling (the only non-verbatim addition) ─────
def _pool_swin_features(x: torch.Tensor) -> torch.Tensor:
    """Reduce timm swin ``forward_features`` output to (B, C).

    timm <0.6 returned ``(B, N, C)``; timm >=0.6 returns ``(B, H, W, C)``.
    Upstream DWDR-main only handled the 3D case; on timm 1.0.27 that path
    feeds a 3-D tensor into ``BatchNorm1d(1024)`` and crashes with
    ``running_mean should contain 7 elements not 1024``.
    """
    if x.dim() == 4:
        x = x.mean(dim=(1, 2))
    elif x.dim() == 3:
        x = x.mean(dim=1)
    return x


# ─── ft_net_swin (verbatim, only the pooling helper is new) ──────────────────
class ft_net_swin(nn.Module):
    """Verbatim from DWDR-main/model.py::ft_net_swin — single shared swin-b
    backbone + decouple BN (``self.bn``, 1024-d) + ClassBlock head (1024 →
    512 → class_num). ``forward(x)`` returns ``[logits, bn_features]`` when
    ``decouple=True``, else just ``logits``.
    """

    def __init__(self, class_num, droprate=0.75, decouple=False):
        super().__init__()
        # timm 1.0.27 silently maps this to swin_base_patch4_window7_224.ms_in22k.
        model_ft = timm.create_model('swin_base_patch4_window7_224_in22k',
                                     pretrained=True)
        model_ft.head = nn.Sequential()
        self.model = model_ft
        self.decouple = decouple
        # affine=False so the BN serves only as a normalisation projector for
        # the decouple loss — matches Barlow-Twins style normalisation.
        self.bn = nn.BatchNorm1d(1024, affine=False)
        self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x):
        x = self.model.forward_features(x)
        x = _pool_swin_features(x)
        if self.decouple:
            xf = self.bn(x)
        x = self.classifier(x)
        if self.decouple:
            return [x, xf]
        return x


# ─── decouple_loss (verbatim) ─────────────────────────────────────────────────
def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def decouple_loss(y1: torch.Tensor, y2: torch.Tensor,
                  scale_loss: float, lambd: float,
                  e1: int = 1, e2: int = 1):
    """Verbatim port of DWDR-main/train_mul_gpu.py::decouple_loss.

    Barlow-Twins-style cross-correlation decouple loss between two feature
    batches that should be class-aligned (same labels, different view). The
    diagonal is pulled to 1 (on-loss) and off-diagonal pulled to 0 (off-loss).

    Args:
        y1, y2     : (B, D) feature tensors, already BN-normalised.
        scale_loss : multiplicative scale (paper / DWDR-main default 1/32).
        lambd      : off-diagonal weight (swin-b + DWDR uses 0.002).
        e1, e2     : adaptive exponents on the magnitudes; swin-b + DWDR uses 1.

    Returns:
        (loss, on_diag_term, off_diag_term_weighted)
    """
    batch_size = y1.size(0)
    c = y1.T @ y2
    c.div_(batch_size)

    on_diag_vals = torch.diagonal(c)
    p_on = (1 - on_diag_vals) / 2
    on_diag = torch.pow(p_on, e1) * torch.pow(torch.diagonal(c).add_(-1), 2)
    on_diag = on_diag.sum().mul(scale_loss)

    off = off_diagonal(c)
    p_off = torch.abs(off)
    off_diag = torch.pow(p_off, e2) * torch.pow(off_diagonal(c), 2)
    off_diag = off_diag.sum().mul(scale_loss)

    loss = on_diag + off_diag * lambd
    return loss, on_diag, off_diag * lambd
