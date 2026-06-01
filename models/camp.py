"""
CAMP – Cross-view geo-localization by Contrastive Attribute Mining and
       Position-aware Partitioning  (TGRS 2024)

**Verbatim port** of the official CAMP code:
  - Model / losses / optimizer / scheduler logic all live unchanged under
    ``models/camp_pkg/`` (a direct copy of
    ``RefPaperMethod/CAMP-main/sample4geo/{hand_convnext,loss,Utils}/``).
  - This file is the **thin framework adapter** required by
    ``RefPaperMethod/ADAPTING.md §0``:
        * exposes the framework's ``forward(x1, x2) -> (y1, y2)`` contract;
        * during training, passes the inner network's outputs straight
          through (the per-step loss in ``train.py``'s ``is_camp`` branch
          consumes them);
        * during eval, returns the L2-normalised global gap_feature
          ([B, 1024]) so ``test.py`` can do plain cosine retrieval, exactly
          like CAMP-main's own ``predict()``.

Behaviour:
  - ``self.inner`` is CAMP-main's ``two_view_net`` (returns
    ``two_view_net.forward(x1, x2)``). With our defaults
    (``triplet_loss=0.0`` → CAMP-main's ``return_f=False``), the inner
    branch's training output is ``(gap_feature, part_features)``; with
    ``triplet_loss>0`` it becomes
    ``(cls_list, feat_list, gap_feature, part_features)``.
  - Eval mode in CAMP-main returns the same 2-tuple but ``self.training``
    is False, so the inner network skips the classifier path; we then take
    output[0] = ``gap_feature`` and L2-normalise it.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .camp_pkg.hand_convnext.model import make_model as _make_camp_model


def _build_camp_opts(num_classes: int, block: int, return_f: bool) -> SimpleNamespace:
    """Compose the SimpleNamespace expected by CAMP-main's make_model.

    Defaults mirror ``RefPaperMethod/CAMP-main/train_university.py`` (the
    ``only_fine=True`` / ``if_use_multiply_1=True`` path) verbatim.
    """
    opt = SimpleNamespace(
        nclasses=num_classes,
        block=block,                       # paper default for U-1652 = 2
        triplet_loss=0.3 if return_f else 0.0,
        resnet=False,
        pos_scale=0.6,
        if_learn_ECE_weights=True,
        learn_weight_D_D=0.0,
        learn_weight_S_S=0.0,
        learn_weight_D_fine_D_fine=0.5,
        learn_weight_D_fine_S_fine=1.0,
        learn_weight_S_fine_S_fine=0.0,
        views=2,
    )
    return opt


class CAMP(nn.Module):
    """Framework adapter; the real algorithm lives in ``models.camp_pkg``."""

    def __init__(self, num_classes, block=2, imgsize=384, return_f=False,
                 pretrained_path=None):
        super().__init__()
        # ``pretrained_path`` is silently ignored — CAMP-main's
        # ``timm.create_model('convnext_base', pretrained=True)`` pulls the
        # ConvNeXt-Base weights directly from facebookresearch / timm
        # (cached at ~/.cache/torch/hub/checkpoints/).
        opt = _build_camp_opts(num_classes, block=block, return_f=return_f)
        self.inner = _make_camp_model(opt)
        self._imgsize = imgsize
        self._block   = block

    # ------------------------------------------------------------------
    # train.py / test.py contract
    # ------------------------------------------------------------------
    def forward(self, x1, x2):
        if self.training:
            # Both x1 and x2 are provided during training; CAMP-main's
            # two_view_net.forward(x1, x2) returns (y1, y2) where each y_i is
            #   (gap_feature, part_features)                     when return_f=False
            #   (cls_list, feat_list, gap_feature, part_features) when return_f=True
            # We pass the 2-tuple straight through; the is_camp branch in
            # train.py unpacks output1[-2] / output1[-1] (gap / part) and
            # invokes the verbatim composite loss.
            return self.inner(x1, x2)

        # ── eval path (test.py) ──────────────────────────────────────────
        # test.py calls model(x, None) or model(None, x); CAMP-main's
        # two_view_net then routes through model_1(x) only and returns
        # (gap_feature, part_features).  We expose the L2-normalised
        # gap_feature; test.py's L2-normalise step is then a no-op.
        if x1 is not None and x2 is not None:
            y1 = self.inner(x1, x2)
            f1 = F.normalize(y1[0][0], dim=-1)
            f2 = F.normalize(y1[1][0], dim=-1)
            return f1, f2
        if x1 is not None:
            y = self.inner(x1, None)            # (gap_feature, part_features)
            return F.normalize(y[0], dim=-1), None
        if x2 is not None:
            y = self.inner(x2, None)
            return None, F.normalize(y[0], dim=-1)
        return None, None

    # ------------------------------------------------------------------
    # Exposed handles so train.py can access CAMP-main's learnable params
    # ------------------------------------------------------------------
    @property
    def logit_scale(self):
        return self.inner.logit_scale

    @property
    def logit_scale_blocks(self):
        return self.inner.logit_scale_blocks

    @property
    def ece_weight_D_fine_D_fine(self):
        return self.inner.ECE_weight_D_fine_D_fine

    @property
    def block_weights(self):
        # CAMP-main's `weights = [w_blocks1, w_blocks2, w_blocks3]`
        return [self.inner.w_blocks1, self.inner.w_blocks2, self.inner.w_blocks3]
