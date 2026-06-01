"""
MCCG — A ConvNeXt-Based Multiple-Classifier Method for Cross-View
       Geo-Localization (IEEE TCSVT 2024, Shen et al.)

**Verbatim port** of the official MCCG code:
  - Model body (ConvNeXt-Tiny + TripletAttention + ClassBlocks + part_classifier)
    lives unchanged under ``models/mccg_pkg/ConvNext/``  — a direct copy of
    ``RefPaperMethod/MCCG-main/models/ConvNext/``.
  - This file is the **thin framework adapter** required by
    ``RefPaperMethod/ADAPTING.md §0``:
        * exposes the framework's ``forward(x1, x2) -> (y1, y2)`` contract;
        * during training, passes MCCG-main's ``(cls_list, feat_list)`` straight
          through so the existing framework train-loop branches
          (``cal_loss`` averaging over heads, ``cal_triplet_loss`` over
          concatenated views, ``cal_kl_loss`` over paired heads) consume them
          identically;
        * during eval, returns MCCG-main's stacked ``[B, 512, K]`` feature
          tensor (K = block + 1 = 3 by default) so ``test.py``'s rank-3 path
          L2-normalises with the sqrt(K) factor, exactly mirroring
          ``MCCG-main/test.py``.

Why a single shared backbone?
  MCCG-main's ``two_view_net.__init__`` (`models/model.py:5`) creates one
  ``make_convnext_model`` and routes both views through it:
      self.model_1 = make_convnext_model(...)
      def forward(self, x1, x2):
          y1 = self.model_1(x1) if x1 is not None else None
          y2 = self.model_1(x2) if x2 is not None else None
          return y1, y2
  Two-view weight sharing is implicit (one backbone). This wrapper mirrors it.

Loss-function compatibility:
  MCCG's ``losses/triplet_loss.Tripletloss`` and ``losses/cal_loss.cal_*`` are
  byte-faithful to the framework's ``utils.TripletLoss`` /
  ``utils.cal_{loss,triplet_loss,kl_loss}`` — same L2-normalise, same
  euclidean_dist, same opposite-view hard mining, same average-over-heads CE
  aggregation. So no MCCG-specific loss hook is needed in ``train.py``: the
  default ``is_safag/is_lpn/is_camp/is_sample4geo`` fall-through path picks up
  MCCG correctly via ``return_f=True``.

Optimizer:
  MCCG-main's ``optimizers/make_optimizer.py`` uses SGD with
  ``backbone_lr = 0.3 * lr`` and ``extra_lr = lr`` (momentum=0.9, nesterov,
  weight_decay=5e-4). The framework default backbone multiplier is 0.1 — that
  *would* be a deviation. The MCCG-specific 0.3 multiplier is wired up in
  ``utils.make_optimizer`` via a ``model == 'mccg'`` branch (see ADAPTING.md
  §0 — "optimizer + scheduler verbatim").
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .mccg_pkg import make_convnext_model


class MCCG(nn.Module):
    """Framework adapter; the real algorithm lives in ``models.mccg_pkg``."""

    def __init__(self, num_classes, block=2, return_f=False, pretrained=True,
                 resnet=False):
        super().__init__()
        # Single shared backbone, mirroring MCCG-main's two_view_net.
        # `return_f` is True iff opt.triplet_loss > 0 (framework convention in
        # models/__init__.create_model); when True, the inner forward returns
        # (cls_list, feat_list) — both length K = block + 1 = 3 by default.
        self.inner = make_convnext_model(
            num_class=num_classes, block=block,
            return_f=return_f, resnet=resnet,
        )
        self.num_classes     = num_classes
        self.block           = block
        self.return_f        = return_f
        # ``pretrained`` is unused by the inner constructor (MCCG-main's
        # ``timm.create_model('convnext_tiny', pretrained=True)`` always loads
        # weights). Kept on the signature for compatibility with
        # ``models/__init__.create_model``.

    # ------------------------------------------------------------------
    # train.py / test.py contract
    # ------------------------------------------------------------------
    def forward(self, x1, x2):
        # Train mode: each branch's build_convnext.forward returns
        #   (cls_list, feat_list)   when return_f=True
        #   logits_list             when return_f=False
        # Eval  mode: returns stacked [B, 512, K] tensor.
        if x1 is None:
            y1 = None
        else:
            y1 = self.inner(x1)

        if x2 is None:
            y2 = None
        else:
            y2 = self.inner(x2)

        return y1, y2
