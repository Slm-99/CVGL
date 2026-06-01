"""
DWDR — Decoupling and Reorganizing Cross-View Geo-Localization Representation
        (Wang et al., arXiv:2402.04566) — Swin-B + DWDR variant.

**Verbatim port** of the official DWDR code per ADAPTING.md §0:
  - Model body (Swin-B + 1024-d BN projector for decouple + ClassBlock head),
    pair-sampling datasets, and the ``decouple_loss`` formula all live unchanged
    under ``models/dwdr_pkg/`` — direct copies of the relevant pieces of
    ``RefPaperMethod/DWDR-main/{model.py, image_folder.py, train_mul_gpu.py}``.
  - This file is the **thin framework adapter** required by ADAPTING.md §0.2:
        * exposes the framework's ``forward(x1, x2) -> (y1, y2)`` contract;
        * during training, returns ``(logits, bn_features)`` tuples per branch
          (the per-step DWDR loss in ``train.py::_dwdr_step`` consumes them
          directly: CE on logits, ``decouple_loss`` on bn_features);
        * during eval, returns the 512-d post-bnorm feature **without** the
          final classifier ``Linear(512, nclasses)`` — exactly what
          ``RefPaperMethod/DWDR-main/test_mul_gpu.py`` does by setting
          ``model.classifier.classifier = nn.Sequential()`` after loading.

Why a single shared backbone?
  ``RefPaperMethod/DWDR-main/train_mul_gpu.py`` instantiates ONE ``ft_net_swin``
  and routes all four forwards (sat, paired-drone, drone, paired-sat) through
  the same module. Two-view weight sharing is implicit. This wrapper mirrors it.

Loss-function compatibility:
  DWDR's loss is **not** a sum of framework primitives — it's CE plus a
  Barlow-Twins-style ``decouple_loss`` weighted by ``g`` against the CE.
  Therefore ``train.py`` needs an ``is_dwdr`` hook that:
    1. Pulls two paired batches from ``data.make_dataset_dwdr`` per step,
    2. Runs 4 forwards (sat / paired-drone / drone / paired-sat),
    3. Computes ``decouple_loss`` on both (sat ⟂ drone) pair groups and
       averages, then ``loss = g * insloss + (1-g) * deloss``.
  This is wired in ``train.py::train_dwdr`` + ``_dwdr_step``.

Optimizer:
  ``RefPaperMethod/DWDR-main/train_mul_gpu.py`` uses SGD with
  ``backbone_lr = 0.1 * lr`` and ``head_lr = lr`` (momentum=0.9, nesterov,
  weight_decay=5e-4). The framework's generic ``_split_params`` already does
  the 0.1x backbone multiplier — so **no DWDR-specific branch is needed in
  utils.make_optimizer**. The scheduler is ``StepLR(step_size=80, gamma=0.1)``
  which differs from the framework's default ``MultiStepLR([70,110])`` only by
  having one milestone instead of two — overridden via ``opt.steps``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .dwdr_pkg import ft_net_swin
from .dwdr_pkg.model import _pool_swin_features


class DWDR(nn.Module):
    """Framework adapter; the real algorithm lives in ``models.dwdr_pkg``."""

    def __init__(self, num_classes, droprate=0.75, decouple=True, **_kwargs):
        super().__init__()
        # decouple=True so ``self.inner(x)`` returns ``[logits, bn_features]``
        # at train time (the DWDR step needs both); at eval time we don't
        # call ``self.inner.forward`` at all — see ``_extract_feat`` below.
        self.inner = ft_net_swin(num_classes, droprate=droprate, decouple=decouple)
        self.num_classes = num_classes
        self.decouple = decouple
        # Bookkeeping kept for parity with other wrappers (MCCG / CAMP).
        self.droprate = droprate

    # ------------------------------------------------------------------
    # train.py / test.py contract
    # ------------------------------------------------------------------
    def forward(self, x1, x2):
        """
        Train mode:
            ``y1, y2 = model(x1, x2)`` where each ``yi = [logits, bn_features]``
            (a Python list, as returned by ``ft_net_swin.forward`` with
            ``decouple=True``). Either input may be ``None``.

        Eval mode:
            Returns the 512-d post-bnorm feature for each non-None branch
            (mirrors DWDR-main/test_mul_gpu.py, which removes the final
            classifier Linear after loading). ``test.py`` then L2-normalises
            and computes cosine retrieval.
        """
        if self.training:
            y1 = self.inner(x1) if x1 is not None else None
            y2 = self.inner(x2) if x2 is not None else None
            return y1, y2

        # Eval: extract the 512-d feature directly without going through the
        # final classifier Linear. We deliberately don't mutate ``self.inner``
        # so the model can be flipped back to train mode (e.g. for resuming).
        y1 = self._extract_feat(x1) if x1 is not None else None
        y2 = self._extract_feat(x2) if x2 is not None else None
        return y1, y2

    @torch.no_grad()
    def _extract_feat(self, x):
        """Inference-time feature extraction equivalent to DWDR-main test
        (``model.classifier.classifier = nn.Sequential()``):

            swin.forward_features → pool → ClassBlock.Linear (1024→512) →
            ClassBlock.bnorm → return.

        Skips the trailing ``Dropout + Linear(512, nclasses)`` — that part is
        only needed during the cross-entropy training step.
        """
        swin = self.inner
        feat = swin.model.forward_features(x)
        feat = _pool_swin_features(feat)        # (B, 1024)
        feat = swin.classifier.Linear(feat)     # 1024 → 512
        feat = swin.classifier.bnorm(feat)      # bn (512-d)
        return feat
