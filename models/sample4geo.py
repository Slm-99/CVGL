"""
Sample4Geo — Hard Negative Sampling For Cross-View Geo-Localisation (ICCV 2023)

**Verbatim port** of the official Sample4Geo code:
  - Backbone (timm ``convnext_base.fb_in22k_ft_in1k_384``) and InfoNCE loss
    live unchanged under ``models/sample4geo_pkg/`` (byte-for-byte copy of
    ``RefPaperMethod/Sample4Geo-main/sample4geo/{model,loss}.py``).
  - This file is the **thin framework adapter** required by
    ``RefPaperMethod/ADAPTING.md §0``:
        * exposes the framework's ``forward(x1, x2) -> (y1, y2)`` contract;
        * during training, passes the raw features straight through (the
          ``is_sample4geo`` branch in ``train.py`` consumes them);
        * during eval, returns the L2-normalised global feature so
          ``test.py`` can do plain cosine retrieval, exactly like
          Sample4Geo-main's own evaluate path (``F.normalize`` + cosine).

Why a single backbone?
  Sample4Geo-main creates one ``TimmModel`` and applies it to both query and
  reference views — see ``train_university.py::TimmModel(...)`` (line 129)
  and ``trainer.py::train`` (``features1, features2 = model(query, reference)``,
  line 39). Weights are shared across views. This wrapper does the same.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sample4geo_pkg.model import TimmModel


def _restore_timm_convnext():
    """Undo CAMP-pkg's override of timm's convnext_* names in the registry.

    ``models/camp_pkg/hand_convnext/ConvNext/backbones/model_convnext.py``
    declares its own ``@register_model`` decorators for ``convnext_tiny/small/
    base/large/xlarge``.  Because ``models/__init__.py`` imports CAMP before
    Sample4Geo, those names point to CAMP's custom class by the time we ask
    timm to build ``convnext_base.fb_in22k_ft_in1k_384`` — the result is the
    wrong class with the wrong pretrained URL (224 weights, no
    ``set_grad_checkpointing``).  Reloading timm's official convnext module
    re-applies its own ``@register_model`` decorators last, restoring the
    correct entrypoint without touching CAMP's own direct-import code path
    (CAMP builds its model via ``ConvNext.backbones.model_convnext`` directly,
    bypassing timm.create_model, so it is unaffected by this restore).
    """
    import importlib
    import timm.models.convnext as _tm_convnext
    importlib.reload(_tm_convnext)


class Sample4Geo(nn.Module):
    """Framework adapter; the real algorithm lives in ``models.sample4geo_pkg``."""

    DEFAULT_MODEL = 'convnext_base.fb_in22k_ft_in1k_384'

    def __init__(self, num_classes, block=4, imgsize=384, return_f=False,
                 pretrained_path=None, model_name: str | None = None,
                 grad_checkpointing: bool = True):
        super().__init__()
        # ``num_classes`` / ``block`` / ``return_f`` / ``pretrained_path`` are
        # part of the framework contract but unused by Sample4Geo: it has no
        # classifier head and pulls backbone weights from timm/HF directly.
        _restore_timm_convnext()
        self._model_name = model_name or self.DEFAULT_MODEL
        self.inner = TimmModel(self._model_name, pretrained=True, img_size=imgsize)
        self._imgsize = imgsize
        if grad_checkpointing:
            self.inner.set_grad_checkpointing(True)

    # ------------------------------------------------------------------
    # train.py / test.py contract
    # ------------------------------------------------------------------
    def forward(self, x1, x2=None):
        if self.training:
            # Both views during training; Sample4Geo-main's TimmModel.forward
            # returns ``(features1, features2)`` when called with two args
            # (model.py:36-44). Pass straight through; the ``is_sample4geo``
            # branch in train.py runs the symmetric InfoNCE on these.
            return self.inner(x1, x2)

        # ── eval path (test.py) ──────────────────────────────────────────
        # test.py calls model(x, None) for satellite view-1 and model(None, x)
        # for drone view-3. Return the L2-normalised feature on the active
        # side (None on the inactive side, to match the (y1, y2) tuple).
        if x1 is not None and x2 is not None:
            f1, f2 = self.inner(x1, x2)
            return F.normalize(f1, dim=-1), F.normalize(f2, dim=-1)
        if x1 is not None:
            f = self.inner(x1)
            return F.normalize(f, dim=-1), None
        if x2 is not None:
            f = self.inner(x2)
            return None, F.normalize(f, dim=-1)
        return None, None

    # ------------------------------------------------------------------
    # Exposed handles so train.py can access Sample4Geo-main's learnable temp
    # ------------------------------------------------------------------
    @property
    def logit_scale(self):
        # Sample4Geo-main parameter (model.py:24): initialised to log(1/0.07);
        # used as ``logit_scale.exp()`` inside InfoNCE.
        return self.inner.logit_scale
