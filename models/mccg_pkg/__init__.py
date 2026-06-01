"""Verbatim port of RefPaperMethod/MCCG-main/models/ConvNext/ (TCSVT 2024).

Algorithm body lives here byte-faithful (after the two cross-version
compatibility patches already applied upstream in
``RefPaperMethod/MCCG-main`` — timm 1.0.27 `pretrained_cfg` kwarg drop and
NumPy 2.x `np.int` removal — both required to make the code run at all).

The thin framework adapter lives in ``models/mccg.py``.
"""
from .ConvNext import make_convnext_model

__all__ = ['make_convnext_model']
