"""Verbatim Sample4Geo internals.

Copied byte-faithfully from RefPaperMethod/Sample4Geo-main/sample4geo/.
Only the framework-integration layer (forward signature, train.py hook,
make_optimizer branch) lives outside this package — see ADAPTING.md §0.
"""
from .model import TimmModel
from .loss import InfoNCE
