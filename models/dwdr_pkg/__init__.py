"""DWDR algorithm body — verbatim port from RefPaperMethod/DWDR-main/.

Per ADAPTING.md §0, the model architecture, loss, and pair-sampling logic are
kept byte-faithful with the upstream "swin-b + DWDR" configuration. Only the
framework integration layer (forward signature, eval-mode feature extraction)
is added in the parent ``models/dwdr.py`` thin wrapper.
"""
from .model import ft_net_swin, ClassBlock, decouple_loss, off_diagonal
from .image_folder import SatData, DroneData
