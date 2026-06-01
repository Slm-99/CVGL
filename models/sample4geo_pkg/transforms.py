"""Sample4Geo augmentation pipeline — verbatim port.

Lifted byte-faithfully from
``RefPaperMethod/Sample4Geo-main/sample4geo/dataset/university.py::get_transforms``
(plus the ``prob_flip`` coherent-flip step from ``U1652DatasetTrain.__getitem__``).
ADAPTING.md §0 lists augmentation as a high-priority verbatim item — the
framework's default torchvision transforms are substantially lighter than
Sample4Geo's albumentations pipeline, and that gap shows up as ~1.5 % R@1 / AP
in the framework adaptation.  Importing this module avoids that drift.

Usage:
    from models.sample4geo_pkg.transforms import (
        get_transforms_albu,
        PIL2AlbAdapter,
    )

The albumentations objects expect a numpy uint8 image; ``PIL2AlbAdapter``
takes a PIL.Image and produces a torch tensor, matching the framework's
expected ``transform(pil) -> tensor`` callable signature so that
``data/make_dataloader.py::GeoDataset`` can use them transparently.
"""
from __future__ import annotations

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transforms_albu(
    img_size,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
):
    """Return (val, train_sat, train_drone) albumentations Compose objects."""
    h = img_size[0]
    w = img_size[1]

    val_transforms = A.Compose([
        A.Resize(h, w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    train_sat_transforms = A.Compose([
        A.ImageCompression(quality_range=(90, 100), p=0.5),
        A.Resize(h, w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, p=0.5),
        A.OneOf([
            A.AdvancedBlur(p=1.0),
            A.Sharpen(p=1.0),
        ], p=0.3),
        A.OneOf([
            A.GridDropout(ratio=0.4, p=1.0),
            A.CoarseDropout(
                num_holes_range=(10, 25),
                hole_height_range=(int(0.1 * h), int(0.2 * h)),
                hole_width_range=(int(0.1 * w), int(0.2 * w)),
                p=1.0,
            ),
        ], p=0.3),
        A.RandomRotate90(p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    train_drone_transforms = A.Compose([
        A.ImageCompression(quality_range=(90, 100), p=0.5),
        A.Resize(h, w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15, p=0.5),
        A.OneOf([
            A.AdvancedBlur(p=1.0),
            A.Sharpen(p=1.0),
        ], p=0.3),
        A.OneOf([
            A.GridDropout(ratio=0.4, p=1.0),
            A.CoarseDropout(
                num_holes_range=(10, 25),
                hole_height_range=(int(0.1 * h), int(0.2 * h)),
                hole_width_range=(int(0.1 * w), int(0.2 * w)),
                p=1.0,
            ),
        ], p=0.3),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    return val_transforms, train_sat_transforms, train_drone_transforms


class PIL2AlbAdapter:
    """Wrap an albumentations Compose so it accepts a PIL image like torchvision.

    Sample4Geo's pipeline reads images with cv2 (uint8 numpy, BGR -> RGB before
    transform).  The framework's GeoDataset uses PIL.  This adapter converts
    PIL.Image -> uint8 numpy RGB array (already RGB because PIL's mode='RGB'),
    runs the albumentations chain, and returns the tensor in 'image' key.
    """

    __slots__ = ('alb',)

    def __init__(self, alb_compose):
        self.alb = alb_compose

    def __call__(self, pil_image):
        arr = np.asarray(pil_image)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        return self.alb(image=arr)['image']


def coherent_horizontal_flip(pil_query, pil_gallery, prob=0.5):
    """Apply the same random horizontal flip to both PIL images (or neither).

    Mirrors Sample4Geo-main/sample4geo/dataset/university.py::U1652DatasetTrain
    ``__getitem__`` (lines 73-75): ``if np.random.random() < prob_flip: flip
    both query and gallery``.  Called from GeoDataset for sample4geo runs.
    """
    if np.random.random() < prob:
        from PIL import ImageOps
        pil_query = ImageOps.mirror(pil_query)
        pil_gallery = ImageOps.mirror(pil_gallery)
    return pil_query, pil_gallery
