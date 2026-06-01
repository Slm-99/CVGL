"""Paired-sampling datasets for DWDR — verbatim port of
``RefPaperMethod/DWDR-main/image_folder.py`` (only ``SatData`` and ``DroneData``,
which are what the ``swin-b + DWDR`` variant needs; the other classes from the
upstream file are unused here).

What "paired" means
-------------------
DWDR's `balance + decouple` recipe needs, per gradient step, **two** matched
(sat, drone) batches of the same classes:

  * ``SatData[i]``   → (sat_image_of_class_i,   random_drone_of_class_i, label_i)
  * ``DroneData[j]`` → (random_drone_of_class_j, sat_image_of_class_j,   label_j)

The two loaders are shuffled independently, so a single step zips one
``SatData`` batch with one ``DroneData`` batch — yielding **two independent
(sat, drone) pair groups** on (usually) **different** sets of classes per
step. ``decouple_loss`` then runs on each pair group and is averaged.

The framework's standard ``GeoDataset`` (used by SafeNet/FSRA/MCCG/...) only
yields **one** pair per step with a single shared class shuffle; to keep the
DWDR algorithm verbatim we wire these two loaders in via
``data/make_dataloader.py::make_dataset_dwdr``.
"""
from __future__ import annotations

import os

import numpy as np
import torch.utils.data as Data
from torchvision.datasets.folder import default_loader as _torch_default_loader


def has_file_allowed_extension(filename, extensions):
    return filename.lower().endswith(tuple(extensions))


def find_classes(d):
    classes = sorted([x for x in os.listdir(d)
                      if os.path.isdir(os.path.join(d, x))])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    return classes, class_to_idx


def make_pair_dataset(d, class_to_idx, extensions):
    images = []
    d = os.path.expanduser(d)
    for target in sorted(os.listdir(d)):
        sub = os.path.join(d, target)
        if not os.path.isdir(sub):
            continue
        for root, _, fnames in sorted(os.walk(sub)):
            for fname in sorted(fnames):
                if has_file_allowed_extension(fname, extensions):
                    images.append((os.path.join(root, fname),
                                   target, class_to_idx[target]))
    return images


# We use torchvision's default loader for PIL/accimage parity with the
# upstream code; it's identical to DWDR-main's pil_loader fallback.
default_loader = _torch_default_loader


_IMG_EXTS = ['.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif']


class SatData(Data.Dataset):
    """For each satellite image i, also load a random drone image of the same class.

    Verbatim from upstream (RefPaperMethod/DWDR-main/image_folder.py::SatData).
    """

    def __init__(self, root, transform=None, d_transform=None,
                 loader=default_loader, view='/drone/'):
        sat_root = root + '/satellite/'
        classes, class_to_idx = find_classes(sat_root)
        imgs = make_pair_dataset(sat_root, class_to_idx, _IMG_EXTS)
        if not imgs:
            raise RuntimeError(
                f'Found 0 images in satellite subfolders of: {root}\n'
                f'Supported extensions: {_IMG_EXTS}')

        self.root = root
        self.imgs = imgs
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.d_transform = d_transform
        self.loader = loader
        self.view = view

    def _get_pair_sample(self, drone_root, cls):
        folder = drone_root + str(cls)
        assert os.path.isdir(folder), f'no pair drone image at {folder}'
        # Recursive walk: DWDR-main only ever ran on University-1652 where
        # drone/<cls>/*.jpg is flat (so os.listdir worked). SUES-200 nests
        # files under drone/<cls>/<height>/*.jpg; the recursive walk handles
        # both layouts identically (algorithm-equivalent on U1652).
        files = []
        for r, _, fnames in os.walk(folder):
            for f in fnames:
                if has_file_allowed_extension(f, _IMG_EXTS):
                    files.append(os.path.join(r, f))
        assert files, f'no pair drone images at {folder}'
        # NB: np.random — DWDR-main upstream uses np.random.permutation here, so
        # the seeding hook should rely on numpy's global RNG (set by
        # train.py::seed_everything).
        return files[np.random.permutation(len(files))[0]]

    def __getitem__(self, index):
        path, _cls, target = self.imgs[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        d_path = self._get_pair_sample(self.root + self.view, _cls)
        d_img = self.loader(d_path)
        if self.d_transform is not None:
            d_img = self.d_transform(d_img)
        return img, d_img, target

    def __len__(self):
        return len(self.imgs)


class DroneData(Data.Dataset):
    """For each drone image i, also load the satellite image of the same class.

    Verbatim from upstream (RefPaperMethod/DWDR-main/image_folder.py::DroneData).
    """

    def __init__(self, root, transform=None, s_transform=None,
                 loader=default_loader, view='/drone/'):
        drone_root = root + view
        classes, class_to_idx = find_classes(drone_root)
        imgs = make_pair_dataset(drone_root, class_to_idx, _IMG_EXTS)
        if not imgs:
            raise RuntimeError(
                f'Found 0 images in drone subfolders of: {root}\n'
                f'Supported extensions: {_IMG_EXTS}')

        self.root = root
        self.imgs = imgs
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.s_transform = s_transform
        self.loader = loader

    def _get_pair_sample(self, sat_root, cls):
        folder = sat_root + str(cls)
        assert os.path.isdir(folder), f'no pair sat image at {folder}'
        files = os.listdir(folder)
        idx = np.random.permutation(len(files))[0]
        return os.path.join(folder, files[idx])

    def __getitem__(self, index):
        path, _cls, target = self.imgs[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        s_path = self._get_pair_sample(self.root + '/satellite/', _cls)
        s_img = self.loader(s_path)
        if self.s_transform is not None:
            s_img = self.s_transform(s_img)
        return img, s_img, target

    def __len__(self):
        return len(self.imgs)
