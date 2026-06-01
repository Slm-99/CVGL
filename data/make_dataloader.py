"""
Unified dataset loader for University-1652 and SUES-200.

University-1652 train layout:
  train/
    satellite/<cls>/*.jpg
    drone/<cls>/*.jpg

SUES-200 train layout:
  train/
    satellite/<cls>/*.jpg          ← flat, one image per class
    drone/<cls>/<height>/*.jpg     ← height subdir under each class

SUES-200 test layout:
  test/
    query_drone/<cls>/<height>/*.jpg
    gallery_satellite/<cls>/*.jpg
    query_satellite/<cls>/*.jpg
    gallery_drone/<cls>/<height>/*.jpg

The loader auto-detects which layout is present per view.
"""
import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')


def _is_image(fname):
    return fname.lower().endswith(IMG_EXTS)


def _collect_images(cls_dir):
    """
    Collect all image paths under cls_dir, handling two structures:
      Flat:   cls_dir/*.jpg
      Height: cls_dir/<height>/*.jpg   (one extra level of subdirs)

    Returns a flat list of image paths.
    """
    if not os.path.isdir(cls_dir):
        return []

    # Gather direct image files
    direct = [os.path.join(cls_dir, f)
              for f in os.listdir(cls_dir) if _is_image(f)]
    if direct:
        return sorted(direct)

    # No direct images → look one level deeper (height subdirs)
    paths = []
    for sub in sorted(os.listdir(cls_dir)):
        sub_path = os.path.join(cls_dir, sub)
        if os.path.isdir(sub_path):
            paths += sorted([os.path.join(sub_path, f)
                             for f in os.listdir(sub_path) if _is_image(f)])
    return paths


def _detect_view_dir(base, view_type):
    """Find satellite or drone subfolder under base, tolerating name variants."""
    if view_type == 'satellite':
        candidates = ['satellite', 'satellite-view', 'satellite_view', 'Satellite']
    else:
        candidates = ['drone', 'drone_view', 'drone_view_512', 'Drone']
    for c in candidates:
        p = os.path.join(base, c)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(
        f'Cannot find {view_type} folder in: {base}\n'
        f'Contents: {os.listdir(base)}')


# ─── Training Dataset ─────────────────────────────────────────────────────────

class GeoDataset(Dataset):
    """
    Joint satellite + drone dataset.

    Works for both University-1652 (flat drone) and SUES-200
    (drone images nested under height subdirs: drone/<cls>/<height>/*.jpg).
    All height levels are merged into one pool per class.
    """
    def __init__(self, root, transforms_dict, pair_flip_prob: float = 0.0):
        super().__init__()
        self.tf_drone = transforms_dict['train']
        self.tf_sat   = transforms_dict['satellite']
        # pair_flip_prob > 0 → apply the SAME random horizontal flip to both
        # sat and drone PIL images before per-side transforms (Sample4Geo
        # protocol, see RefPaperMethod/Sample4Geo-main/sample4geo/dataset/
        # university.py::U1652DatasetTrain.__getitem__).  When the per-side
        # transforms also contain their own RandomHorizontalFlip, this
        # stacks — but for sample4geo the per-side transforms have no flip
        # (only RandomRotate90 on sat) so pair_flip is the only flip source.
        self.pair_flip_prob = pair_flip_prob

        sat_dir   = _detect_view_dir(root, 'satellite')
        drone_dir = _detect_view_dir(root, 'drone')
        print(f'[GeoDataset] sat_dir={sat_dir}')
        print(f'[GeoDataset] drone_dir={drone_dir}')

        class_data = {}

        all_classes = sorted([d for d in os.listdir(sat_dir)
                               if os.path.isdir(os.path.join(sat_dir, d))])

        for cls in all_classes:
            sat_imgs   = _collect_images(os.path.join(sat_dir,   cls))
            drone_imgs = _collect_images(os.path.join(drone_dir, cls))

            if len(sat_imgs) == 0 or len(drone_imgs) == 0:
                continue
            class_data[cls] = {'satellite': sat_imgs, 'drone': drone_imgs}

        self.cls_names  = sorted(class_data.keys())
        self.label_map  = {c: i for i, c in enumerate(self.cls_names)}
        self.class_data = class_data

        total_sat   = sum(len(v['satellite']) for v in class_data.values())
        total_drone = sum(len(v['drone'])     for v in class_data.values())
        print(f'[GeoDataset] valid_classes={len(self.cls_names)} '
              f'sat_imgs={total_sat} drone_imgs={total_drone}')

        if len(self.cls_names) == 0:
            # Print diagnostics to help debug
            sample_cls = all_classes[0] if all_classes else None
            if sample_cls:
                sat_sample = os.path.join(sat_dir, sample_cls)
                drone_sample = os.path.join(drone_dir, sample_cls)
                print(f'[DEBUG] sat  sample ({sample_cls}): '
                      f'{os.listdir(sat_sample)[:5]}')
                print(f'[DEBUG] drone sample ({sample_cls}): '
                      f'{os.listdir(drone_sample)[:5]}')
                drone_sub = os.path.join(drone_sample,
                                         os.listdir(drone_sample)[0])
                if os.path.isdir(drone_sub):
                    print(f'[DEBUG] drone sub ({os.listdir(drone_sample)[0]}): '
                          f'{os.listdir(drone_sub)[:5]}')
            raise RuntimeError(
                'No valid classes found.\n'
                f'sat_dir   = {sat_dir}\n'
                f'drone_dir = {drone_dir}\n'
                'Check that both views have images for the same class names.')

    def _sample(self, paths):
        return Image.open(np.random.choice(paths)).convert('RGB')

    def __getitem__(self, idx):
        cls   = self.cls_names[idx]
        label = self.label_map[cls]
        sat_img   = self._sample(self.class_data[cls]['satellite'])
        drone_img = self._sample(self.class_data[cls]['drone'])
        # Coherent horizontal flip (sample4geo protocol; see __init__ docstring)
        if self.pair_flip_prob > 0 and np.random.random() < self.pair_flip_prob:
            from PIL import ImageOps
            sat_img   = ImageOps.mirror(sat_img)
            drone_img = ImageOps.mirror(drone_img)
        sat_t   = self.tf_sat(sat_img)
        drone_t = self.tf_drone(drone_img)
        return sat_t, sat_t, drone_t, label

    def __len__(self):
        return len(self.cls_names)


# ─── Sampler ──────────────────────────────────────────────────────────────────

class GeoSampler:
    def __init__(self, dataset, batchsize=8, sample_num=1):
        self.n          = len(dataset)
        self.batchsize  = batchsize
        self.sample_num = sample_num

    def __iter__(self):
        indices = np.arange(self.n)
        np.random.shuffle(indices)
        return iter(np.repeat(indices, self.sample_num))

    def __len__(self):
        return self.n * self.sample_num


# ─── Collate ──────────────────────────────────────────────────────────────────

def collate_fn(batch):
    imgs_sat, imgs_st, imgs_drone, labels = zip(*batch)
    labels = torch.tensor(labels, dtype=torch.long)
    return ([torch.stack(imgs_sat),   labels],
            [torch.stack(imgs_st),    labels],
            [torch.stack(imgs_drone), labels])


# ─── Transforms ───────────────────────────────────────────────────────────────

def build_transforms(opt):
    from .augmentation import RandomErasing, ImageNetPolicy

    h, w = opt.h, opt.w
    pad  = getattr(opt, 'pad', 0)

    # ── Sample4Geo: use the paper's albumentations chain verbatim.
    # ADAPTING.md §0 lists augmentation as a high-priority verbatim item; the
    # framework's torchvision defaults are substantially lighter and cost
    # ~1.5 % R@1/AP in the adaptation otherwise.
    if getattr(opt, 'model', '').lower() == 'sample4geo':
        from models.sample4geo_pkg.transforms import (
            get_transforms_albu, PIL2AlbAdapter,
        )
        val_t, sat_t, drone_t = get_transforms_albu((h, w))
        return {
            'train':     PIL2AlbAdapter(drone_t),
            'satellite': PIL2AlbAdapter(sat_t),
            'val':       PIL2AlbAdapter(val_t),
        }

    train_base = [
        transforms.Resize((h, w), interpolation=3),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if pad > 0:
        train_base.insert(1, transforms.RandomCrop((h, w)))
        train_base.insert(1, transforms.Pad(pad, padding_mode='edge'))

    sat_base = [
        transforms.Resize((h, w), interpolation=3),
        transforms.RandomAffine(90),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if pad > 0:
        sat_base.insert(1, transforms.RandomCrop((h, w)))
        sat_base.insert(1, transforms.Pad(pad, padding_mode='edge'))

    if getattr(opt, 'erasing_p', 0) > 0:
        train_base.append(RandomErasing(probability=opt.erasing_p, mean=[0.0]*3))
    if getattr(opt, 'color_jitter', False):
        jitter = transforms.ColorJitter(0.1, 0.1, 0.1, 0)
        train_base.insert(0, jitter)
        sat_base.insert(0, jitter)
    if getattr(opt, 'DA', False):
        train_base.insert(0, ImageNetPolicy())

    return {
        'train':     transforms.Compose(train_base),
        'satellite': transforms.Compose(sat_base),
        'val':       transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}


# ─── 3-view (LPN-style) factory ───────────────────────────────────────────────

def make_dataset_3view(opt):
    """
    LPN-style 3-view (+ optional Google extra) training data.

    Mirrors RefPaperMethod/LPN-main/train.py:
      - 4 independent torchvision.datasets.ImageFolder loaders
        (satellite / street / drone [+ google if opt.extra_Google])
      - each loader has its own shuffle
      - training loop zips them step-by-step
    Returns a DICT of DataLoaders, NOT a single loader.
    """
    from torchvision import datasets
    tf      = build_transforms(opt)
    extra   = bool(getattr(opt, 'extra_Google', False))
    view_names = ['satellite', 'street', 'drone'] + (['google'] if extra else [])
    transform_map = {
        'satellite': tf['satellite'],
        'street':    tf['train'],
        'drone':     tf['train'],
        'google':    tf['train'],
    }

    image_datasets = {}
    for view in view_names:
        view_dir = os.path.join(opt.data_dir, view)
        try:
            image_datasets[view] = datasets.ImageFolder(
                view_dir, transform_map[view], allow_empty=True)
        except TypeError:
            # older torchvision: no allow_empty
            image_datasets[view] = datasets.ImageFolder(
                view_dir, transform_map[view])

    seed = int(getattr(opt, 'seed', 42))
    loaders = {}
    for view in view_names:
        g = torch.Generator(); g.manual_seed(seed)
        loaders[view] = DataLoader(
            image_datasets[view], batch_size=opt.batchsize, shuffle=True,
            num_workers=getattr(opt, 'num_worker', 4),
            pin_memory=True,
            worker_init_fn=getattr(opt, 'worker_init_fn', None),
            generator=g)

    class_names   = image_datasets['street'].classes   # follow official choice
    dataset_sizes = {v: len(image_datasets[v]) for v in view_names}
    print(f'[make_dataset_3view] views={view_names} sizes={dataset_sizes}')
    return loaders, class_names, dataset_sizes


# ─── DWDR-style paired factory (SatData + DroneData) ─────────────────────────

def make_dataset_dwdr(opt):
    """DWDR-style two-paired-loader training data.

    Mirrors RefPaperMethod/DWDR-main/train_mul_gpu.py:
      - one ``SatData`` loader   → yields (sat,   paired_drone, label) batches
      - one ``DroneData`` loader → yields (drone, paired_sat,   label) batches
      - the train loop zips them step-by-step, so each step receives **two**
        independent class-shuffled pair groups (this is what enables the
        symmetric ``decouple_loss`` averaging in DWDR).

    The two loaders are independent (different shuffle seeds per epoch), so a
    given step's "sat" and "drone" branches will generally see DIFFERENT class
    sets — exactly as DWDR-main does.

    Returns a DICT of DataLoaders ``{'sat_pair': ..., 'drone_pair': ...}``,
    NOT a single loader, so ``train.py::train_dwdr`` can zip them.
    """
    from models.dwdr_pkg import SatData, DroneData

    tf = build_transforms(opt)
    # SatData: satellite image gets the satellite transform (with the extra
    # RandomAffine(90)); its paired drone gets the drone transform.
    sat_ds = SatData(
        root=opt.data_dir,
        transform=tf['satellite'],
        d_transform=tf['train'],
    )
    # DroneData: drone image gets the drone transform; its paired satellite
    # gets the satellite transform.
    drone_ds = DroneData(
        root=opt.data_dir,
        transform=tf['train'],
        s_transform=tf['satellite'],
    )

    seed = int(getattr(opt, 'seed', 42))
    g_sat = torch.Generator(); g_sat.manual_seed(seed)
    g_drone = torch.Generator(); g_drone.manual_seed(seed + 1)
    loaders = {
        'sat_pair': DataLoader(
            sat_ds, batch_size=opt.batchsize, shuffle=True,
            num_workers=getattr(opt, 'num_worker', 4),
            pin_memory=True,
            worker_init_fn=getattr(opt, 'worker_init_fn', None),
            generator=g_sat,
        ),
        'drone_pair': DataLoader(
            drone_ds, batch_size=opt.batchsize, shuffle=True,
            num_workers=getattr(opt, 'num_worker', 4),
            pin_memory=True,
            worker_init_fn=getattr(opt, 'worker_init_fn', None),
            generator=g_drone,
        ),
    }
    class_names   = sat_ds.classes
    dataset_sizes = {
        'sat_pair'  : len(sat_ds),
        'drone_pair': len(drone_ds),
        # the training loop uses 'satellite' for the warm-iter calc below;
        # alias it so downstream code that pokes dataset_sizes['satellite']
        # (warm_iter, framework log header) keeps working.
        'satellite' : len(sat_ds),
        'drone'     : len(drone_ds),
    }
    print(f'[make_dataset_dwdr] sat_pair={len(sat_ds)}  drone_pair={len(drone_ds)}  '
          f'classes={len(class_names)}')
    return loaders, class_names, dataset_sizes


# ─── Main factory ─────────────────────────────────────────────────────────────

def make_dataset(opt):
    # DWDR needs its own twin-loader factory (SatData + DroneData); see
    # make_dataset_dwdr.  Detected by model name so the config doesn't need a
    # custom views value (DWDR-main itself uses views=3 in CLI but only to
    # hit the balance/decouple branch — that's not the framework's semantics).
    if getattr(opt, 'model', '').lower() == 'dwdr':
        return make_dataset_dwdr(opt)
    if int(getattr(opt, 'views', 2)) >= 3:
        return make_dataset_3view(opt)
    tf         = build_transforms(opt)
    # Sample4Geo applies a coherent horizontal flip (sat + drone together) at
    # p=0.5 in its dataset; the per-side transforms otherwise have no flip.
    # Other models use independent flips inside their per-side transforms, so
    # we leave pair_flip_prob at 0.
    pair_flip = 0.5 if getattr(opt, 'model', '').lower() == 'sample4geo' else 0.0
    dataset    = GeoDataset(opt.data_dir, transforms_dict=tf,
                            pair_flip_prob=pair_flip)
    sampler    = GeoSampler(dataset, batchsize=opt.batchsize,
                            sample_num=getattr(opt, 'sample_num', 1))
    dataloader = DataLoader(dataset, batch_size=opt.batchsize,
                            sampler=sampler,
                            num_workers=getattr(opt, 'num_worker', 4),
                            pin_memory=True,
                            collate_fn=collate_fn,
                            worker_init_fn=getattr(opt, 'worker_init_fn', None))
    dataset_sizes = {x: len(dataset) * getattr(opt, 'sample_num', 1)
                     for x in ['satellite', 'drone']}
    return dataloader, dataset.cls_names, dataset_sizes