"""
test.py – Unified feature extraction for all baseline models.
Supports both University-1652 and SUES-200 test layouts.

SUES-200 test structure:
  test/
    query_drone/<cls>/<height>/*.jpg     ← height subdir under class
    gallery_satellite/<cls>/*.jpg
    query_satellite/<cls>/*.jpg
    gallery_drone/<cls>/<height>/*.jpg

Usage:
  python test.py --model lpn \
      --checkpoint ./checkpoints/lpn_university/net_119.pth \
      --test_dir ./data/University-Release/test --dataset university

  python test.py --model lpn \
      --checkpoint ./checkpoints/lpn_sues200/net_119.pth \
      --test_dir ./data/SUES-200/test --dataset sues200
"""
from __future__ import print_function, division

import os
import sys
import math
import json
import time
import yaml
import argparse
import warnings

import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings('ignore')

from models import MODEL_REGISTRY
from evaluate_gpu import evaluate as _eval_query

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')

# SUES-200 drone images are nested as <cls>/<height>/*.jpg where height ∈ this set.
SUES200_HEIGHTS = ('150', '200', '250', '300')


def _is_image(f):
    return f.lower().endswith(IMG_EXTS)


def _collect_images(cls_dir):
    """
    Collect images from cls_dir, handling both:
      Flat:   cls_dir/*.jpg
      Height: cls_dir/<height>/*.jpg
    Returns sorted list of (path, label_int) tuples.
    """
    if not os.path.isdir(cls_dir):
        return []
    direct = sorted([os.path.join(cls_dir, f)
                     for f in os.listdir(cls_dir) if _is_image(f)])
    if direct:
        return direct
    # height sub-dirs
    paths = []
    for sub in sorted(os.listdir(cls_dir)):
        sub_path = os.path.join(cls_dir, sub)
        if os.path.isdir(sub_path):
            paths += sorted([os.path.join(sub_path, f)
                             for f in os.listdir(sub_path) if _is_image(f)])
    return paths


# ─── Custom test dataset (handles height subdirs) ─────────────────────────────

class TestDataset(Dataset):
    """
    Loads images from split_dir/<cls>/[<height>/]*.jpg
    Returns (image_tensor, label_int).
    """
    def __init__(self, split_dir, transform):
        self.transform = transform
        self.samples   = []   # list of (path, label_int)

        classes = sorted([d for d in os.listdir(split_dir)
                          if os.path.isdir(os.path.join(split_dir, d))])
        for cls in classes:
            try:
                label = int(cls)
            except ValueError:
                label = 0
            cls_dir = os.path.join(split_dir, cls)
            for p in _collect_images(cls_dir):
                self.samples.append((p, label))

        print(f'  [{os.path.basename(split_dir)}] '
              f'{len(classes)} classes, {len(self.samples)} images')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label

    @property
    def imgs(self):
        """Compatibility shim: return list of (path, label) like ImageFolder."""
        return self.samples


# ─── Args ─────────────────────────────────────────────────────────────────────

def get_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',      default='lpn', type=str,
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument('--dataset',    default='university', type=str,
                        choices=['university', 'sues200'])
    parser.add_argument('--gpu_ids',    default='0', type=str)
    parser.add_argument('--data_root',  default=os.environ.get('UAV_DATA_ROOT', './data'),
                        type=str)
    parser.add_argument('--test_dir',   default='{data_root}/University-Release/test',
                        type=str)
    parser.add_argument('--checkpoint', default='', type=str, required=True)
    parser.add_argument('--batchsize',  default=128, type=int)
    parser.add_argument('--h',          default=256, type=int)
    parser.add_argument('--w',          default=256, type=int)
    parser.add_argument('--ms',         default='1', type=str)
    parser.add_argument('--mode',       default=1, type=int,
                        help='1: satellite->drone  2: drone->satellite')
    parser.add_argument('--num_worker', default=4, type=int)
    opt = parser.parse_args()

    # load training config from checkpoint directory
    config_path = os.path.join(os.path.dirname(opt.checkpoint), 'opts.yaml')
    if os.path.isfile(config_path):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        for k in ('block', 'share', 'views', 'nclasses', 'h', 'w',
                  'n_ctrl', 'keep_ratios', 'crop_ratio',
                  'pretrained_path', 'triplet_loss'):
            if k in cfg:
                setattr(opt, k, cfg[k])

    for k, v in [('block', 4), ('share', True), ('views', 2),
                 ('nclasses', 701), ('triplet_loss', 0),
                 ('n_ctrl', 3), ('keep_ratios', None), ('crop_ratio', 0.25),
                 ('pretrained_path', '')]:
        if not hasattr(opt, k):
            setattr(opt, k, v)

    # expand ${VAR} and {data_root} placeholders
    for k, v in list(vars(opt).items()):
        if isinstance(v, str):
            new = os.path.expandvars(v).replace('{data_root}', opt.data_root)
            setattr(opt, k, new)

    return opt


# ─── Helpers ──────────────────────────────────────────────────────────────────

def fliplr(img):
    return img.index_select(3, torch.arange(img.size(3)-1, -1, -1).long())


def which_view(name):
    if 'satellite' in name: return 1
    if 'street'    in name: return 2
    if 'drone'     in name: return 3
    return -1


def get_id(samples):
    labels = [s[1] for s in samples]
    paths  = [s[0] for s in samples]
    return labels, paths


# ─── SUES-200 per-height helpers ──────────────────────────────────────────────

def _height_from_path(path):
    """Return '150'/'200'/'250'/'300' for a SUES-200 drone image path, else None.

    Drone images live at `.../<cls>/<height>/<img>.jpg`; satellite images have
    no height subdir (so the second-to-last component is the class id and this
    returns None — those samples are excluded from per-height filtering).
    """
    if not path:
        return None
    parts = path.replace('\\', '/').split('/')
    if len(parts) >= 2 and parts[-2] in SUES200_HEIGHTS:
        return parts[-2]
    return None


def _compute_metrics_inproc(qf_np, ql_list, gf_np, gl_list, device):
    """Compute R@1/5/10/top1/AP for one (query, gallery) split, in-process.

    Mirrors `evaluate_gpu.run_eval` so per-height numbers use the exact same
    cmc/AP code path as the pooled numbers — they only differ in which features
    are passed in.
    """
    qf = torch.as_tensor(qf_np, dtype=torch.float32).to(device)
    gf = torch.as_tensor(gf_np, dtype=torch.float32).to(device)
    ql = np.asarray(ql_list)
    gl = np.asarray(gl_list)

    CMC   = torch.IntTensor(len(gl)).zero_()
    ap    = 0.0
    valid = 0
    for i in range(len(ql)):
        ap_tmp, cmc_tmp = _eval_query(qf[i], ql[i], gf, gl)
        if cmc_tmp[0] == -1:
            continue
        CMC   += cmc_tmp
        ap    += ap_tmp
        valid += 1
    if valid == 0:
        return None
    CMC     = CMC.float() / valid
    mAP     = ap / valid * 100
    r5_idx  = min(4, len(CMC) - 1)
    r10_idx = min(9, len(CMC) - 1)
    rt1_idx = min(max(round(len(gl) * 0.01), 0), len(CMC) - 1)
    return {
        'r1':  round(float(CMC[0]       * 100), 2),
        'r5':  round(float(CMC[r5_idx]  * 100), 2),
        'r10': round(float(CMC[r10_idx] * 100), 2),
        'rt1': round(float(CMC[rt1_idx] * 100), 2),
        'ap':  round(float(mAP), 2),
    }


def per_height_eval_sues200(query_feature, query_label, query_path,
                            gallery_feature, gallery_label, gallery_path,
                            mode, device):
    """Run per-height SUES-200 evaluation; return dict {height: metrics_dict}.

    mode=1 (sat→drone): filter gallery by height (query is one sat img per class).
    mode=2 (drone→sat): filter query  by height (gallery is one sat img per class).
    """
    qf_np = query_feature.numpy()   if hasattr(query_feature,   'numpy') else query_feature
    gf_np = gallery_feature.numpy() if hasattr(gallery_feature, 'numpy') else gallery_feature
    per_height = {}
    print('\n=== Per-height SUES-200 evaluation ===')
    for h in SUES200_HEIGHTS:
        if mode == 2:
            mask = np.array([_height_from_path(p) == h for p in query_path])
            idx  = np.where(mask)[0]
            if len(idx) == 0: continue
            m = _compute_metrics_inproc(
                qf_np[idx], [query_label[i] for i in idx],
                gf_np,      gallery_label, device)
            n_q, n_g = len(idx), len(gallery_label)
        else:
            mask = np.array([_height_from_path(p) == h for p in gallery_path])
            idx  = np.where(mask)[0]
            if len(idx) == 0: continue
            m = _compute_metrics_inproc(
                qf_np, query_label,
                gf_np[idx], [gallery_label[i] for i in idx], device)
            n_q, n_g = len(query_label), len(idx)
        if m is None:
            continue
        print(f'[height={h}m] q={n_q} g={n_g}  '
              f'R@1:{m["r1"]:.2f} R@5:{m["r5"]:.2f} R@10:{m["r10"]:.2f} '
              f'Rtop1:{m["rt1"]:.2f} AP:{m["ap"]:.2f}')
        per_height[h] = m
    return per_height


# ─── Feature extraction ───────────────────────────────────────────────────────

def extract_feature(model, dataloader, view_index, opt, ms):
    features = torch.FloatTensor()
    for img, _label in tqdm(dataloader, desc=f'  view={view_index}'):
        ff = None
        for flip in range(2):
            if flip == 1:
                img = fliplr(img)
            inp = img.cuda() if torch.cuda.is_available() else img
            for scale in ms:
                if scale != 1:
                    inp_s = nn.functional.interpolate(
                        inp, scale_factor=scale, mode='bilinear',
                        align_corners=False)
                else:
                    inp_s = inp

                with torch.no_grad():
                    if opt.views == 2:
                        y1, y2 = model(inp_s, None) if view_index == 1 \
                             else model(None, inp_s)
                        out = y1 if view_index == 1 else y2
                    else:
                        args3 = [None, None, None]
                        args3[view_index - 1] = inp_s
                        out = model(*args3)[view_index - 1]

                    if isinstance(out, tuple):
                        out = out[0]

                ff = out if ff is None else ff + out

        # L2-normalise
        if len(ff.shape) == 3:
            fnorm = torch.norm(ff, p=2, dim=1, keepdim=True) * math.sqrt(ff.size(-1))
            ff = ff.div(fnorm.expand_as(ff)).view(ff.size(0), -1)
        else:
            fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
            ff    = ff.div(fnorm.expand_as(ff))

        features = torch.cat((features, ff.data.cpu()), 0)
    return features


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    opt = get_opt()

    gpu_ids = [int(i) for i in opt.gpu_ids.split(',') if int(i) >= 0]
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    use_gpu = torch.cuda.is_available()
    if gpu_ids:
        cudnn.benchmark = True

    ms = [math.sqrt(float(s)) for s in opt.ms.split(',')]

    tf = transforms.Compose([
        transforms.Resize((opt.h, opt.w), interpolation=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    # ── build test datasets ───────────────────────────────────────────────────
    split_names = ['query_satellite', 'query_drone',
                   'gallery_satellite', 'gallery_drone']
    img_datasets = {}
    for s in split_names:
        p = os.path.join(opt.test_dir, s)
        if os.path.isdir(p):
            img_datasets[s] = TestDataset(p, tf)
        else:
            print(f'[warn] split not found: {p}')

    loaders = {s: DataLoader(img_datasets[s], batch_size=opt.batchsize,
                             shuffle=False, num_workers=opt.num_worker)
               for s in img_datasets}

    # ── load model ────────────────────────────────────────────────────────────
    print(f'Model: {opt.model}  Checkpoint: {opt.checkpoint}')
    from models import create_model
    model = create_model(opt)
    state = torch.load(opt.checkpoint, map_location='cpu', weights_only=False)
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    if use_gpu:
        model = model.cuda()

    # ── pick query / gallery ──────────────────────────────────────────────────
    if opt.mode == 1:
        query_name, gallery_name = 'query_satellite', 'gallery_drone'
        direction = 'sat2drone'
    elif opt.mode == 2:
        query_name, gallery_name = 'query_drone', 'gallery_satellite'
        direction = 'drone2sat'
    else:
        raise ValueError('mode must be 1 (sat2drone) or 2 (drone2sat)')

    which_q = which_view(query_name)
    which_g = which_view(gallery_name)
    print(f'{direction}: {query_name} ({which_q}) -> {gallery_name} ({which_g})')

    gallery_label, gallery_path = get_id(img_datasets[gallery_name].imgs)
    query_label,   query_path   = get_id(img_datasets[query_name].imgs)

    # ── extract ───────────────────────────────────────────────────────────────
    since = time.time()
    query_feature   = extract_feature(model, loaders[query_name],   which_q, opt, ms)
    gallery_feature = extract_feature(model, loaders[gallery_name], which_g, opt, ms)
    elapsed = time.time() - since
    print(f'Extraction: {elapsed//60:.0f}m {elapsed%60:.0f}s')

    result = {
        'gallery_f':     gallery_feature.numpy(),
        'gallery_label': gallery_label,
        'gallery_path':  gallery_path,
        'query_f':       query_feature.numpy(),
        'query_label':   query_label,
        'query_path':    query_path,
    }
    mat_path = os.path.join('cache', 'pytorch_result.mat')
    os.makedirs(os.path.dirname(mat_path), exist_ok=True)
    scipy.io.savemat(mat_path, result)
    print(f'Saved {mat_path}')
    os.system(f'{sys.executable} evaluate_gpu.py --result {mat_path}')

    # SUES-200 only: also break down R@1/AP per-height (150/200/250/300m).
    # Paper-standard protocol — the pooled numbers above mix all heights.
    if opt.dataset == 'sues200':
        device     = 'cuda' if use_gpu else 'cpu'
        per_height = per_height_eval_sues200(
            query_feature, query_label, query_path,
            gallery_feature, gallery_label, gallery_path,
            opt.mode, device)
        sidecar = os.path.join('cache', f'per_height_mode{opt.mode}.json')
        with open(sidecar, 'w') as f:
            json.dump(per_height, f, indent=2)
        print(f'[per-height] saved {sidecar}')
