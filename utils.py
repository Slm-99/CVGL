"""
utils.py - training helpers shared by train.py and test.py.

This file keeps the project-wide interfaces stable while matching the
reference SAFE-Net implementation where it matters:
  - SAFE-Net uses three optimizer groups: loc_net/FAM, transformer, heads.
  - TripletLoss mines hard positives/negatives across the two views only.
  - KL loss is averaged over paired heads as in the reference code.
"""

from __future__ import print_function, division

import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


# Optimizer

def _split_params(model):
    """
    Generic split into backbone and classifier parameters.
    Anything whose name contains a classifier key is treated as a head.
    """
    head_keys = ('classifier', 'class_block', 'class_block1', 'class_block2')
    head, backbone = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in head_keys):
            head.append(p)
        else:
            backbone.append(p)
    return backbone, head


def _safe_param_groups(model, lr):
    """Reference SAFE-Net split: FAM, ViT backbone, then remaining heads."""
    core = model.module if isinstance(model, nn.DataParallel) else model
    loc_model = getattr(core, 'loc_model', None)
    if loc_model is None:
        return None
    if not hasattr(loc_model, 'transformer') or not hasattr(loc_model, 'loc_net'):
        return None

    fam_params = [p for p in loc_model.loc_net.parameters()
                  if p.requires_grad]
    transformer_params = [p for p in loc_model.transformer.parameters()
                          if p.requires_grad]

    fam_ids = {id(p) for p in fam_params}
    transformer_ids = {id(p) for p in transformer_params}
    head_params = [p for p in core.parameters()
                   if p.requires_grad
                   and id(p) not in fam_ids
                   and id(p) not in transformer_ids]

    groups = [
        {'params': fam_params, 'lr': 0.01 * lr, 'name': 'safe_fam'},
        {'params': transformer_params, 'lr': 0.30 * lr,
         'name': 'safe_transformer'},
        {'params': head_params, 'lr': lr, 'name': 'safe_heads'},
    ]
    return [g for g in groups if g['params']]


def make_optimizer(model, opt):
    """Pick optimizer + scheduler per-model.

    Default: SGD + MultiStepLR (framework convention, SAFE-Net / FSRA / LPN / ...).
    CAMP: AdamW + cosine + 10% warmup, **verbatim CAMP-main** — see
    ``ADAPTING.md §0`` (algorithm verbatim). The cosine scheduler needs
    ``total_steps`` which depends on the dataloader; we return a placeholder
    LambdaLR here and ``train_model`` rebuilds the real scheduler once
    ``steps_per_epoch`` is known.
    """
    lr = opt.lr
    model_name = getattr(opt, 'model', '').lower()

    if model_name == 'camp':
        # CAMP-main's default optimizer block (train_university.py:443-445):
        #   optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        # No param-group split; ``lr_decouple`` / ``lr_blockweights`` defaults
        # are None so the single-group AdamW path is hit.
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        # Placeholder; rebuilt in train.py::train_model once total_steps known.
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        return optimizer, scheduler

    if model_name == 'sample4geo':
        # Sample4Geo-main verbatim (train_university.py:247):
        #   optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        # Single group, no decoupling.  Cosine + 10 % warmup scheduler is
        # rebuilt by ``train.py::train_model`` once ``steps_per_epoch`` is
        # known (the per-step cadence matches Sample4Geo-main's ``trainer.py``).
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        return optimizer, scheduler

    if model_name == 'mccg':
        # MCCG-main verbatim (RefPaperMethod/MCCG-main/optimizers/make_optimizer.py).
        # SGD(momentum=0.9, nesterov, wd=5e-4) with two param groups:
        #   backbone (.inner.model_1.convnext)  → 0.3 * lr
        #   everything else (classifier heads + TripletAttention) → lr
        # **The 0.3 backbone multiplier is non-default** — the framework's generic
        # `_split_params` would use 0.1, which slows convergence by ~3× on the
        # ConvNeXt body. See ADAPTING.md §0 (optimizer + scheduler verbatim).
        core = model.module if isinstance(model, nn.DataParallel) else model
        backbone_ids = set()
        # MCCG's two_view_net has a single shared backbone at .inner.model_1.convnext;
        # our adapter exposes the build_convnext as .inner directly, with backbone
        # attribute .convnext.
        if hasattr(core, 'inner') and hasattr(core.inner, 'convnext'):
            backbone_ids = {id(p) for p in core.inner.convnext.parameters()}
        elif hasattr(core, 'inner') and hasattr(core.inner, 'model_1') \
                and hasattr(core.inner.model_1, 'convnext'):
            backbone_ids = {id(p) for p in core.inner.model_1.convnext.parameters()}
        if not backbone_ids:
            raise RuntimeError('MCCG: could not locate ConvNeXt backbone for LR grouping')
        backbone_params, extra_params = [], []
        for p in core.parameters():
            if not p.requires_grad:
                continue
            (backbone_params if id(p) in backbone_ids else extra_params).append(p)
        param_groups = [
            {'params': backbone_params, 'lr': 0.3 * lr, 'name': 'mccg_backbone'},
            {'params': extra_params,    'lr': lr,        'name': 'mccg_extra'},
        ]
        optimizer = torch.optim.SGD(
            param_groups,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
        )
        milestones = list(getattr(opt, 'steps', [80, 120]))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=0.1,
        )
        return optimizer, scheduler

    param_groups = _safe_param_groups(model, lr)

    if param_groups is None:
        backbone_params, head_params = _split_params(model)
        param_groups = [
            {'params': backbone_params, 'lr': lr * 0.1, 'name': 'backbone'},
            {'params': head_params, 'lr': lr, 'name': 'head'},
        ]

    optimizer = torch.optim.SGD(
        param_groups,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )

    milestones = list(getattr(opt, 'steps', [70, 110]))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.1,
    )
    return optimizer, scheduler


# Checkpointing

def _ckpt_dir(name):
    return os.path.join('./checkpoints', name)


def save_network(model, name, epoch):
    d = _ckpt_dir(name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'net_{epoch:03d}.pth')
    sd = model.module.state_dict() if isinstance(model, nn.DataParallel) \
        else model.state_dict()
    torch.save(sd, path)
    return path


def copyfiles2checkpoints(opt):
    """
    Snapshot opts.yaml and key source files under checkpoints/<opt.name>/.
    test.py reads opts.yaml later to rebuild model settings for evaluation.
    """
    d = _ckpt_dir(opt.name)
    os.makedirs(d, exist_ok=True)

    dump = {}
    for k, v in vars(opt).items():
        try:
            yaml.safe_dump({k: v})
            dump[k] = v
        except Exception:
            continue
    with open(os.path.join(d, 'opts.yaml'), 'w') as f:
        yaml.safe_dump(dump, f, sort_keys=False)

    for src in ('train.py', 'test.py', 'evaluate_gpu.py', 'utils.py',
                'models/__init__.py'):
        if os.path.isfile(src):
            dst = os.path.join(d, os.path.basename(src))
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass


# Losses

def cal_loss(outputs, labels, ce_fn):
    """
    Cross-entropy for logits Tensor, list of logits, or list of (logit, feat).
    """
    if isinstance(outputs, list):
        loss = 0.
        for o in outputs:
            if isinstance(o, tuple):
                o = o[0]
            loss = loss + ce_fn(o, labels)
        return loss / max(len(outputs), 1)
    if isinstance(outputs, tuple):
        outputs = outputs[0]
    return ce_fn(outputs, labels)


def _as_logits(o):
    if isinstance(o, tuple):
        return o[0]
    return o


def cal_kl_loss(outputs1, outputs2, kl_fn):
    """
    KL between paired view logits, averaged over all heads as in Safe-Net.
    """
    if isinstance(outputs1, list):
        loss = 0.
        for o1, o2 in zip(outputs1, outputs2):
            o1 = _as_logits(o1)
            o2 = _as_logits(o2)
            loss = loss + kl_fn(F.log_softmax(o1, dim=1),
                                F.softmax(o2, dim=1))
        return loss / max(len(outputs1), 1)

    o1 = _as_logits(outputs1)
    o2 = _as_logits(outputs2)
    return kl_fn(F.log_softmax(o1, dim=1), F.softmax(o2, dim=1))


def cal_triplet_loss(feats1, feats2, labels, triplet_fn):
    """Reference cross-view triplet loss for one or more feature heads."""
    if triplet_fn is None:
        return torch.tensor(0., device=labels.device)
    if not isinstance(feats1, list):
        feats1 = [feats1]
        feats2 = [feats2]

    total = 0.
    n = 0
    for f1, f2 in zip(feats1, feats2):
        feats_cat = torch.cat([f1, f2], dim=0)
        labs_cat = torch.cat([labels, labels], dim=0)
        total = total + triplet_fn(feats_cat, labs_cat)
        n += 1
    return total / max(n, 1)


def cal_contrastive_loss(emb1, emb2, temperature=0.1):
    """Symmetric InfoNCE between paired embeddings emb1/emb2."""
    if emb1 is None or emb2 is None:
        if emb1 is None and emb2 is None:
            return torch.tensor(0.)
        device = emb1.device if emb1 is not None else emb2.device
        return torch.tensor(0., device=device)
    e1 = F.normalize(emb1, dim=1)
    e2 = F.normalize(emb2, dim=1)
    logits = e1 @ e2.t() / max(temperature, 1e-6)
    labels = torch.arange(e1.size(0), device=e1.device)
    loss = 0.5 * (F.cross_entropy(logits, labels)
                  + F.cross_entropy(logits.t(), labels))
    return loss


# Triplet loss

class TripletLoss(nn.Module):
    """
    SAFE-Net cross-view batch-hard triplet loss.

    Inputs are concatenated as [view_1 batch, view_2 batch].  For each anchor,
    the hardest positive and negative are mined only from the opposite view,
    matching the reference implementation.
    """
    def __init__(self, margin=0.3, hard_factor=0.0):
        super().__init__()
        self.margin = margin
        self.hard_factor = hard_factor
        self.ranking = nn.MarginRankingLoss(margin=margin)

    @staticmethod
    def _normalize(x, axis=-1):
        norm = torch.norm(x, 2, axis, keepdim=True).expand_as(x)
        return x / (norm + 1e-6)

    @staticmethod
    def _pairwise_distance(x):
        m = x.size(0)
        xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, m)
        dist = xx + xx.t() - 2 * torch.matmul(x, x.t())
        return dist.clamp(min=1e-6).sqrt()

    def forward(self, feats, labels):
        feats = self._normalize(feats, axis=-1)
        n = feats.size(0)
        half = n // 2
        if half == 0 or n % 2 != 0:
            raise ValueError('TripletLoss expects concatenated equal-size views.')

        dist = self._pairwise_distance(feats)
        mask = labels.expand(n, n).eq(labels.expand(n, n).t())

        d_pos, d_neg = [], []
        for i in range(n):
            view_slice = slice(half, n) if i < half else slice(0, half)
            pos = dist[i][view_slice][mask[i][view_slice]]
            neg = dist[i][view_slice][~mask[i][view_slice]]
            if pos.numel() == 0 or neg.numel() == 0:
                continue
            d_pos.append(pos.max().unsqueeze(0))
            d_neg.append(neg.min().unsqueeze(0))

        if not d_pos:
            return feats.new_tensor(0.)

        d_pos = torch.cat(d_pos) * (1.0 + self.hard_factor)
        d_neg = torch.cat(d_neg) * (1.0 - self.hard_factor)
        target = torch.ones_like(d_neg)
        return self.ranking(d_neg, d_pos, target)
