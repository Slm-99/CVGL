"""
train.py (SAF-AG v2 版本)
在原 train.py 基础上添加：
1. set_epoch 通知
2. SAFAG 专用加权损失
3. 关闭 triplet_loss（safag 默认）
"""
from __future__ import print_function, division

import os
import sys
import time
import yaml
import argparse
import warnings

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.cuda.amp import autocast, GradScaler

warnings.filterwarnings("ignore")

from models         import create_model
from data       import make_dataset
from utils          import (make_optimizer, save_network, copyfiles2checkpoints,
                            cal_loss, cal_kl_loss, cal_triplet_loss,
                            cal_contrastive_loss, TripletLoss)


def get_opt():
    parser = argparse.ArgumentParser(description='Geo-Localization Baseline Training')
    parser.add_argument('--model',   default='lpn', type=str,
                        choices=['lpn','fsra','mccg','camp',
                                 'safe','sample4geo','dwdr'])
    parser.add_argument('--dataset', default='university', type=str,
                        choices=['university','sues200'])
    parser.add_argument('--config',  default='', type=str)
    parser.add_argument('--name',    default='', type=str)
    parser.add_argument('--data_root', default=os.environ.get('UAV_DATA_ROOT', './data'),
                        type=str, help='Root dir for datasets; override with $UAV_DATA_ROOT')
    parser.add_argument('--data_dir', default='{data_root}/University-Release/train', type=str)
    parser.add_argument('--pretrained_path', default='./pretrained/vit_small_p16_224-15ec54c9.pth', type=str)
    parser.add_argument('--seed', default=42, type=int,
                        help='Random seed for python/numpy/torch/cuda/dataloader workers')
    parser.add_argument('--gpu_ids',    default='0', type=str)
    parser.add_argument('--num_worker', default=4, type=int)
    parser.add_argument('--h',          default=256, type=int)
    parser.add_argument('--w',          default=256, type=int)
    parser.add_argument('--batchsize',  default=8, type=int)
    parser.add_argument('--pad',        default=0, type=int)
    parser.add_argument('--erasing_p',  default=0.0, type=float)
    parser.add_argument('--color_jitter', action='store_true')
    parser.add_argument('--DA',         action='store_true')
    parser.add_argument('--sample_num', default=1, type=int)
    parser.add_argument('--block',      default=4, type=int)
    parser.add_argument('--share',      action='store_true', default=True)
    parser.add_argument('--crop_ratio', default=0.25, type=float)
    parser.add_argument('--n_ctrl',     default=3, type=int)
    parser.add_argument('--keep_ratios', default=None, nargs='+', type=float)
    parser.add_argument('--num_epochs', default=120, type=int)
    parser.add_argument('--lr',         default=0.01, type=float)
    parser.add_argument('--steps',      default=[70,110], nargs='+', type=int)
    parser.add_argument('--warm_epoch', default=5, type=int)
    parser.add_argument('--triplet_loss', default=0.0, type=float)
    parser.add_argument('--kl_loss',    action='store_true', default=False)
    parser.add_argument('--autocast',   action='store_true', default=True)
    parser.add_argument('--fp16',       action='store_true', default=False)
    parser.add_argument('--views',      default=2, type=int)
    parser.add_argument('--grad_clip',  default=5.0, type=float)
    # SAF-AG 专用
    parser.add_argument('--warm_stn_epoch', default=10, type=int,
                        help='(safag) 前N epoch STN不参与ViT梯度')
    parser.add_argument('--ms_scales',  default=[1,2,4], nargs='+', type=int)
    opt = parser.parse_args()

    if opt.config:
        with open(opt.config) as f:
            cfg = yaml.safe_load(f)
        # CLI flags take precedence over config values
        cli_keys = {a[2:].split('=')[0] for a in sys.argv[1:] if a.startswith('--')}
        for k, v in cfg.items():
            if k in cli_keys:
                continue
            setattr(opt, k, v)

    if not opt.name:
        opt.name = f'{opt.model}_{opt.dataset}_seed{opt.seed}'

    for k, v in [('grad_clip', 5.0), ('autocast', True),
                 ('warm_stn_epoch', 10), ('ms_scales', [1,2,4])]:
        if not hasattr(opt, k):
            setattr(opt, k, v)

    _resolve_paths(opt)
    return opt


def _resolve_paths(opt):
    """Expand ${VAR} and {data_root}/... placeholders on every string field."""
    data_root = getattr(opt, 'data_root', os.environ.get('UAV_DATA_ROOT', './data'))
    opt.data_root = data_root
    for k, v in list(vars(opt).items()):
        if isinstance(v, str):
            new = os.path.expandvars(v).replace('{data_root}', data_root)
            setattr(opt, k, new)


def seed_everything(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _worker_init_fn(worker_id):
    import numpy as np, random
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def _safag_loss(outputs, labels, criterion):
    """
    SAF-AG 加权损失：
    outputs[0]   = 主全局头（权重1.0）
    outputs[1:3] = STN头、原始CLS头（权重0.5）
    outputs[3:]  = 环形头（权重0.5/block）
    """
    if not isinstance(outputs, list):
        return criterion(outputs, labels)

    # 主头
    loss = criterion(outputs[0], labels)
    # 辅助头（等权重0.5）
    for o in outputs[1:]:
        loss = loss + 0.5 * criterion(o, labels)
    # 归一化到与单头可比的量级
    loss = loss / (1.0 + 0.5 * (len(outputs) - 1))
    return loss


def _camp_step(opt, model, inputs, inputs_drone, loss_fns, scaler, optimizer,
               scheduler, use_amp):
    """
    One CAMP training step — **verbatim** port of CAMP-main
    ``sample4geo/trainer.py::train`` per-batch logic with default config
    (``only_fine=True``, ``if_use_multiply_1=True``,
    ``if_learn_ECE_weights=True``). See ``ADAPTING.md §0``.

    Args:
        opt              : framework opts (used for clip_grad / scheduler).
        model            : ``models.camp.CAMP`` wrapper.
        inputs/inputs_drone : satellite / drone batch (both on cuda).
        loss_fns         : dict {'infoNCE', 'blocks_infoNCE', 'blocks_mse'}.
        scaler           : torch.cuda.amp.GradScaler (or None when use_amp=False).
        optimizer        : AdamW.
        scheduler        : per-step cosine + warmup (rebuilt in train_model).

    Returns:
        (loss_item_unscaled, sat_acc_running, drone_acc_running) where sat/drone
        accs are placeholders (CAMP doesn't train classifier heads in the loss
        path — it ignores ``cls`` output even when ``return_f=True``); we leave
        accuracy reporting to ``loss_item`` only.
    """
    from torch.cuda.amp import autocast

    optimizer.zero_grad(set_to_none=True)

    if use_amp:
        ctx = autocast()
    else:
        # null context manager
        from contextlib import nullcontext
        ctx = nullcontext()

    _model = model.module if isinstance(model, nn.DataParallel) else model

    with ctx:
        # forward
        output1, output2 = model(inputs, inputs_drone)
        # CAMP-main: features1 = gap_feature, features_fine_1 = part_features
        # (indices -2 / -1 cover both ``return_f=False`` 2-tuple and
        # ``return_f=True`` 4-tuple)
        features1, features2 = output1[-2], output2[-2]
        features_fine_1, features_fine_2 = output1[-1], output2[-1]

        logit_scale = _model.logit_scale.exp()
        logit_scale_blocks = _model.logit_scale_blocks.exp()
        weights = _model.block_weights
        ece = _model.ece_weight_D_fine_D_fine

        # CAMP-main composite loss (``only_fine=True``, ``if_use_multiply_1=True``):
        #   lossall = weight_D_S * loss_DS
        #           + 0 * loss_DD + 0 * loss_SS
        #           + weight_D_fine_S_fine * loss_D_fine_S_fine
        #           + 0.5 * ECE_weight_D_fine_D_fine     * loss_D_fine_D_fine
        #           + 0.5 * (1/ECE_weight_D_fine_D_fine) * loss_S_fine_S_fine
        # with ``weight_D_S=1.0`` and ``weight_D_fine_S_fine=0.0`` per the default
        # config; we hard-code them since they're not in the framework yaml schema.
        loss_DS = loss_fns['infoNCE'](features1, features2, logit_scale)
        loss_D_fine_D_fine = loss_fns['blocks_infoNCE'](
            features_fine_1, features_fine_1, logit_scale_blocks,
            weights, opt.camp_blocks_for_PPB)
        loss_S_fine_S_fine = loss_fns['blocks_infoNCE'](
            features_fine_2, features_fine_2, logit_scale_blocks,
            weights, opt.camp_blocks_for_PPB)
        # loss_D_fine_S_fine via blocks_mse — kept for completeness; weight=0
        # in CAMP-main's default `weight_D_fine_S_fine=0.0`.
        if opt.camp_weight_D_fine_S_fine > 0:
            loss_D_fine_S_fine = loss_fns['blocks_mse'](
                features_fine_1, features_fine_2, logit_scale_blocks,
                weights, opt.camp_blocks_for_PPB)
        else:
            loss_D_fine_S_fine = torch.tensor(0., device=inputs.device)

        lossall = (
            opt.camp_weight_D_S * loss_DS
            + opt.camp_weight_D_fine_S_fine * loss_D_fine_S_fine
            + 0.5 * ece * loss_D_fine_D_fine
            + 0.5 * (1.0 / ece) * loss_S_fine_S_fine
        )

    if not torch.isfinite(lossall):
        optimizer.zero_grad()
        return lossall.detach().item()

    if use_amp:
        scaler.scale(lossall).backward()
        # CAMP-main uses ``clip_grad_value_`` (not norm) with default 100.
        if opt.grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_value_(model.parameters(), opt.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        lossall.backward()
        if opt.grad_clip > 0:
            nn.utils.clip_grad_value_(model.parameters(), opt.grad_clip)
        optimizer.step()

    # CAMP-main calls ``scheduler.step()`` every batch (cosine schedule).
    scheduler.step()

    return float(lossall.detach().item())


def _sample4geo_step(opt, model, inputs, inputs_drone, loss_fn, scaler,
                     optimizer, scheduler, use_amp):
    """
    One Sample4Geo training step — **verbatim** port of
    RefPaperMethod/Sample4Geo-main/sample4geo/trainer.py::train per-batch
    logic. See ADAPTING.md §0.

    Sample4Geo-main, per step:
        with autocast():
            features1, features2 = model(query, reference)
            loss = InfoNCE(features1, features2, model.logit_scale.exp())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_value_(model.parameters(), clip_grad=100.)
        scaler.step(optimizer); scaler.update()
        scheduler.step()                # per-batch cosine
    The official InfoNCE uses a label-smoothed CE (label_smoothing=0.1); we
    pass that CE in via ``loss_fn``.
    """
    from torch.cuda.amp import autocast

    optimizer.zero_grad(set_to_none=True)

    if use_amp:
        ctx = autocast()
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    _model = model.module if isinstance(model, nn.DataParallel) else model

    with ctx:
        features1, features2 = model(inputs, inputs_drone)
        loss = loss_fn(features1, features2, _model.logit_scale.exp())

    if not torch.isfinite(loss):
        optimizer.zero_grad()
        return float(loss.detach().item())

    if use_amp:
        scaler.scale(loss).backward()
        if opt.grad_clip > 0:
            scaler.unscale_(optimizer)
            # Sample4Geo-main: clip_grad_value_(_, 100) — effectively off.
            nn.utils.clip_grad_value_(model.parameters(), opt.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if opt.grad_clip > 0:
            nn.utils.clip_grad_value_(model.parameters(), opt.grad_clip)
        optimizer.step()

    scheduler.step()
    return float(loss.detach().item())


def _lpn_part_sum_loss(outputs, labels, criterion):
    """
    LPN per-view loss: SUM CE over all part heads (no /len).

    Mirrors RefPaperMethod/LPN-main `one_LPN_output(outputs, labels, criterion, block)`:
        loss = Σ_p criterion(outputs[p], labels)
    The default cal_loss() averages over heads (loss/len), which would shrink
    LPN's effective per-step gradient by 1/block; this helper restores the
    official sum semantics.
    """
    if isinstance(outputs, list):
        loss = 0.
        for o in outputs:
            if isinstance(o, tuple):
                o = o[0]
            loss = loss + criterion(o, labels)
        return loss
    if isinstance(outputs, tuple):
        return criterion(outputs[0], labels)
    return criterion(outputs, labels)


def train_model(model, opt, optimizer, scheduler, dataloaders, dataset_sizes):
    use_gpu    = opt.use_gpu
    num_epochs = opt.num_epochs
    use_amp    = getattr(opt, 'autocast', True)
    grad_clip  = getattr(opt, 'grad_clip', 5.0)
    is_safag      = opt.model.lower() == 'safag'
    is_lpn        = opt.model.lower() == 'lpn'
    is_camp       = opt.model.lower() == 'camp'
    is_sample4geo = opt.model.lower() == 'sample4geo'

    scaler = GradScaler(enabled=use_amp)

    criterion       = nn.CrossEntropyLoss()
    loss_kl_fn      = nn.KLDivLoss(reduction='batchmean')
    triplet_loss_fn = TripletLoss(margin=opt.triplet_loss) \
                      if opt.triplet_loss > 0 else None

    since     = time.time()
    warm_up   = 0.1
    warm_iter = round(dataset_sizes['satellite'] / opt.batchsize) * opt.warm_epoch

    # ── Sample4Geo: rebuild the placeholder scheduler with cosine + 10 % warmup
    #    (Sample4Geo-main/train_university.py:266-269), label-smoothed CE in InfoNCE.
    if is_sample4geo:
        from transformers import get_cosine_schedule_with_warmup
        steps_per_epoch = max(round(dataset_sizes['satellite'] / opt.batchsize), 1)
        total_steps     = steps_per_epoch * num_epochs
        warmup_steps    = max(int(round(total_steps * 0.1)), 1)
        print(f'[Sample4Geo scheduler] cosine: total_steps={total_steps} '
              f'warmup_steps={warmup_steps} (10%)')
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_training_steps=total_steps,
            num_warmup_steps=warmup_steps,
        )
        from models.sample4geo_pkg.loss import InfoNCE as _S4G_InfoNCE
        s4g_ce = nn.CrossEntropyLoss(label_smoothing=0.1).cuda() if use_gpu \
                 else nn.CrossEntropyLoss(label_smoothing=0.1)
        s4g_loss_fn = _S4G_InfoNCE(s4g_ce, device='cuda' if use_gpu else 'cpu')

    # ── CAMP: rebuild the placeholder scheduler with CAMP-main's cosine + 10% warmup
    if is_camp:
        from transformers import get_cosine_schedule_with_warmup
        steps_per_epoch = max(round(dataset_sizes['satellite'] / opt.batchsize), 1)
        total_steps     = steps_per_epoch * num_epochs
        warmup_steps    = max(int(round(total_steps * 0.1)), 1)
        print(f'[CAMP scheduler] cosine: total_steps={total_steps} '
              f'warmup_steps={warmup_steps} (10%)')
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_training_steps=total_steps,
            num_warmup_steps=warmup_steps,
        )
        # Verbatim CAMP-main label-smoothing CE used inside InfoNCE/blocks-InfoNCE
        camp_ce = nn.CrossEntropyLoss(label_smoothing=0.1).cuda() if use_gpu \
                  else nn.CrossEntropyLoss(label_smoothing=0.1)
        from models.camp_pkg.loss.loss import InfoNCE as _CampInfoNCE
        from models.camp_pkg.loss.blocks_infoNCE import blocks_InfoNCE as _CampBlocksInfoNCE
        from models.camp_pkg.loss.blocks_mse    import blocks_mse    as _CampBlocksMSE
        camp_loss_fns = {
            'infoNCE'       : _CampInfoNCE(camp_ce, device='cuda' if use_gpu else 'cpu'),
            'blocks_infoNCE': _CampBlocksInfoNCE(camp_ce, device='cuda' if use_gpu else 'cpu'),
            'blocks_mse'    : _CampBlocksMSE(device='cuda' if use_gpu else 'cpu'),
        }
        # Defaults for CAMP-main composite loss (paper / train_university.py).
        for k, default in [('camp_blocks_for_PPB', 3),
                           ('camp_weight_D_S', 1.0),
                           ('camp_weight_D_fine_S_fine', 0.0)]:
            if not hasattr(opt, k):
                setattr(opt, k, default)

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)
        model.train(True)

        # ── 通知模型当前 epoch（SAF-AG 用于控制 STN warm-up）────────────
        _model = model.module if isinstance(model, nn.DataParallel) else model
        if hasattr(_model, 'set_epoch'):
            _model.set_epoch(epoch)

        running = dict(loss=0., cls=0., corr1=0., corr2=0.)

        for data, data2, data3 in dataloaders:
            inputs,  labels  = data
            inputs2, labels2 = data2
            inputs3, labels3 = data3

            bsz = inputs.size(0)
            if bsz < opt.batchsize:
                continue

            if use_gpu:
                inputs  = inputs.cuda()
                inputs3 = inputs3.cuda()
                labels  = labels.cuda()
                labels3 = labels3.cuda()

            # ── CAMP: bypass framework's CE / KL / triplet / contrastive
            #         path and run CAMP-main's verbatim composite step.
            if is_camp:
                loss_val = _camp_step(opt, model, inputs, inputs3,
                                      camp_loss_fns, scaler, optimizer,
                                      scheduler, use_amp)
                running['loss'] += loss_val * bsz
                # CAMP has no classifier-CE → leave 'cls', 'corr1', 'corr2' at 0;
                # train-log accuracy columns will read 0.0000 for CAMP.
                continue

            # ── Sample4Geo: bypass framework path and run InfoNCE verbatim step.
            if is_sample4geo:
                loss_val = _sample4geo_step(opt, model, inputs, inputs3,
                                            s4g_loss_fn, scaler, optimizer,
                                            scheduler, use_amp)
                running['loss'] += loss_val * bsz
                # Sample4Geo has no classifier-CE → 'cls', 'corr1', 'corr2' stay 0.
                continue

            optimizer.zero_grad()

            with autocast(enabled=use_amp):
                outputs1_raw, outputs2_raw = model(inputs, inputs3)

                # CAMP returns (logits, attr_embedding: Tensor)
                # SafeNet (return_f=True) returns (cls_list, feat_list): both lists
                # → only the Tensor-second-element case is a CAMP tuple
                attr_emb1 = attr_emb2 = None
                if isinstance(outputs1_raw, tuple) and torch.is_tensor(outputs1_raw[1]):
                    outputs1, attr_emb1 = outputs1_raw
                    outputs2, attr_emb2 = outputs2_raw
                elif isinstance(outputs1_raw, tuple):
                    # SafeNet-style: (cls_list, feat_list) → rezip into list of (logit, feat)
                    cls1, feat1 = outputs1_raw
                    cls2, feat2 = outputs2_raw
                    outputs1 = [(c, f) for c, f in zip(cls1, feat1)]
                    outputs2 = [(c, f) for c, f in zip(cls2, feat2)]
                else:
                    outputs1, outputs2 = outputs1_raw, outputs2_raw

                # triplet（SAF-AG 默认 triplet_loss=0）
                f_triplet = torch.tensor(0., device=inputs.device)
                if opt.triplet_loss > 0 and isinstance(outputs1, list):
                    if isinstance(outputs1[0], tuple):
                        feats1  = [o[1] for o in outputs1]
                        feats2  = [o[1] for o in outputs2]
                        logits1 = [o[0] for o in outputs1]
                        logits2 = [o[0] for o in outputs2]
                        f_triplet = cal_triplet_loss(feats1, feats2, labels, triplet_loss_fn)
                        outputs1, outputs2 = logits1, logits2

                # ── 分类损失（SAF-AG 加权版 / LPN 求和版 / 默认平均）──
                if is_safag:
                    cls_loss = _safag_loss(outputs1, labels,  criterion) + \
                               _safag_loss(outputs2, labels3, criterion)
                elif is_lpn:
                    cls_loss = _lpn_part_sum_loss(outputs1, labels,  criterion) + \
                               _lpn_part_sum_loss(outputs2, labels3, criterion)
                else:
                    cls_loss = cal_loss(outputs1, labels,  criterion) + \
                               cal_loss(outputs2, labels3, criterion)

                kl_loss   = cal_kl_loss(outputs1, outputs2, loss_kl_fn) \
                            if opt.kl_loss else torch.tensor(0., device=inputs.device)
                cont_loss = torch.tensor(0., device=inputs.device)
                if attr_emb1 is not None and attr_emb2 is not None:
                    cont_loss = cal_contrastive_loss(attr_emb1, attr_emb2)

                loss = cls_loss + kl_loss + f_triplet + cont_loss

                if epoch < opt.warm_epoch:
                    warm_up = min(1.0, warm_up + 0.9 / max(warm_iter, 1))
                    loss    = loss * warm_up

            # NaN guard
            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue

            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            running['loss'] += loss.item() * bsz
            running['cls']  += cls_loss.item() * bsz

            # 准确率统计（用主头或第一个输出）
            def get_preds(outs):
                if isinstance(outs, list):
                    o = outs[0][0] if isinstance(outs[0], tuple) else outs[0]
                else:
                    o = outs
                return torch.max(o, 1)[1]

            corr1 = float((get_preds(outputs1) == labels.data).sum())
            corr2 = float((get_preds(outputs2) == labels3.data).sum())
            running['corr1'] += corr1
            running['corr2'] += corr2

        N = dataset_sizes['satellite']
        # LR display: use last param group (head LR for SGD-2-group; only group for CAMP/Sample4Geo).
        _lr_disp = optimizer.param_groups[-1]['lr']
        if is_camp or is_sample4geo:
            # No classifier CE / accuracy in CAMP / Sample4Geo — only loss matters.
            print(f'  Loss:{running["loss"]/N:.4f}  LR:{_lr_disp:.6f}')
        else:
            print(f'  Loss:{running["loss"]/N:.4f}  '
                  f'ClsLoss:{running["cls"]/N:.4f}  '
                  f'SatAcc:{running["corr1"]/N:.4f}  '
                  f'DroneAcc:{running["corr2"]/N:.4f}  '
                  f'LR:{_lr_disp:.6f}')

        # CAMP / Sample4Geo scheduler is per-batch (cosine); other models step per-epoch.
        if not (is_camp or is_sample4geo):
            scheduler.step()

        if epoch % 10 == 9 and epoch >= num_epochs - 10:
            save_network(model, opt.name, epoch)

    # always save last epoch (covers short/smoke runs)
    save_network(model, opt.name, num_epochs - 1)

    elapsed = time.time() - since
    print(f'Training complete in {elapsed//60:.0f}m {elapsed%60:.0f}s')


def train_dwdr(model, opt, optimizer, scheduler, loaders, dataset_sizes):
    """
    DWDR (Swin-B + DWDR) verbatim training loop.

    Mirrors RefPaperMethod/DWDR-main/train_mul_gpu.py::train_model in the
    ``balance + decouple + share + swin`` branch (the one the upstream
    `run_mul_gpu_view.sh` swin-b block selects). Per step:

      1. Pull two paired batches from the SatData / DroneData loaders:
           (inputs, inputs_d, labels)   from sat_pair    → 8 sat + 8 paired drone
           (inputs3, inputs3_s, labels3) from drone_pair → 8 drone + 8 paired sat
         (Independent class shuffles per branch.)
      2. Four forwards through the single shared swin-b backbone:
           outs_c, outs_f          = model.inner(inputs)      ← sat
           outs_d_c, outs_d_f      = model.inner(inputs_d)    ← paired drone
           outd_c, outs3_f         = model.inner(inputs3)     ← drone
           outs3_s_c, outs3_s_f    = model.inner(inputs3_s)   ← paired sat
      3. CE: ``(CE(sat) + CE(paired_drone) + CE(drone) + CE(paired_sat)) / 2``
         — the upstream averages CE-pairs, then averages the two pair groups.
      4. decouple_loss:
           deloss1 = decouple_loss(sat_feat,        paired_drone_feat)
           deloss2 = decouple_loss(paired_sat_feat, drone_feat)
           deloss  = (deloss1 + deloss2) / 2
      5. ``loss = g * insloss + (1 - g) * deloss``  (g = 0.9 in swin-b config).
      6. autocast + GradScaler + optional clip_grad_norm + optimizer.step
         + scheduler.step is **per-epoch** (StepLR(80, 0.1)).

    ``loaders`` is a DICT (from ``make_dataset_dwdr``):
        ``{'sat_pair': DataLoader, 'drone_pair': DataLoader}``.
    """
    from models.dwdr_pkg.model import decouple_loss as _decouple_loss

    use_gpu    = opt.use_gpu
    num_epochs = opt.num_epochs
    use_amp    = getattr(opt, 'autocast', True)
    grad_clip  = getattr(opt, 'grad_clip', 0)
    # DWDR-main swin-b config defaults, all overridable from yaml.
    g          = float(getattr(opt, 'dwdr_g',     0.9))
    lambd      = float(getattr(opt, 'dwdr_lambd', 0.002))
    scale_loss = float(getattr(opt, 'dwdr_scale', 1.0 / 32.0))
    e1         = int  (getattr(opt, 'dwdr_e1',    1))
    e2         = int  (getattr(opt, 'dwdr_e2',    1))

    scaler    = GradScaler(enabled=use_amp)
    criterion = nn.CrossEntropyLoss()
    _model    = model.module if isinstance(model, nn.DataParallel) else model

    print(f'[train_dwdr] g={g} lambd={lambd} scale={scale_loss} e1={e1} e2={e2} '
          f'autocast={use_amp} grad_clip={grad_clip}')

    since           = time.time()
    warm_up         = 0.1
    steps_per_epoch = min(len(loaders['sat_pair']), len(loaders['drone_pair']))
    warm_iter       = steps_per_epoch * opt.warm_epoch

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)
        model.train(True)

        iter_sat   = iter(loaders['sat_pair'])
        iter_drone = iter(loaders['drone_pair'])

        running = {'loss': 0., 'ins': 0., 'dec': 0.,
                   'on': 0., 'off': 0.,
                   'corr_sat': 0., 'corr_drone': 0., 'n': 0}

        for _step in range(steps_per_epoch):
            try:
                inputs,  inputs_d, labels  = next(iter_sat)
                inputs3, inputs3_s, labels3 = next(iter_drone)
            except StopIteration:
                break

            bsz = inputs.size(0)
            if bsz < opt.batchsize:
                continue

            if use_gpu:
                inputs    = inputs.cuda(non_blocking=True)
                inputs_d  = inputs_d.cuda(non_blocking=True)
                inputs3   = inputs3.cuda(non_blocking=True)
                inputs3_s = inputs3_s.cuda(non_blocking=True)
                labels    = labels.cuda(non_blocking=True)
                labels3   = labels3.cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                # Four forwards through the shared backbone (decouple=True →
                # each call returns [logits, bn_feature]). Order matches
                # DWDR-main/train_mul_gpu.py::train_model.
                outs_c,    outs_f    = _model.inner(inputs)
                outs_d_c,  outs_d_f  = _model.inner(inputs_d)
                outd_c,    outs3_f   = _model.inner(inputs3)
                outs3_s_c, outs3_s_f = _model.inner(inputs3_s)

                # CE: balance branch in DWDR-main aggregates CE in pairs then
                # averages the two pair groups.
                ce1 = criterion(outs_c,    labels)
                ced = criterion(outs_d_c,  labels)
                ce3 = criterion(outd_c,    labels3)
                ce3s = criterion(outs3_s_c, labels3)
                loss_sat_pair   = ce1 + ced
                loss_drone_pair = ce3 + ce3s
                insloss = (loss_sat_pair + loss_drone_pair) / 2

                # decouple_loss on both pair groups, average.
                deloss1, on1, off1 = _decouple_loss(
                    outs_f, outs_d_f, scale_loss, lambd, e1, e2)
                deloss2, on2, off2 = _decouple_loss(
                    outs3_s_f, outs3_f, scale_loss, lambd, e1, e2)
                deloss = (deloss1 + deloss2) / 2

                loss = g * insloss + (1.0 - g) * deloss

                # warm-up multiplier (mirrors framework's default ramp)
                if epoch < opt.warm_epoch:
                    warm_up = min(1.0, warm_up + 0.9 / max(warm_iter, 1))
                    loss = loss * warm_up

            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue

            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            # bookkeeping (no .item() inside autocast — already exited)
            running['loss'] += float(loss.detach().item())   * bsz
            running['ins']  += float(insloss.detach().item()) * bsz
            running['dec']  += float(deloss.detach().item()) * bsz
            running['on']   += float(((on1 + on2) / 2).detach().item())   * bsz
            running['off']  += float(((off1 + off2) / 2).detach().item()) * bsz
            running['corr_sat']   += float((outs_c.argmax(1)  == labels).sum())
            running['corr_drone'] += float((outd_c.argmax(1) == labels3).sum())
            running['n'] += bsz

        N = max(running['n'], 1)
        lr_disp = optimizer.param_groups[-1]['lr']
        print(f'  Loss:{running["loss"]/N:.4f}  '
              f'InsLoss:{running["ins"]/N:.4f}  DecLoss:{running["dec"]/N:.4f}  '
              f'OnDiag:{running["on"]/N:.4f}  OffDiag:{running["off"]/N:.4f}  '
              f'SatAcc:{running["corr_sat"]/N:.4f}  '
              f'DroneAcc:{running["corr_drone"]/N:.4f}  '
              f'LR:{lr_disp:.6f}')

        scheduler.step()
        if epoch % 10 == 9 and epoch >= num_epochs - 10:
            save_network(model, opt.name, epoch)

    save_network(model, opt.name, num_epochs - 1)
    elapsed = time.time() - since
    print(f'Training complete in {elapsed//60:.0f}m {elapsed%60:.0f}s')


def train_3view(model, opt, optimizer, scheduler, loaders, dataset_sizes):
    """
    LPN-style 3-view (+ optional Google extra) training.

    Mirrors RefPaperMethod/LPN-main/train.py: 3 or 4 independent ImageFolder
    loaders zipped step-by-step; per-view SUM CE over part heads (via
    `_lpn_part_sum_loss`), summed across views; one optimizer step.
    `loaders` is a DICT keyed by view name (from make_dataset_3view).
    """
    use_gpu    = opt.use_gpu
    num_epochs = opt.num_epochs
    use_amp    = getattr(opt, 'autocast', True)
    grad_clip  = getattr(opt, 'grad_clip', 0)
    extra      = bool(getattr(opt, 'extra_Google', False))

    view_names = ['satellite', 'street', 'drone'] + (['google'] if extra else [])
    print(f'[train_3view] views={view_names}')

    scaler    = GradScaler(enabled=use_amp)
    criterion = nn.CrossEntropyLoss()

    since           = time.time()
    warm_up         = 0.1
    steps_per_epoch = min(len(loaders[v]) for v in view_names)
    warm_iter       = steps_per_epoch * opt.warm_epoch

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)
        model.train(True)

        iters   = {v: iter(loaders[v]) for v in view_names}
        running = {'loss': 0., 'corr': [0.] * len(view_names), 'n': 0}

        for _step in range(steps_per_epoch):
            try:
                batches = [next(iters[v]) for v in view_names]
            except StopIteration:
                break
            inputs_list, labels_list = [], []
            for img, lbl in batches:
                if use_gpu:
                    img = img.cuda(non_blocking=True)
                    lbl = lbl.cuda(non_blocking=True)
                inputs_list.append(img); labels_list.append(lbl)
            if inputs_list[0].size(0) < opt.batchsize:
                continue

            optimizer.zero_grad()
            with autocast(enabled=use_amp):
                outputs = model(*inputs_list)   # tuple of per-view outputs
                cls_loss = 0.
                for out, lbl in zip(outputs, labels_list):
                    cls_loss = cls_loss + _lpn_part_sum_loss(out, lbl, criterion)
                loss = cls_loss
                if epoch < opt.warm_epoch:
                    warm_up = min(1.0, warm_up + 0.9 / max(warm_iter, 1))
                    loss = loss * warm_up

            if not torch.isfinite(loss):
                optimizer.zero_grad(); continue

            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bsz = inputs_list[0].size(0)
            running['loss'] += loss.item() * bsz
            running['n']    += bsz
            for i, (out, lbl) in enumerate(zip(outputs, labels_list)):
                if isinstance(out, list):
                    if isinstance(out[0], tuple):
                        score = sum(torch.softmax(o[0], dim=1) for o in out)
                    else:
                        score = sum(torch.softmax(o,   dim=1) for o in out)
                    preds = score.argmax(dim=1)
                elif isinstance(out, tuple):
                    preds = out[0].argmax(dim=1)
                else:
                    preds = out.argmax(dim=1)
                running['corr'][i] += float((preds == lbl).sum())

        N        = max(running['n'], 1)
        loss_avg = running['loss'] / N
        accs     = [c / N for c in running['corr']]
        lr_disp  = optimizer.param_groups[1]['lr'] \
                   if len(optimizer.param_groups) > 1 \
                   else optimizer.param_groups[0]['lr']
        print(f'  Loss:{loss_avg:.4f}  ' +
              '  '.join(f'{v[:3].title()}Acc:{a:.4f}'
                        for v, a in zip(view_names, accs)) +
              f'  LR:{lr_disp:.6f}')

        scheduler.step()
        if epoch % 10 == 9 and epoch >= num_epochs - 10:
            save_network(model, opt.name, epoch)

    save_network(model, opt.name, num_epochs - 1)
    elapsed = time.time() - since
    print(f'Training complete in {elapsed//60:.0f}m {elapsed%60:.0f}s')


if __name__ == '__main__':
    opt = get_opt()
    print(f'[seed] {opt.seed}')
    seed_everything(opt.seed)

    gpu_ids = [int(i) for i in opt.gpu_ids.split(',') if int(i) >= 0]
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    use_gpu = torch.cuda.is_available()
    opt.use_gpu = use_gpu
    # cudnn.benchmark conflicts with deterministic mode; keep deterministic.
    opt.worker_init_fn = _worker_init_fn

    dataloaders, class_names, dataset_sizes = make_dataset(opt)
    opt.nclasses = len(class_names)
    print(f'Dataset: {opt.dataset} | Classes: {opt.nclasses} | Model: {opt.model}')

    model = create_model(opt)

    optimizer_ft, exp_lr_scheduler = make_optimizer(model, opt)

    if len(gpu_ids) > 1:
        model = nn.DataParallel(model)
    if use_gpu:
        model = model.cuda()

    copyfiles2checkpoints(opt)

    if opt.fp16:
        try:
            from apex import amp
            model, optimizer_ft = amp.initialize(model, optimizer_ft, opt_level='O1')
        except ImportError:
            pass

    if opt.model.lower() == 'dwdr':
        # DWDR has its own twin-loader + 4-forward step; see train_dwdr docstring.
        train_dwdr(model, opt, optimizer_ft, exp_lr_scheduler,
                   dataloaders, dataset_sizes)
    elif int(getattr(opt, 'views', 2)) >= 3:
        train_3view(model, opt, optimizer_ft, exp_lr_scheduler,
                    dataloaders, dataset_sizes)
    else:
        train_model(model, opt, optimizer_ft, exp_lr_scheduler,
                    dataloaders, dataset_sizes)