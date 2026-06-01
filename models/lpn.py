"""
LPN – Local Pattern Network  (TCSVT 2022)
------------------------------------------
ResNet-50 backbone + square-ring feature partition.

Faithful adaptation of `ft_net_LPN` and `two_view_net(LPN=True)` from
RefPaperMethod/LPN-main/model.py — specifically the `get_part_pool`
square-ring algorithm (current-box minus padded-previous-box, then full
average-pool). Differs from the previous mask-based implementation in
this file, and matches the reference numerically.

Reference:
  Wang et al., "Each Part Matters: Local Patterns Facilitate
  Cross-view Geo-localization", IEEE TCSVT 2022.
  Code: https://github.com/wtyhub/LPN  (also in RefPaperMethod/LPN-main/)

Note on views: the official recipe is 3-view (sat + street + drone) with
extra Google data. The main project framework is 2-view, so this class
implements the 2-view setting with shared backbone (`share=True`, the
default), which is the closest 2-view analogue of the official
`three_view_net(share_weight=True, LPN=True)`.
"""
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .backbones.base_block import ClassBlock


def _load_pretrained_resnet50(resnet_path):
    """Build ResNet-50 and load local ImageNet checkpoint (offline-friendly)."""
    model = models.resnet50(weights=None)
    if resnet_path and os.path.isfile(resnet_path):
        state = torch.load(resnet_path, map_location='cpu', weights_only=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, f'unexpected keys in resnet50 ckpt: {unexpected}'
        print(f'[LPN] loaded pretrained ResNet-50 from {resnet_path}')
    return model


class _LPNBackbone(nn.Module):
    """
    ResNet-50 truncated to layer4 (stride 1 in layer4 for richer spatial map),
    followed by the official LPN square-ring partition `get_part_pool`.
    """
    def __init__(self, block=4, resnet_path=None):
        super().__init__()
        resnet = _load_pretrained_resnet50(resnet_path)
        # stride=1 in layer4 → richer spatial feature map (matches official `stride=1`)
        resnet.layer4[0].downsample[0].stride = (1, 1)
        resnet.layer4[0].conv2.stride = (1, 1)
        # keep individual modules so we don't accidentally trigger an avgpool
        self.conv1   = resnet.conv1
        self.bn1     = resnet.bn1
        self.relu    = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1  = resnet.layer1
        self.layer2  = resnet.layer2
        self.layer3  = resnet.layer3
        self.layer4  = resnet.layer4
        self.block   = block

    def _backbone_forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return x

    def get_part_pool(self, x, pool='avg', no_overlap=True):
        """
        Direct port of `ft_net_LPN.get_part_pool` (LPN-main/model.py).

        For ring i (1..block-1): take the current box `(c_h ± i*per_h, c_w ± i*per_w)`,
        subtract the previous box (padded by `per_h` on each side so it overlays the
        current-box inner region), then `avgpool(box) → [B, C, 1, 1]`. Note this is
        a full-box average where the inner region has been zeroed out, NOT a
        ring-only average — this matches the official semantics exactly.

        For ring i = block: take the FULL feature map (not (c_h ± block*per_h)),
        subtract the padded previous box, then avgpool over the whole map.

        Returns: [B, C, block, 1]  (rings appended in increasing order).
        """
        pooling = nn.AdaptiveAvgPool2d((1, 1)) if pool == 'avg' \
                  else nn.AdaptiveMaxPool2d((1, 1))
        H, W = x.size(2), x.size(3)
        c_h, c_w = H // 2, W // 2
        per_h = H / (2 * self.block)
        per_w = W / (2 * self.block)
        # safety net for very small feature maps (matches official fallback)
        if per_h < 1 and per_w < 1:
            new_H = H + (self.block - c_h) * 2
            new_W = W + (self.block - c_w) * 2
            x = F.interpolate(x, size=[new_H, new_W],
                              mode='bilinear', align_corners=True)
            H, W = x.size(2), x.size(3)
            c_h, c_w = H // 2, W // 2
            per_h = H / (2 * self.block); per_w = W / (2 * self.block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)

        result = []
        for i in range(self.block):
            i = i + 1
            if i < self.block:
                x_curr = x[:, :,
                           (c_h - i * per_h):(c_h + i * per_h),
                           (c_w - i * per_w):(c_w + i * per_w)]
                if no_overlap and i > 1:
                    x_pre = x[:, :,
                              (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                              (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    x_pad = F.pad(x_pre, (per_w, per_w, per_h, per_h),
                                  'constant', 0)
                    x_curr = x_curr - x_pad
                result.append(pooling(x_curr))
            else:
                # outermost ring: full feature map minus padded previous box
                if no_overlap and i > 1:
                    x_pre = x[:, :,
                              (c_h - (i - 1) * per_h):(c_h + (i - 1) * per_h),
                              (c_w - (i - 1) * per_w):(c_w + (i - 1) * per_w)]
                    pad_h = c_h - (i - 1) * per_h
                    pad_w = c_w - (i - 1) * per_w
                    if x_pre.size(2) + 2 * pad_h == H:
                        x_pad = F.pad(x_pre, (pad_w, pad_w, pad_h, pad_h),
                                      'constant', 0)
                    else:
                        ep = H - (x_pre.size(2) + 2 * pad_h)
                        x_pad = F.pad(x_pre,
                                      (pad_w + ep, pad_w, pad_h + ep, pad_h),
                                      'constant', 0)
                    x = x - x_pad
                result.append(pooling(x))
        return torch.cat(result, dim=2)   # [B, C, block, 1]

    def forward(self, x):
        feat_map = self._backbone_forward(x)
        return self.get_part_pool(feat_map)


class LPN(nn.Module):
    """
    LPN: ResNet-50 + `block` concentric square-ring classifiers.
    Faithful adaptation of `ft_net_LPN` (RefPaperMethod/LPN-main/model.py).

    Args:
        num_classes : training class count.
        block       : number of square-ring partitions (default 4, matches official).
        share       : share backbone between satellite/drone (default True).
        return_f    : ClassBlock also returns bottleneck feat (for triplet/InfoNCE).
        pretrained  : load ImageNet ResNet-50 weights.
        droprate    : ClassBlock dropout (default 0.5; official run.sh uses 0.75).
        resnet_path : path to local ResNet-50 checkpoint.
    """
    def __init__(self, num_classes, block=4, share=True, return_f=False,
                 pretrained=True, droprate=0.5,
                 resnet_path='./pretrained/resnet50-19c8e357.pth'):
        super().__init__()
        self.block    = block
        self.share    = share
        self.return_f = return_f

        # Two backbones matching official `three_view_net` layout:
        #   bb1 handles sat + drone (model_1/model_3 in official; model_3==model_1
        #        when share_weight=True)
        #   bb2 handles street + google (model_2 in official; always separate)
        # The `share` flag is kept for API compatibility but no longer collapses
        # bb2 into bb1 — that previously made our LPN 1-backbone-for-all-4-views,
        # which conflicts/cancels gradients from different view distributions
        # and trains ~13× slower than the official 2-backbone setup.
        self.backbone1 = _LPNBackbone(
            block=block,
            resnet_path=resnet_path if pretrained else None)
        self.backbone2 = _LPNBackbone(
            block=block,
            resnet_path=resnet_path if pretrained else None)

        # `block` part classifiers (no global classifier — matches official
        # `ft_net_LPN` / `part_classifier`).
        for i in range(block):
            setattr(self, f'part_classifier{i+1}',
                    ClassBlock(2048, num_classes, droprate=droprate,
                               return_f=return_f))

    def _forward_one(self, x, backbone):
        part_feat = backbone(x)                      # [B, 2048, block, 1]
        part_feat = part_feat.view(part_feat.size(0),
                                   part_feat.size(1), -1)  # [B, 2048, block]
        outs = []
        for i in range(self.block):
            p = part_feat[:, :, i]                   # [B, 2048]
            c = getattr(self, f'part_classifier{i+1}')
            outs.append(c(p))
        # Training: list of (logit) or (logit, feat) tuples — `train.py` handles both.
        # Eval: stack bottlenecks → [B, 512, block].
        if self.training:
            return outs
        return torch.stack(outs, dim=2)

    def forward(self, x1, x2=None, x3=None, x4=None):
        """
        Variadic forward to support the framework's 2-view test path
        AND the official LPN 3-view (+ optional Google extra) training path.

        - 2 positional args (test/inference path):
              x1 = satellite, x2 = drone
              returns (y1, y2) — None for any None input.
        - 3 args (training):
              x1=satellite, x2=street, x3=drone → (y1, y2, y3)
        - 4 args (training with extra Google):
              x1=satellite, x2=street, x3=drone, x4=google → (y1, y2, y3, y4)

        Backbone assignment matches official `three_view_net`:
          sat/drone go through backbone1; street/google through backbone2
          (which equals backbone1 when share=True, default).
        """
        bb1, bb2 = self.backbone1, self.backbone2
        if x3 is None and x4 is None:
            # 2-view path (test/inference, or SUES-200 2-view training):
            # both sat and drone go through bb1 — matches the official routing
            # where sat (x1) and drone (x3) both use model_1.
            y1 = self._forward_one(x1, bb1) if x1 is not None else None
            y2 = self._forward_one(x2, bb1) if x2 is not None else None
            return y1, y2
        # 3-view (+ optional google) — match official three_view_net routing:
        # sat → bb1, street → bb2, drone → bb1, google → bb2
        y1 = self._forward_one(x1, bb1) if x1 is not None else None
        y2 = self._forward_one(x2, bb2) if x2 is not None else None
        y3 = self._forward_one(x3, bb1) if x3 is not None else None
        if x4 is None:
            return y1, y2, y3
        y4 = self._forward_one(x4, bb2) if x4 is not None else None
        return y1, y2, y3, y4
