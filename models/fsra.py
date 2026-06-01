"""
FSRA – Feature Segmentation and Region Alignment  (TCSVT 2022)
----------------------------------------------------------------
ViT-S backbone + heatmap-guided feature segmentation. Segments the patch
tokens into K=`block` groups by per-patch feature-mean heatmap (NOT by
[CLS]→patch attention), then mean-pools each group and feeds it to a
per-region classifier.

Faithful adaptation of `build_transformer.get_heartmap_pool` from
RefPaperMethod/FSRA-master/models/FSRA/make_model.py. The previous
attention-based implementation in this file was a paraphrase; switched
to the official feature-mean heatmap to match the reference exactly.

Reference:
  Dmmm1997 et al., "A Transformer-Based Feature Segmentation and Region
  Alignment Method For UAV-View Geo-Localization", IEEE TCSVT 2022.
  Code: https://github.com/Dmmm1997/FSRA  (also in RefPaperMethod/FSRA-master/)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.vit import vit_small_patch16
from .backbones.base_block import ClassBlock


class FSRA(nn.Module):
    """
    ViT-S backbone with heatmap-guided feature segmentation.

    block : number of region groups (default 3 = official `train_test_local.sh`).
    """
    def __init__(self, num_classes, block=3, imgsize=256,
                 return_f=False, drop_path_rate=0.1, pretrained_path=None):
        super().__init__()
        self.block    = block
        self.return_f = return_f

        # ViT backbone — no need for attention maps any more.
        self.transformer = vit_small_patch16(
            img_size=(imgsize, imgsize), stride_size=16,
            drop_path_rate=drop_path_rate)
        if pretrained_path:
            self.transformer.load_param(pretrained_path)

        feat_dim = 768

        # global (CLS) classifier
        self.global_classifier = ClassBlock(feat_dim, num_classes, droprate=0.5,
                                            return_f=return_f)
        # per-region classifiers
        for i in range(block):
            setattr(self, f'part_classifier{i+1}',
                    ClassBlock(feat_dim, num_classes, droprate=0.5,
                               return_f=return_f))

    def _heatmap_partition(self, patch_features):
        """
        Official FSRA `get_heartmap_pool` (RefPaperMethod/FSRA-master/.../make_model.py):
          1. heatmap = mean over feature channels for each patch token.
          2. sort patches by heatmap (descending).
          3. split into `block` near-equal groups (last group gets the remainder).
          4. mean-pool each group → one [B, C] vector per group.
        Returns a list of length `block`, each [B, C].
        """
        B, N, C = patch_features.shape
        heatmap = patch_features.mean(dim=-1)              # [B, N]
        order   = heatmap.argsort(dim=-1, descending=True)  # [B, N]
        # gather patches in saliency-descending order
        idx_exp = order.unsqueeze(-1).expand(-1, -1, C)
        x_sort  = patch_features.gather(1, idx_exp)        # [B, N, C]

        # split exactly like the official impl
        split_each = N / self.block
        split_list = [int(split_each) for _ in range(self.block - 1)]
        split_list.append(N - sum(split_list))             # remainder to last group
        split_x = x_sort.split(split_list, dim=1)
        return [s.mean(dim=1) for s in split_x]            # list of [B, C]

    def _forward_single(self, x):
        feats, _ = self.transformer(x)                     # [B, N+1, 768]
        global_feat    = feats[:, 0]                       # CLS token
        patch_features = feats[:, 1:]                      # [B, N, 768]

        global_out = self.global_classifier(global_feat)
        if self.block == 1:
            return global_out

        parts    = self._heatmap_partition(patch_features) # list of [B, C]
        part_out = [getattr(self, f'part_classifier{i+1}')(p)
                    for i, p in enumerate(parts)]

        # Training : list of `block+1` logits (or (logit, feat) tuples if return_f).
        # Eval     : ClassBlock returns bottleneck feats → stack to [B, 512, block+1].
        if self.training:
            return part_out + [global_out]
        return torch.stack(part_out + [global_out], dim=2)

    def forward(self, x1, x2):
        y1 = self._forward_single(x1) if x1 is not None else None
        y2 = self._forward_single(x2) if x2 is not None else None
        return y1, y2
