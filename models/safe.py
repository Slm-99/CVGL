"""
SAFE-Net – Self-Adaptive Feature Extraction Network  (移植版)
=============================================================
严格按照 SAFE 原始源码（model.py + create_model.py）移植，
适配基线项目的共享 ViT-S/16 backbone（models/backbones/vit.py）。

与原版的唯一区别：
  - backbone 改为调用 models.backbones.vit.vit_small_patch16
    （与基线其他模型共用同一实现，权重格式完全兼容）
  - 去掉原 create_model.py 中硬编码的路径逻辑，
    pretrained_path 改为参数传入

原版核心结构完全保留：
  - Safe_Net_model: ViT-S/16 + ClassBlock + Loc_Net（FAM）+ FPM
  - Safe_Net: 两路权重共享包装（satellite/drone 共用同一 Safe_Net_model）
  - FAM (Feature Alignment Module): Loc_Net → affine_grid → grid_sample
  - FPM (Feature Partition Module): 自适应方环分区 → 每环独立 GAP + 分类头

训练输出: list of logits（全局头 + block 个分区头），长度 = block+1
          若 return_f=True，每个元素为 (logit, feat) tuple
推理输出: [B, 512, block+1]  各分区+全局 bottleneck 特征 stack

Reference:
  SAFE-Net: A Self-Adaptive Feature Extraction Method for
  Aerial-view Geo-localization.
  Code: (原始上传的 model.py / create_model.py)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── 初始化函数（与原版完全一致）─────────────────────────────────────────────

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, std=0.001)
        nn.init.constant_(m.bias.data, 0.0)


# ─── ClassBlock（与原版完全一致）─────────────────────────────────────────────

class ClassBlock(nn.Module):
    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True,
                 num_bottleneck=512, linear=True, return_f=False):
        super(ClassBlock, self).__init__()
        self.return_f = return_f
        add_block = []
        if linear:
            add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
            num_bottleneck = input_dim
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        if droprate > 0:
            add_block += [nn.Dropout(p=droprate)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        classifier = nn.Sequential(nn.Linear(num_bottleneck, class_num))
        classifier.apply(weights_init_classifier)

        self.add_block  = add_block
        self.classifier = classifier

    def forward(self, x):
        x = self.add_block(x)
        if self.training:
            if self.return_f:
                return self.classifier(x), x
            return self.classifier(x)
        return x


# ─── Loc_Net（与原版完全一致）────────────────────────────────────────────────

class Loc_Net(nn.Module):
    """从全局特征（768维）预测仿射变换参数 A_theta [B, 2, 3]，用于 FAM。"""
    def __init__(self):
        super(Loc_Net, self).__init__()
        self.fc_loc = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6))
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        return self.fc_loc(x).view(-1, 2, 3)


# ─── Safe_Net_model（核心模型，与原版完全一致）────────────────────────────────

class Safe_Net_model(nn.Module):
    """
    SAFE-Net 单分支模型。
    外层 Safe_Net 对 satellite/drone 两路各调用一次此模块（权重共享）。
    """
    def __init__(self, num_classes, block=4, return_f=False, imgsize=256):
        super(Safe_Net_model, self).__init__()

        self.block       = block
        self.return_f    = return_f
        self.num_classes = num_classes

        # ── ViT-S/16 backbone ────────────────────────────────────────────
        # 使用基线项目共享的 vit_small_patch16，与原版 vit_small_patch16_224_backbone
        # 参数完全对应：embed_dim=768, depth=8, heads=8, mlp_ratio=3, qkv_bias=False
        from models.backbones.vit import vit_small_patch16
        print('using Transformer_type: vit_small_patch16_224_backbone as a backbone')
        self.transformer = vit_small_patch16(
            img_size=(imgsize, imgsize),
            stride_size=16,
            drop_path_rate=0.1,
            drop_rate=0.0,
            attn_drop_rate=0.0)

        # ── 分类器（与原版完全一致）──────────────────────────────────────
        self.global_classifier = ClassBlock(768, num_classes, 0.5,
                                            return_f=return_f)
        for i in range(self.block):
            setattr(self, f'part_classifier{i+1}',
                    ClassBlock(768, num_classes, 0.5, return_f=self.return_f))

        # ── Loc_Net（用于 FAM）───────────────────────────────────────────
        self.loc_net = Loc_Net()

    def forward(self, x):
        # ── ViT 特征提取 ──────────────────────────────────────────────────
        features, _ = self.transformer(x)    # [B, 257, 768]
        global_feature  = features[:, 0]    # CLS token [B, 768]
        patch_features  = features[:, 1:]   # [B, 256, 768]

        # ── 全局分类头 ────────────────────────────────────────────────────
        transformer_feature = self.global_classifier(global_feature)
        if self.block == 1:
            return transformer_feature

        # ── FAM: 特征对齐模块 ──────────────────────────────────────────────
        aligned_feature_map = self.feat_alignment(global_feature, patch_features)
        # aligned_feature_map: [B, 768, H, W]

        # ── FPM: 特征分区模块 ──────────────────────────────────────────────
        part_features = self.feat_partition(aligned_feature_map, pooling='avg')
        # part_features: [B, 768, block]

        # ── 分区分类头 ────────────────────────────────────────────────────
        y = self.part_classifier(self.block, part_features,
                                 cls_name='part_classifier')

        # ── 返回 ──────────────────────────────────────────────────────────
        if self.training:
            y = y + [transformer_feature]
            if self.return_f:
                cls_list, feat_list = [], []
                for item in y:
                    cls_list.append(item[0])
                    feat_list.append(item[1])
                return cls_list, feat_list
            return y
        else:
            transformer_feature = transformer_feature.view(
                transformer_feature.size(0), -1, 1)   # [B, 512, 1]
            y = torch.cat([y, transformer_feature], dim=2)  # [B, 512, block+1]
            return y

    # ── FAM（与原版完全一致）─────────────────────────────────────────────────

    def feat_alignment(self, global_feature, patch_features):
        """Feature Alignment Module (FAM)"""
        B, N, C = patch_features.size()
        H = W   = int(N ** 0.5)
        patch_features = patch_features.view(B, H, W, C).permute(0, 3, 1, 2)

        A_theta = self.loc_net(global_feature)
        grid    = F.affine_grid(A_theta, patch_features.size(),
                                align_corners=True).float()
        aligned = F.grid_sample(patch_features, grid,
                                mode='nearest', padding_mode='border',
                                align_corners=True)
        return aligned

    # ── FPM（与原版完全一致）─────────────────────────────────────────────────

    def feat_partition(self, aligned_feature_map, pooling='avg'):
        """Feature Partition Module (FPM)"""
        part_features = self.partition(aligned_feature_map, pool=pooling)
        part_features = part_features.squeeze(-1)   # [B, C, block, 1] → [B, C, block]
        return part_features

    def partition(self, x, pool='avg', no_overlap=True):
        result  = []
        pooling = nn.AdaptiveAvgPool2d((1, 1)) if pool == 'avg' \
             else nn.AdaptiveMaxPool2d((1, 1))

        H, W     = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        boundary = self.get_boundary(x)   # List[List[int]], [B, block]

        for i in range(self.block):
            block_result = []
            for b in range(x.size(0)):
                r      = boundary[b][i]
                x_curr = x[b, :,
                           (c_h - r):(c_h + r),
                           (c_w - r):(c_w + r)]
                if no_overlap and i >= 1:
                    r_pre  = boundary[b][i - 1]
                    x_pre  = x[b, :,
                               (c_h - r_pre):(c_h + r_pre),
                               (c_w - r_pre):(c_w + r_pre)]
                    pad    = r - r_pre
                    x_pad  = F.pad(x_pre, (pad, pad, pad, pad), 'constant', 0)
                    x_curr = x_curr - x_pad
                block_result.append(pooling(x_curr))
            x_block = torch.stack(block_result, dim=0)  # [B, C, 1, 1]
            result.append(x_block)

        return torch.cat(result, dim=2)   # [B, C, block, 1]

    def get_boundary(self, x):
        H, W     = x.size(2), x.size(3)
        c_h, c_w = int(H / 2), int(W / 2)
        pooling  = nn.AdaptiveAvgPool2d((1, 1))
        ring_block = int(H / 2)
        n_div    = int(math.log(self.block, 2))

        agg_feat, _ = torch.max(x, dim=1, keepdim=False)  # [B, H, W]

        value_result = []
        for i in range(ring_block):
            i = i + 1
            agg_curr = agg_feat[:, (c_h - i):(c_h + i), (c_w - i):(c_w + i)]
            if i > 1:
                agg_pre = agg_feat[:, (c_h-(i-1)):(c_h+(i-1)),
                                      (c_w-(i-1)):(c_w+(i-1))]
                agg_pad  = F.pad(agg_pre, (1, 1, 1, 1), 'constant', 0)
                agg_curr = agg_curr - agg_pad
            value_result.append(pooling(agg_curr))   # [B, 1, 1, 1]

        # [B, ring_block, 1, 1] → squeeze(-1) → [B, ring_block, 1]
        saliency_values = torch.cat(value_result, dim=1).squeeze(-1)

        boundaries = []
        for n in range(saliency_values.size(0)):
            sv       = saliency_values[n]              # [ring_block, 1]
            boundary = self.get_boundary_recur(
                sv, 0, len(sv) - 1, n_div) + [len(sv)]
            boundaries.append(boundary)

        assert len(boundaries)    == x.size(0)
        assert len(boundaries[0]) == self.block
        return boundaries

    def get_boundary_recur(self, sa_value, center, margin, n):
        """与原版完全一致：选取与左右边界特征距离差最小的环作为边界（原论文公式5）"""
        if n == 0:
            return []

        center_value = sa_value[center]
        margin_value = sa_value[margin]
        comp_value   = sa_value[center: margin + 1]

        boundary = torch.argmin(
            abs(abs(comp_value - center_value) - abs(comp_value - margin_value)))
        boundary = int(center + boundary)

        if boundary < center + 2 ** (n - 1):
            boundary = center + 2 ** (n - 1)
        if boundary > margin - 2 ** (n - 1) + 1:
            boundary = margin - 2 ** (n - 1) + 1

        boundaries  = self.get_boundary_recur(sa_value, center, boundary - 1, n - 1)
        boundaries += [boundary]
        boundaries += self.get_boundary_recur(sa_value, boundary, margin, n - 1)
        return boundaries

    def part_classifier(self, block, x, cls_name='classifier'):
        """x: [B, 768, block, 1]（训练）或 [B, 768, block]（推理已 squeeze）"""
        predict = {}
        for i in range(block):
            part = x[:, :, i].view(x.size(0), -1)   # [B, 768]
            c    = getattr(self, f'{cls_name}{i+1}')
            predict[i] = c(part)
        y = [predict[i] for i in range(block)]
        if not self.training:
            return torch.stack(y, dim=2)   # [B, 512, block]
        return y


# ─── Safe_Net 顶层封装（与原版 create_model.py 的 Safe_Net 完全一致）────────

class SafeNet(nn.Module):
    """
    两路权重共享包装：satellite/drone 图像共用同一个 Safe_Net_model。
    接口与基线其他模型一致：forward(x1, x2) → (y1, y2)。
    """
    def __init__(self, num_classes, block=4, return_f=False, imgsize=256,
                 pretrained_path=None):
        super(SafeNet, self).__init__()
        self.loc_model = Safe_Net_model(
            num_classes=num_classes, block=block,
            return_f=return_f, imgsize=imgsize)

        if pretrained_path:
            self.loc_model.transformer.load_param(pretrained_path)

    def forward(self, x1, x2):
        y1 = self.loc_model(x1) if x1 is not None else None
        y2 = self.loc_model(x2) if x2 is not None else None
        return y1, y2
