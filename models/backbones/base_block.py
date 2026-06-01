"""
Shared building blocks reused across all baseline models.
"""
import torch
import torch.nn as nn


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


class ClassBlock(nn.Module):
    """
    BN bottleneck + classifier head.
    During training  → returns logits (or (logits, feat) if return_f=True).
    During inference → returns bottleneck feature (for feature extraction).
    """
    def __init__(self, input_dim, class_num, droprate=0.5, relu=False,
                 bnorm=True, num_bottleneck=512, linear=True, return_f=False):
        super().__init__()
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
        self.add_block = nn.Sequential(*add_block)
        self.add_block.apply(weights_init_kaiming)

        classifier = [nn.Linear(num_bottleneck, class_num)]
        self.classifier = nn.Sequential(*classifier)
        self.classifier.apply(weights_init_classifier)

    def forward(self, x):
        x = self.add_block(x)
        if self.training:
            if self.return_f:
                return self.classifier(x), x
            return self.classifier(x)
        return x
