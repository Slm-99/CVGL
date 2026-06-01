"""
models/__init__.py — 7-method CVGL benchmark registry.

Methods: LPN · Safe-Net · FSRA · Swin-B+DWDR · MCCG · Sample4Geo · CAMP.
"""
from .lpn          import LPN
from .fsra         import FSRA
from .mccg         import MCCG
from .camp         import CAMP
from .safe         import SafeNet
from .sample4geo   import Sample4Geo
from .dwdr         import DWDR             # Swin-B + DWDR


MODEL_REGISTRY = {
    'lpn':          LPN,
    'fsra':         FSRA,
    'mccg':         MCCG,
    'camp':         CAMP,
    'safe':         SafeNet,
    'sample4geo':   Sample4Geo,
    'dwdr':         DWDR,                  # Swin-B + DWDR
}


def create_model(opt):
    name = opt.model.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f'Unknown model: {name}. '
                         f'Available: {list(MODEL_REGISTRY.keys())}')

    return_f        = getattr(opt, 'triplet_loss', 0) > 0
    imgsize         = getattr(opt, 'h', 256)
    block           = getattr(opt, 'block', 4)
    pretrained_path = getattr(opt, 'pretrained_path',
                              './pretrained/vit_small_p16_224-15ec54c9.pth')

    if name == 'lpn':
        share = getattr(opt, 'share', True)
        droprate = getattr(opt, 'droprate', 0.5)
        model = LPN(opt.nclasses, block=block, share=share,
                    return_f=return_f, pretrained=True, droprate=droprate)

    elif name == 'fsra':
        model = FSRA(opt.nclasses, block=block, imgsize=imgsize,
                     return_f=return_f,
                     pretrained_path=pretrained_path)

    elif name == 'mccg':
        # MCCG-main default: block=2 (→ 2 MCB heads + 1 gap head = 3 classifiers).
        # ``return_f=True`` (triplet_loss>0 in config) makes the inner build_convnext
        # return (cls_list, feat_list); ``return_f=False`` makes it return logits_list.
        mccg_block = getattr(opt, 'block', 2)
        model = MCCG(opt.nclasses, block=mccg_block,
                     return_f=return_f, pretrained=True)

    elif name == 'camp':
        model = CAMP(opt.nclasses, block=block, imgsize=imgsize,
                     return_f=return_f,
                     pretrained_path=pretrained_path)

    elif name == 'safe':
        model = SafeNet(opt.nclasses, block=block,
                        return_f=return_f, imgsize=imgsize,
                        pretrained_path=pretrained_path)

    elif name == 'sample4geo':
        grad_ckpt = bool(getattr(opt, 'grad_checkpointing', True))
        model_name = getattr(opt, 'sample4geo_model', None)
        model = Sample4Geo(opt.nclasses, block=block,
                           return_f=return_f, imgsize=imgsize,
                           pretrained_path=pretrained_path,
                           model_name=model_name,
                           grad_checkpointing=grad_ckpt)

    elif name == 'dwdr':
        # DWDR-main "swin-b + DWDR" uses droprate=0.75 and decouple=True (the
        # latter is required so the inner ft_net_swin returns both logits and
        # the 1024-d BN-normalised feature the decouple_loss needs).
        droprate = getattr(opt, 'droprate', 0.75)
        model = DWDR(opt.nclasses, droprate=droprate, decouple=True)

    return model


def load_model_for_test(opt, gpu_ids):
    import torch
    import torch.nn as nn
    model = create_model(opt)
    print(f'Loading checkpoint: {opt.checkpoint}')
    if len(gpu_ids) > 1:
        model = nn.DataParallel(model)
    state = torch.load(opt.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(state)
    return model
