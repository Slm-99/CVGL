"""
Data augmentation utilities: RandomErasing + AutoAugment (ImageNet policy).
Copied from standard public implementations.
"""
import math
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torchvision.transforms import *


# ─── Random Erasing ──────────────────────────────────────────────────────────
class RandomErasing(object):
    """Randomly select a rectangle region and erase its pixels."""
    def __init__(self, probability=0.5, sl=0.02, sh=0.4, r1=0.3,
                 mean=(0.4914, 0.4822, 0.4465)):
        self.probability = probability
        self.mean = mean
        self.sl, self.sh, self.r1 = sl, sh, r1

    def __call__(self, img):
        if random.uniform(0, 1) > self.probability:
            return img
        for _ in range(100):
            area = img.size(1) * img.size(2)
            target_area = random.uniform(self.sl, self.sh) * area
            ar = random.uniform(self.r1, 1 / self.r1)
            h = int(round(math.sqrt(target_area * ar)))
            w = int(round(math.sqrt(target_area / ar)))
            if w < img.size(2) and h < img.size(1):
                x1 = random.randint(0, img.size(1) - h)
                y1 = random.randint(0, img.size(2) - w)
                if img.size(0) == 3:
                    for c, m in enumerate(self.mean):
                        img[c, x1:x1+h, y1:y1+w] = m
                else:
                    img[0, x1:x1+h, y1:y1+w] = self.mean[0]
                return img
        return img


# ─── AutoAugment (ImageNet policy) ───────────────────────────────────────────
class SubPolicy(object):
    def __init__(self, p1, op1, mag1, p2, op2, mag2, fillcolor=(128,128,128)):
        ranges = {
            "shearX":      np.linspace(0, 0.3, 10),
            "shearY":      np.linspace(0, 0.3, 10),
            "translateX":  np.linspace(0, 150/331, 10),
            "translateY":  np.linspace(0, 150/331, 10),
            "rotate":      np.linspace(0, 30, 10),
            "color":       np.linspace(0.0, 0.9, 10),
            "posterize":   np.round(np.linspace(8, 4, 10), 0).astype(int),
            "solarize":    np.linspace(256, 0, 10),
            "contrast":    np.linspace(0.0, 0.9, 10),
            "sharpness":   np.linspace(0.0, 0.9, 10),
            "brightness":  np.linspace(0.0, 0.9, 10),
            "autocontrast":[0]*10, "equalize":[0]*10, "invert":[0]*10}

        def rotate_fill(img, mag):
            rot = img.convert("RGBA").rotate(mag)
            return Image.composite(rot, Image.new("RGBA", rot.size, (128,)*4), rot).convert(img.mode)

        func = {
            "shearX":      lambda i,m: i.transform(i.size, Image.AFFINE, (1,m*random.choice([-1,1]),0,0,1,0), Image.BICUBIC, fillcolor=fillcolor),
            "shearY":      lambda i,m: i.transform(i.size, Image.AFFINE, (1,0,0,m*random.choice([-1,1]),1,0), Image.BICUBIC, fillcolor=fillcolor),
            "translateX":  lambda i,m: i.transform(i.size, Image.AFFINE, (1,0,m*i.size[0]*random.choice([-1,1]),0,1,0), fillcolor=fillcolor),
            "translateY":  lambda i,m: i.transform(i.size, Image.AFFINE, (1,0,0,0,1,m*i.size[1]*random.choice([-1,1])), fillcolor=fillcolor),
            "rotate":      rotate_fill,
            "color":       lambda i,m: ImageEnhance.Color(i).enhance(1+m*random.choice([-1,1])),
            "posterize":   lambda i,m: ImageOps.posterize(i, m),
            "solarize":    lambda i,m: ImageOps.solarize(i, m),
            "contrast":    lambda i,m: ImageEnhance.Contrast(i).enhance(1+m*random.choice([-1,1])),
            "sharpness":   lambda i,m: ImageEnhance.Sharpness(i).enhance(1+m*random.choice([-1,1])),
            "brightness":  lambda i,m: ImageEnhance.Brightness(i).enhance(1+m*random.choice([-1,1])),
            "autocontrast":lambda i,m: ImageOps.autocontrast(i),
            "equalize":    lambda i,m: ImageOps.equalize(i),
            "invert":      lambda i,m: ImageOps.invert(i)}

        self.p1, self.op1, self.m1 = p1, func[op1], ranges[op1][mag1]
        self.p2, self.op2, self.m2 = p2, func[op2], ranges[op2][mag2]

    def __call__(self, img):
        if random.random() < self.p1: img = self.op1(img, self.m1)
        if random.random() < self.p2: img = self.op2(img, self.m2)
        return img


class ImageNetPolicy(object):
    def __init__(self, fillcolor=(128,128,128)):
        self.policies = [
            SubPolicy(0.4,"posterize",8,0.6,"rotate",9,fillcolor),
            SubPolicy(0.6,"solarize",5,0.6,"autocontrast",5,fillcolor),
            SubPolicy(0.8,"equalize",8,0.6,"equalize",3,fillcolor),
            SubPolicy(0.6,"posterize",7,0.6,"posterize",6,fillcolor),
            SubPolicy(0.4,"equalize",7,0.2,"solarize",4,fillcolor),
            SubPolicy(0.4,"equalize",4,0.8,"rotate",8,fillcolor),
            SubPolicy(0.6,"solarize",3,0.6,"equalize",7,fillcolor),
            SubPolicy(0.8,"posterize",5,1.0,"equalize",2,fillcolor),
            SubPolicy(0.2,"rotate",3,0.6,"solarize",8,fillcolor),
            SubPolicy(0.6,"equalize",8,0.4,"posterize",6,fillcolor),
            SubPolicy(0.8,"rotate",8,0.4,"color",0,fillcolor),
            SubPolicy(0.4,"rotate",9,0.6,"equalize",2,fillcolor),
            SubPolicy(0.0,"equalize",7,0.8,"equalize",8,fillcolor),
            SubPolicy(0.6,"invert",4,1.0,"equalize",8,fillcolor),
            SubPolicy(0.6,"color",4,1.0,"contrast",8,fillcolor),
            SubPolicy(0.8,"rotate",8,1.0,"color",2,fillcolor),
            SubPolicy(0.8,"color",8,0.8,"solarize",7,fillcolor),
            SubPolicy(0.4,"sharpness",7,0.6,"invert",8,fillcolor),
            SubPolicy(0.6,"shearX",5,1.0,"equalize",9,fillcolor),
            SubPolicy(0.4,"color",0,0.6,"equalize",3,fillcolor),
            SubPolicy(0.4,"equalize",7,0.2,"solarize",4,fillcolor),
            SubPolicy(0.6,"solarize",5,0.6,"autocontrast",5,fillcolor),
            SubPolicy(0.6,"invert",4,1.0,"equalize",8,fillcolor),
            SubPolicy(0.6,"color",4,1.0,"contrast",8,fillcolor),
            SubPolicy(0.8,"equalize",8,0.6,"equalize",3,fillcolor)]

    def __call__(self, img):
        return self.policies[random.randint(0, len(self.policies)-1)](img)