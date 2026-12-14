"""Offset-training stage (Doc Protocol, after the epoch merge): training continues on the merged model with the
network frozen and only the learned threshold offset trained, with the training's own offset objective
(positive-image macro soft-F1, its schedule, AdamW and the offset LR cosine), for one pass over training images under
strong augmentation. Samples the model already gets right (pixel F1 >= HARD at the starting offset) are masked out of
the soft-F1 term, so the offset follows the hard cases."""
import copy
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lightning_module import OFFSET_LR, OFFSET_MIN_LR, SOFT_F1_WEIGHT, SOFT_F1_RAMP_FRACTION, \
    SOFT_F1_BANDWIDTH_FINAL, SOFT_F1_ANNEAL_FRACTION
from model import DocMDetector
from threshold import macro_soft_f1_loss, soft_f1_schedule
from util import image_mask_pairs, load_and_check_image_and_mask

NUM_IMAGES = 40000
HARD = 0.5
SEED = 2025
AUGMENTATION = {"enabled": True, "probs": {"spatial": 1.0, "visual": 1.0, "flip": 0.5},
                "compression": {"max_num": 5, "quality_range": [30, 80]}}


class _Samples(Dataset):
    """One fixed augmentation per sample (seeded by its index)."""

    def __init__(self, items, prep, resolution):
        self.items, self.prep, self.resolution = items, prep, resolution

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s = SEED * 100003 + i
        random.seed(s); np.random.seed(s % 2**32); torch.manual_seed(s)
        img_path, mask_path = self.items[i]
        img, mask = load_and_check_image_and_mask(img_path, mask_path, self.resolution)  # read as in training
        im, tg, dct, qt = self.prep.prepare_input(img, mask, aug=True, qualitys=False, crop_pad=True,
                                                  image_path_to_compute_qt=img_path)
        return im, tg, dct, qt


def train_offset(weights, pairs, input_size, batch_size, num_workers):
    """Returns the trained offset_head.beta for the (frozen) network in `weights`."""
    torch.manual_seed(SEED)
    model = DocMDetector(input_size=input_size, pretrained_model_name_or_path=weights,
                         data_aug_config=AUGMENTATION).cuda().eval()
    for p in model.parameters():
        p.requires_grad = False
    head = model.encoder.model.offset_head
    head.beta.requires_grad = True
    prep = copy.deepcopy(model.encoder); prep.model = None

    pool = []  # the training samples (same listing as training), sorted within each (images, masks) pair
    for images, masks in pairs:
        pool += sorted(image_mask_pairs(images, masks))
    pick = sorted(np.random.default_rng(SEED).choice(len(pool), size=min(NUM_IMAGES, len(pool)), replace=False))
    items = [pool[j] for j in pick]
    loader = DataLoader(_Samples(items, prep, input_size[0]), batch_size=batch_size, shuffle=True, num_workers=num_workers,
                        pin_memory=True, drop_last=False, generator=torch.Generator().manual_seed(SEED))

    total = len(loader)
    opt = torch.optim.AdamW([{"params": [head.beta], "lr": OFFSET_LR, "weight_decay": 0.0}])
    f = OFFSET_MIN_LR / OFFSET_LR
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: f + 0.5 * (1 - f) * (1 + math.cos(math.pi * min(s / total, 1.0))))
    o0 = float(head.offset())
    for step, (im, tg, dct, qt) in enumerate(loader, 1):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, raw = model.encoder(im.cuda(non_blocking=True), dct.cuda(non_blocking=True),
                                      qt.cuda(non_blocking=True), return_raw=True)
        tg = tg.cuda().squeeze(1).long()
        with torch.no_grad():  # mask the samples already right at the starting offset
            hard = (raw[:, 1].float() - raw[:, 0].float() - o0 + head.anchor > 0).flatten(1)
            gt = tg.flatten(1).bool()
            f1 = 2 * (hard & gt).sum(1) / (hard.sum(1) + gt.sum(1)).clamp_min(1)
            tg = tg * (f1 < HARD)[:, None, None]
        coef, bw = soft_f1_schedule(step, total, weight=SOFT_F1_WEIGHT, ramp_fraction=SOFT_F1_RAMP_FRACTION,
                                    bandwidth_final=SOFT_F1_BANDWIDTH_FINAL, anneal_fraction=SOFT_F1_ANNEAL_FRACTION)
        loss, _ = macro_soft_f1_loss(head(raw.float()), tg, head.anchor, bw)
        opt.zero_grad(set_to_none=True); (coef * loss).backward(); opt.step(); sched.step()
    print(f"offset training: {o0:+.4f} -> {float(head.offset()):+.4f} ({total} steps)")
    return head.beta.detach().cpu()
