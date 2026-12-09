"""Shared encoder with object detection and drivable-area segmentation heads."""

import math

import torch
from torch import nn
from torch.nn import Upsample

from .blocks import SPP, BottleneckCSP, Concat, Conv, Detect, Focus


def initialize_weights(model):
    for m in model.modules():
        t = type(m)
        if t is nn.BatchNorm2d:
            m.eps = 0.001
            m.momentum = 0.03
        elif t in [nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6]:
            m.inplace = True


def check_anchor_order(m):
    a = m.anchor_grid.prod(-1).view(-1)
    da = a[-1] - a[0]
    ds = m.stride[-1] - m.stride[0]
    if da.sign() != ds.sign():
        print("Reversing anchor order")
        m.anchors[:] = m.anchors.flip(0)
        m.anchor_grid[:] = m.anchor_grid.flip(0)


ARCHITECTURE = [
    [24, 33],
    [-1, Focus, [3, 32, 3]],
    [-1, Conv, [32, 64, 3, 2]],
    [-1, BottleneckCSP, [64, 64, 1]],
    [-1, Conv, [64, 128, 3, 2]],
    [-1, BottleneckCSP, [128, 128, 3]],
    [-1, Conv, [128, 256, 3, 2]],
    [-1, BottleneckCSP, [256, 256, 3]],
    [-1, Conv, [256, 512, 3, 2]],
    [-1, SPP, [512, 512, [5, 9, 13]]],
    [-1, BottleneckCSP, [512, 512, 1, False]],
    [-1, Conv, [512, 256, 1, 1]],
    [-1, Upsample, [None, 2, "nearest"]],
    [[-1, 6], Concat, [1]],
    [-1, BottleneckCSP, [512, 256, 1, False]],
    [-1, Conv, [256, 128, 1, 1]],
    [-1, Upsample, [None, 2, "nearest"]],
    [[-1, 4], Concat, [1]],
    [-1, BottleneckCSP, [256, 128, 1, False]],
    [-1, Conv, [128, 128, 3, 2]],
    [[-1, 14], Concat, [1]],
    [-1, BottleneckCSP, [256, 256, 1, False]],
    [-1, Conv, [256, 256, 3, 2]],
    [[-1, 10], Concat, [1]],
    [-1, BottleneckCSP, [512, 512, 1, False]],
    [
        [17, 20, 23],
        Detect,
        [
            5,
            [[3, 9, 5, 11, 4, 20], [7, 18, 6, 39, 12, 31], [19, 50, 38, 81, 68, 157]],
            [128, 256, 512],
        ],
    ],
    [16, Conv, [256, 128, 3, 1]],
    [-1, Upsample, [None, 2, "nearest"]],
    [-1, BottleneckCSP, [128, 64, 1, False]],
    [-1, Conv, [64, 32, 3, 1]],
    [-1, Upsample, [None, 2, "nearest"]],
    [-1, Conv, [32, 16, 3, 1]],
    [-1, BottleneckCSP, [16, 8, 1, False]],
    [-1, Upsample, [None, 2, "nearest"]],
    [-1, Conv, [8, 2, 3, 1]],
]


class PerceptionModel(nn.Module):
    def __init__(self):
        block_cfg = ARCHITECTURE
        super(PerceptionModel, self).__init__()
        (layers, save) = ([], [])
        self.nc = 5
        self.detector_index = -1
        self.det_out_idx = block_cfg[0][0]
        self.seg_out_idx = block_cfg[0][1]
        for i, (from_, block, args) in enumerate(block_cfg[1:]):
            if block is Detect:
                self.detector_index = i
            block_ = block(*args)
            (block_.index, block_.from_) = (i, from_)
            layers.append(block_)
            save.extend((x % i for x in ([from_] if isinstance(from_, int) else from_) if x != -1))
        assert self.detector_index == block_cfg[0][0]
        (self.model, self.save) = (nn.Sequential(*layers), sorted(save))
        self.names = ["two_wheeler", "vehicle", "traffic_control", "person", "animal"]
        self.gr = 1.0
        Detector = self.model[self.detector_index]
        if isinstance(Detector, Detect):
            s = 128
            with torch.no_grad():
                model_out = self.forward(torch.zeros(1, 3, s, s))
                (detects, _) = model_out
                Detector.stride = torch.tensor([s / x.shape[-2] for x in detects])
            Detector.anchors /= Detector.stride.view(-1, 1, 1)
            check_anchor_order(Detector)
            self.stride = Detector.stride
            self._initialize_biases()
        initialize_weights(self)

    def forward(self, x):
        cache = []
        out = []
        det_out = None
        for i, block in enumerate(self.model):
            if block.from_ != -1:
                x = (
                    cache[block.from_]
                    if isinstance(block.from_, int)
                    else [x if j == -1 else cache[j] for j in block.from_]
                )
            x = block(x)
            if i == self.seg_out_idx:
                m = nn.Sigmoid()
                out.append(m(x))
            if i == self.detector_index:
                det_out = x
            cache.append(x if block.index in self.save else None)
        out.insert(0, det_out)
        return out

    def _initialize_biases(self, cf=None):
        m = self.model[self.detector_index]
        for mi, s in zip(m.m, m.stride):
            b = mi.bias.view(m.na, -1)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)
            b.data[:, 5:] += (
                math.log(0.6 / (m.nc - 0.99)) if cf is None else torch.log(cf / cf.sum())
            )
            mi.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
