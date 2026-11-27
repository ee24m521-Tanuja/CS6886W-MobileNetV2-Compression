import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_tensor(x, bits, symmetric=False, per_channel=False, ch_axis=0):
    if bits is None or bits >= 32:
        return x
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        if per_channel:
            dims = tuple(i for i in range(x.ndim) if i != ch_axis)
            amax = x.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-8)
        else:
            amax = x.detach().abs().max().clamp(min=1e-8)
        scale = amax / qmax
        q = torch.clamp(torch.round(x / scale), -qmax, qmax)
        return q * scale
    qmin, qmax = 0, 2 ** bits - 1
    xmin = x.detach().min()
    xmax = x.detach().max()
    scale = ((xmax - xmin) / max(qmax - qmin, 1)).clamp(min=1e-8)
    zero = torch.clamp(torch.round(qmin - xmin / scale), qmin, qmax)
    q = torch.clamp(torch.round(x / scale + zero), qmin, qmax)
    return (q - zero) * scale


class QuantConv2d(nn.Conv2d):
    def __init__(self, source, weight_bits=8, act_bits=8):
        super().__init__(source.in_channels, source.out_channels, source.kernel_size,
                         source.stride, source.padding, source.dilation, source.groups,
                         source.bias is not None, source.padding_mode)
        self.load_state_dict(source.state_dict())
        self.weight_bits, self.act_bits = weight_bits, act_bits

    def forward(self, x):
        xq = fake_quant_tensor(x, self.act_bits, symmetric=False)
        wq = fake_quant_tensor(self.weight, self.weight_bits, symmetric=True,
                               per_channel=True, ch_axis=0)
        return F.conv2d(xq, wq, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


class QuantLinear(nn.Linear):
    def __init__(self, source, weight_bits=8, act_bits=8):
        super().__init__(source.in_features, source.out_features, source.bias is not None)
        self.load_state_dict(source.state_dict())
        self.weight_bits, self.act_bits = weight_bits, act_bits

    def forward(self, x):
        xq = fake_quant_tensor(x, self.act_bits, symmetric=False)
        wq = fake_quant_tensor(self.weight, self.weight_bits, symmetric=True,
                               per_channel=True, ch_axis=0)
        return F.linear(xq, wq, self.bias)


def quantize_model(model, weight_bits=8, activation_bits=8):
    qmodel = copy.deepcopy(model)
    def replace(module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(module, name, QuantConv2d(child, weight_bits, activation_bits))
            elif isinstance(child, nn.Linear):
                setattr(module, name, QuantLinear(child, weight_bits, activation_bits))
            else:
                replace(child)
    replace(qmodel)
    return qmodel

