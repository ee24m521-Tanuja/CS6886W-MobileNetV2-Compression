import torch
import torch.nn as nn


def parameter_memory(model, weight_bits=32):
    quant_elems = 0
    fp32_elems = 0
    scale_count = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            quant_elems += m.weight.numel()
            scale_count += m.weight.shape[0]  # one FP32 scale/output channel
            if m.bias is not None:
                fp32_elems += m.bias.numel()
        elif isinstance(m, nn.BatchNorm2d):
            fp32_elems += sum(p.numel() for p in m.parameters(recurse=False))
            fp32_elems += m.running_mean.numel() + m.running_var.numel()
    baseline_bytes = (quant_elems + fp32_elems) * 4
    compressed_bytes = quant_elems * weight_bits / 8 + fp32_elems * 4 + scale_count * 4
    return {
        'fp32_weight_mb': baseline_bytes / 2**20,
        'compressed_weight_mb': compressed_bytes / 2**20,
        'weight_compression_ratio': baseline_bytes / compressed_bytes,
        'scale_overhead_kb': scale_count * 4 / 1024,
    }


@torch.no_grad()
def activation_memory(model, sample, activation_bits=32):
    total_elems = 0
    peak_elems = 0
    hooks = []
    def hook(_, __, out):
        nonlocal total_elems, peak_elems
        tensors = [out] if torch.is_tensor(out) else [x for x in out if torch.is_tensor(x)]
        n = sum(x.numel() for x in tensors)
        total_elems += n
        peak_elems = max(peak_elems, n)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.ReLU6)):
            hooks.append(m.register_forward_hook(hook))
    model.eval()(sample)
    for h in hooks: h.remove()
    fp32 = total_elems * 4
    comp = total_elems * activation_bits / 8
    return {
        'activation_metric': 'sum of Conv/Linear/ReLU6 output tensors for one sample',
        'fp32_activation_mb': fp32 / 2**20,
        'compressed_activation_mb': comp / 2**20,
        'activation_compression_ratio': fp32 / comp,
        'peak_single_tensor_fp32_mb': peak_elems * 4 / 2**20,
    }
