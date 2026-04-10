
import math
import torch
from transformers.cache_utils import DynamicCache

def polar_quantize(tensor, bits=3):
    norm = tensor.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    unit = tensor / norm
    levels = 2 ** bits
    unit_q = torch.round(unit * (levels / 2)).clamp(-levels / 2, levels / 2 - 1)
    unit_q = unit_q / (levels / 2)
    return unit_q * norm

def qjl_correct(quantized, original):
    d = original.shape[-1]
    sketch_dim = max(64, d // 4)
    gen = torch.Generator(device=original.device)
    gen.manual_seed(42)
    R = torch.randn(d, sketch_dim, generator=gen, device=original.device).to(original.dtype) / math.sqrt(sketch_dim)
    orig_sketch = original @ R
    quant_sketch = quantized @ R
    scale = orig_sketch.norm(dim=-1, keepdim=True) / (quant_sketch.norm(dim=-1, keepdim=True) + 1e-8)
    return quantized * scale

class TurboQuantCache(DynamicCache):
    def __init__(self, bits=8):
        super().__init__()
        self.bits = bits

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k_q = polar_quantize(key_states, self.bits)
        v_q = polar_quantize(value_states, self.bits)
        k_q = qjl_correct(k_q, key_states)
        v_q = qjl_correct(v_q, value_states)
        return super().update(k_q, v_q, layer_idx, cache_kwargs)
