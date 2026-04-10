# TurboQuant KV Cache

Implementation of TurboQuant KV cache compression on Qwen 2.5 3B.

## Files
- `turbo_quant.py` — TurboQuantCache with polar quantization + QJL correction
- `benchmark.py` — comparison benchmark with VRAM tracking
- `results.json` — benchmark results

## Results
- Output quality fully preserved at 8-bit compression
- Needle-in-a-haystack test passed on both baseline and TurboQuant
- Memory savings require 20,000+ token contexts to become measurable
