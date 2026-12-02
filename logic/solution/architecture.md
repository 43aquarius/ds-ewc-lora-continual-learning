# Architecture
Applies `DualSpectralLoRALinear` to `o_proj` and `down_proj` across layers 18-23 of `Qwen/Qwen2.5-0.5B` ($r=8, \alpha=16$), merging $\Delta W_t$ into `base.weight` after each task.
