# Research Findings Narrative

## Current Understanding
1. **4-Task Regime (H1 & H2)**: Smooth dual-spectrum Tikhonov damping (`DS-LoRA`) over `W0` and `C_{t-1}` reduces forgetting by 54% on Pythia-70M (`BWT -0.212` vs `-0.462`) and 75% on Qwen2.5-0.5B (`BWT -0.036` vs `-0.146`), while norm-matched inverted-spectrum controls (`Inv-Spec`) collapse (`AA 0.010` and `0.322`).
2. **8-Task Long-Horizon Boundary (H3)**: Strong `W0` damping (`lam0=1.0`) prevents WikiText-2 perplexity explosion (`+32.33` vs `+878.32` Uniform and `+1056.70` Hard-Orth), but all anchor-free merged projections saturate (`AA <= 0.164`).
3. **H4 Hybrid Breakthrough (`Merged DS-EWC-LoRA`)**: Naive unmerged combination retroactively damps prior tasks in `(B @ A)` (`AA 0.081`). Merging `Delta W_t` after each task and anchoring subsequent updates with weight-space diagonal Fisher (`lambda_ewc=250`) achieves `AA 0.405` (2-seed, expanding to 3 seeds), `BWT -0.246`, and `Delta PPL +9.33`.
