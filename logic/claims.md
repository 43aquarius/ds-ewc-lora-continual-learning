# Claims
## C01: Dual-Spectrum Damping Reduces 4-Task Forgetting via Directional Alignment
- **Statement**: DS-LoRA reduces BWT relative to Seq-LoRA on 4-task Pythia-70M and Qwen2.5-0.5B, and norm-matched Inv-Spec collapses.
- **Proof**: E01, E02
## C02: Strong Pre-Trained Damping Prevents 8-Task LM Collapse
- **Statement**: `lam0=1.0` prevents WikiText-2 PPL explosion at 8 tasks, whereas `lam0=2.5`, Uniform, and Hard-Orth explode.
- **Proof**: E03
## C03: Merged DS-EWC-LoRA Resolves Long-Horizon Forgetting
- **Statement**: Merging `Delta W_t` and applying weight-space Fisher anchoring (`lambda_ewc=250`) outperforms both anchor-free DS-LoRA and EWC-LoRA on 8-task AA, BWT, and Delta-PPL.
- **Proof**: E04
