# Research Log
- **Bootstrap**: Surveyed 30 arXiv continual learning papers; identified Orthogonality Dilemma (O-LoRA, OPLoRA, CoDe-LoRA).
- **H1 (Pythia-70M, 4 tasks, 3 seeds)**: DS-LoRA achieved AA=0.453±0.008, BWT=-0.212 (-54% forgetting vs Seq-LoRA); Inv-Spec collapsed (0.010).
- **H2 (Qwen2.5-0.5B, 4 tasks, 3 seeds, T4 GPU)**: DS-LoRA achieved AA=0.660±0.014, BWT=-0.036 (-75% forgetting vs Seq-LoRA); Inv-Spec collapsed (0.322).
- **H3 (lam0 Calibration & 8-Task Stress Test, T4 GPU)**: lam0=1.0 prevented LM collapse (+32.33 vs +878.32 Uniform, +1056.70 Hard-Orth), while anchor-free projections saturated (AA<=0.164).
- **H4 (Hybrid DS-EWC-LoRA, 8 tasks, 3 seeds, T4 GPU)**: Diagnosed naive unmerged retroactive erasure (AA=0.081); Merged DS-EWC-LoRA (lambda_ewc=250) achieved 3-seed AA=0.412±0.027, BWT=-0.243±0.016, dPPL=+8.61±1.70 (vs EWC-LoRA 0.258±0.139).
- **Finalize**: Compiled 4-page LaTeX paper, editorial HTML report, and ARA Level 2 review (Strong Accept, 4.83/5.0).
