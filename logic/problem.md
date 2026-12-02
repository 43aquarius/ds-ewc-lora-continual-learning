# Problem Statement
- **O1**: Sequential LoRA fine-tuning overwrites critical pre-trained and prior-task directions.
- **G1**: Hard orthogonal cutoffs (O-LoRA, OPLoRA) create an Orthogonality Dilemma, while anchor-free merged projections saturate over 8+ tasks.
- **Insight**: Combine smooth dual-spectrum Tikhonov damping with weight-space diagonal Fisher anchoring over merged updates.
