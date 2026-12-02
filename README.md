# Dual-Spectrum Null-Space LoRA & Merged DS-EWC-LoRA

Research repository for **"Dual-Spectrum Null-Space LoRA and Weight-Space Fisher Anchoring for Continual Learning in Large Language Models"**.

## Key Results
- **4-Task Cross-Scale (`EleutherAI/pythia-70m` & `Qwen/Qwen2.5-0.5B`, 3 seeds)**: DS-LoRA reduces forgetting by 54% on Pythia-70M (`BWT -0.212` vs `-0.462`) and 75% on Qwen2.5-0.5B (`BWT -0.036` vs `-0.146`), while norm-matched inverted-spectrum negative controls collapse (`AA 0.010` and `0.322`).
- **8-Task Long-Horizon Stress Test (`Qwen/Qwen2.5-0.5B`, 3 seeds `42/123/456`, Tesla T4 GPU)**: **Merged DS-EWC-LoRA** ($\lambda_{\text{ewc}}=250$) achieves **AA = 0.412 ± 0.027**, **BWT = -0.243 ± 0.016**, and **$\Delta$PPL = +8.61 ± 1.70**, outperforming `EWC-LoRA` (`0.258 ± 0.139`) by **+59.7%** and anchor-free `DS-LoRA` (`0.161 ± 0.022`) by **+155.9%**.

## Repository Structure
- `paper/main.tex`, `paper/references.bib`, `paper/main.pdf`: Final 4-page two-column LaTeX paper.
- `research_report.html`: Self-contained editorial HTML research report.
- `figures/`: Publication-quality vector PDF and 300 DPI PNG figures.
- `kernels/`: Kaggle Tesla T4 GPU experiment scripts (`h3`, `h4`, `h4_v2`, `h4_s456`).
- `data/`: Raw JSON experiment outputs and execution logs.
- `logic/`, `trace/`, `literature/`, `level2_report.json`: Complete ARA & autoresearch state and Level 2 epistemic review (`Strong Accept`, `4.83/5.0`).
