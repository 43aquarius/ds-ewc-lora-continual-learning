# Algorithm
1. Compute $P_0$ from SVD of $W_0$ ($\lambda_0=1.0$) and $P_T^{(t)}$ from eigendecomposition of $C_{t-1}$ ($\lambda_T=0.25$).
2. Train $(A_t, B_t)$ under $\mathcal{L}_t + \lambda_{\text{ewc}} \sum \langle F_\ell^{(t-1)}, \Delta W_{t,\ell}^2 \rangle$.
3. Merge $\Delta W_t$, update $C_t$, and accumulate 24-sample diagonal Fisher $F_\ell^{(t)}$ on merged weights.
