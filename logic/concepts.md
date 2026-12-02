# Core Concepts
- **Dual-Spectrum Tikhonov Damping**: Smoothly attenuates updates along high-singular-value directions of $W_0$ ($P_0$) and high-eigenvalue directions of $C_{t-1}$ ($P_T^{(t)}$).
- **Weight-Space Diagonal Fisher Anchoring**: Maps EWC around merged weights $W_{t-1}$ to $\lambda_{\text{ewc}} \sum F_\ell^{(t-1)} \odot (\Delta W_{t,\ell})^2$.
