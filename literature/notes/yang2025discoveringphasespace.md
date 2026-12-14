### Summary

They trained a generative neural network from video and trajectories that learned to simulate a mecanical system and estimates how many coordinates are sufficients to describe it.

### Methodological description

1. **Phase space maps.** A small neural network $f$ maps random noise $\epsilon_m$ and system information $\xi$ to a latent state made of positions and momenta:

$$z_0 = (q_0, p_0) = f(\epsilon_m, \xi), \epsilon_m \sim \mathcal{N}(0, I)$$


2. **Latent dynamics.** This state evolves according to port-Hamiltonian equations, with a learned energy $\mathcal{H}_{\theta}$, dissipation $D_{\phi}$ and external forcing $F_{\psi}$:

$$\begin{bmatrix} \dot q \\ \dot p \end{bmatrix} = \left( \begin{bmatrix} 0 & I \\ -I & 0 \end{bmatrix} - \begin{bmatrix} 0 & 0 \\ 0 & D_\phi(\xi) \end{bmatrix} \right) \nabla \mathcal{H}_\theta(q, p, \xi) + \begin{bmatrix} 0 \\ F_\psi(u, \xi) \end{bmatrix}$$

3. **Decoding.** A Generator $G$ maps each latent state to an observation, either Cartesian coordinates or video frame (for video, a fixed appearance code is added to the input):

$$\hat x_t = G(z_t)$$

4. **Adversarial training.** A discriminator $D$  learns to distinguish real sequences from generated ones:

$$V(G,D) = \mathbb{E}_x[\log D(x, \xi)] + \mathbb{E}_{\hat{x}}[\log (1 - D(\hat{x}, \xi))]$$

5. **Regularization.** A cyclic-coordinate loss encourages the energy to ignore unnecessary coordinates, and a second term limits dissipation and forcing:

$$\mathcal{L}_{cyc} = \lambda_{cyc} \sum_i \left| \frac{\partial \mathcal{H}_\theta}{\partial q_i} \right|, \qquad \mathcal{L}_{nc} = \lambda_D \|D_\phi\| + \lambda_F \|F_\psi\|$$

6. **Degrees of freedom.** A PCA on the latent positions $q$ gives the active dimension, defined as the smallest $d$ explaining at least 95% of the variance:

$$d^* = \min \left\{ d : \frac{\sum_{k \le d} \lambda_k}{\sum_k \lambda_k} \ge 0.95 \right\}$$

### Results

| Simulated system | MSE SPS-GAN | MSE competitor | FVD SPS-GAN | FVD competitor |
|---|---|---|---|---|
| Mass-spring | 6.16 × 10⁻⁴ | **1.13 × 10⁻⁴** (LatentODE) | **25.6** | 45.7 (HGAN) |
| Single pendulum | **4.29 × 10⁻⁴** | 6.27 × 10⁻⁴ (HNN) | **40.6** | 91.6 (HGAN) |
| Double pendulum | **3.25 × 10⁻²** | 4.66 × 10⁻² (LatentODE) | **24.1** | 73.2 (HGAN) |
| Two-body | **3.07 × 10⁻³** | 3.61 × 10⁻³ (HNN) | **87.1** | 105.9 (HGAN) |
| Three-body | **1.26 × 10⁻³** | 1.37 × 10⁻³ (LatentODE) | **89.1** | 451.4 (HGN) |
| Damped pendulum | **4.57 × 10⁻⁴** | 4.76 × 10⁻⁴ (pHNN) | n.m. | n.m. |
| Forced Duffing | **5.22 × 10⁻⁴** | 6.50 × 10⁻⁴ (TRS-ODEN) | n.m. | n.m. |

*Lower is better; bold marks the better of the two. "Competitor" = best baseline for that system and metric. n.m. = not measured*

### 