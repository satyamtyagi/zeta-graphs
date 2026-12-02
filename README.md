# Zeta Graphs

Visualizing how the nontrivial zeros of the Riemann zeta function rebuild the prime-counting staircase $\pi(x)$ via Riemann's explicit formula, and what happens when a zero lies off the critical line $\operatorname{Re}(s) = \tfrac{1}{2}$.

![How zeta zeros rebuild the prime staircase](zeta_zeros_staircase.gif)

## What the animation shows

- **Left panel — Actual zeros ($\operatorname{Re}(s) = 0.5$):** Starts from Riemann's smooth starting curve $S(x)$ (which already corrects Gauss's $\operatorname{Li}(x)$ for prime squares, cubes, and higher powers) and cumulatively adds the exact wave contributions of the first 1,000 conjugate zero pairs on the critical line. By 1,000 zero pairs, the curve tightly reconstructs the exact prime staircase $\pi(x)$ across $x \in [0, 115]$.
- **Right panel — Hypothetical off-line zeros (1st at $0.9$ & $0.1$):** Replaces the first zero pair $0.5 \pm i\gamma_1$ with two symmetric pairs at $0.9 \pm i\gamma_1$ and $0.1 \pm i\gamma_1$ (preserving the functional equation symmetry $s \leftrightarrow 1 - s$), leaving all other 999 pairs unchanged. The off-line zero injects a growing wave of scale $\sim x^{0.9}/\ln x$ that pulls the curve well away from $\pi(x)$.
- **Gauss's $\operatorname{Li}(x)$ reference line:** Shown dashed throughout (`29.08` at $x = 100$ vs. Riemann's `25.69` starting curve and exact $\pi(100) = 25$).

## Files

- `zeta_graph_gif.py` — Computes/loads the first 1,000 zeta zeros and renders the 24-frame animated GIF.
- `zeta_zeros_1000.npy` — Cached imaginary parts $\gamma_1, \dots, \gamma_{1000}$ of the first 1,000 nontrivial zeta zeros (so reruns skip the `mpmath` zero search).
- `zeta_zeros_staircase.gif` — Generated side-by-side animation.

## Running locally

Requires Python 3 with `numpy`, `scipy`, `mpmath`, `matplotlib`, and `Pillow`:

```bash
pip install numpy scipy mpmath matplotlib pillow
python3 zeta_graph_gif.py
```

If `zeta_zeros_1000.npy` is present in the same directory, rendering takes only a few seconds; otherwise, the first 1,000 zeros are computed in parallel via `mpmath` and cached automatically.
