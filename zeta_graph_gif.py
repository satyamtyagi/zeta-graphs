"""
zeta_graph_gif.py

Generates an animated side-by-side GIF (`zeta_zeros_staircase.gif`) showing how
the nontrivial zeros of the Riemann zeta function rebuild the prime-counting
staircase pi(x) on x in [0, 115] via Riemann's explicit formula and Mobius
inversion:

  - Left panel (Actual zeros, Re(s) = 0.5): starts at Riemann's smooth starting
    curve S(x) and cumulatively adds wave corrections from the first 1,000
    conjugate zeta zero pairs on the critical line, converging onto pi(x).
  - Right panel (Hypothetical off-line zeros): replaces the first zero pair
    0.5 +/- i*gamma_1 with symmetric off-line pairs at Re(s) = 0.9 and 0.1
    (keeping the remaining 999 pairs on Re(s) = 0.5), illustrating how a single
    off-line zero introduces a large growing wave that pulls the curve off pi(x).
  - Gauss's logarithmic integral Li(x) is shown as a dashed reference curve
    throughout, alongside exact values at x = 100.

The first MAX_ZEROS imaginary parts of the zeta zeros are computed in parallel
via mpmath on the first run and cached to `zeta_zeros_<MAX_ZEROS>.npy`.
"""

import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mpmath as mp
from scipy.special import exp1, expi
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# --- Configuration ---
SCRIPT_DIR = Path(__file__).resolve().parent
MAX_ZEROS = 1000
CACHE_FILE = SCRIPT_DIR / f"zeta_zeros_{MAX_ZEROS}.npy"
OUTPUT_GIF = SCRIPT_DIR / "zeta_zeros_staircase.gif"
X_MIN, X_MAX = 0.0, 115.0
Y_MIN, Y_MAX = 0.0, 35.0

# Frames to render (log-spaced ramp) and per-frame display duration in ms
FRAME_COUNTS = [
    k for k in [
        0, 1, 2, 3, 4, 5, 6, 8, 10,
        14, 20, 30, 45, 65, 80, 100,
        130, 175, 230, 300, 400, 550, 750, 1000,
    ]
    if k <= MAX_ZEROS
]
MILESTONE_HOLD_MS = {0: 2200, 10: 1500, 100: 1500, 1000: 2800}
DEFAULT_FRAME_MS = 180

# Up to x = 115, floor(log2(x)) <= 6 and mu(4) = 0.
# Keeping all five terms for x >= 2 keeps the k=0 curve smooth (since x^(1/6) > 1),
# while J(x^(1/n)) -> 0 automatically for x < 2^n as zeros are summed.
MOBIUS_TERMS = [(1, 1), (2, -1), (3, -1), (5, -1), (6, 1)]


def _compute_zero_chunk(indices):
    """Compute imaginary parts of zeta zeros for a chunk of 1-based indices."""
    mp.mp.dps = 12
    return [float(mp.im(mp.zetazero(k))) for k in indices]


def get_zeta_zeros(n_zeros=MAX_ZEROS, cache_path=CACHE_FILE):
    """Load cached zeta zeros or compute them in parallel via mpmath."""
    if os.path.exists(cache_path):
        gammas = np.load(cache_path)
        if len(gammas) >= n_zeros:
            print(f"Loaded {n_zeros} cached zeros from {cache_path}")
            return gammas[:n_zeros]

    print(f"Computing first {n_zeros} exact zeta zeros (cached after first run)...")
    n_workers = max(1, (os.cpu_count() or 2))
    all_idx = list(range(1, n_zeros + 1))
    chunks = [all_idx[i::n_workers] for i in range(n_workers)]

    gammas = np.empty(n_zeros, dtype=float)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for chunk_idx, chunk_vals in zip(chunks, pool.map(_compute_zero_chunk, chunks)):
            for k, val in zip(chunk_idx, chunk_vals):
                gammas[k - 1] = val

    np.save(cache_path, gammas)
    print(f"Saved zeros to {cache_path}")
    return gammas


def exact_prime_count(xs):
    """Exact prime-counting staircase pi(x) on [0, 115]."""
    primes = np.array([
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127,
    ])
    return np.searchsorted(primes, xs, side="right").astype(float)


def J0_array(ys):
    """Smooth (non-zero) part of Riemann's J(y): li(y) - ln(2) + int_y^inf ..."""
    integrand = lambda t: 1.0 / (t * (t * t - 1.0) * np.log(t))
    tail, _ = quad(integrand, float(ys[-1]), np.inf)
    segs = np.array([quad(integrand, float(ys[i]), float(ys[i + 1]))[0] for i in range(len(ys) - 1)])
    integ = np.empty(len(ys), dtype=float)
    integ[-1] = tail
    integ[:-1] = tail + np.cumsum(segs[::-1])[::-1]
    return expi(np.log(ys)) - np.log(2.0) + integ


def riemann_starting_curve(xs):
    """Riemann's starting curve S(x) via Mobius inversion of J0."""
    res = np.zeros_like(xs, dtype=float)
    for n, mu in MOBIUS_TERMS:
        ys = xs ** (1.0 / n)
        res += (mu / n) * J0_array(ys)
    return res


def zero_wave_matrix(xs, sigmas, gammas):
    """
    Exact wave contribution of each conjugate pair (sigma +/- i*gamma) to pi(x).
    Uses -2 * Re(Ei(rho * ln(x)/n)) = +2 * Re(E1(-rho * ln(x)/n)).
    """
    lnx = np.log(xs)[None, :]
    rhos = (sigmas + 1j * gammas)[:, None]
    waves = np.zeros((len(gammas), len(xs)), dtype=float)
    for n, mu in MOBIUS_TERMS:
        waves += (mu / n) * (2.0 * np.real(exp1(-rhos * (lnx / n))))
    return waves


def build_gif():
    gammas = get_zeta_zeros(MAX_ZEROS, CACHE_FILE)

    # 0.1 spacing from x = 2 to 115 so every prime and x = 100.0 lands on an exact grid point
    xs = np.linspace(2.0, X_MAX, 1131)
    idx_100 = int(np.argmin(np.abs(xs - 100.0)))
    idx_75 = int(np.argmin(np.abs(xs - 75.0)))

    # Exact staircase starts at x = 0 (pi(x) = 0 for x < 2)
    xs_step = np.concatenate([[X_MIN], xs])
    pi_step = exact_prime_count(xs_step)

    print("Computing exact staircase, starting curve, and zero waves...")
    pi_exact = exact_prime_count(xs)
    S_vals = riemann_starting_curve(xs)
    li_offset = expi(np.log(xs)) - expi(np.log(2.0))

    # Actual zeros: all pairs on Re(s) = 0.5
    actual_waves = zero_wave_matrix(xs, np.full(MAX_ZEROS, 0.5), gammas)
    actual_cum = np.vstack([np.zeros(len(xs)), np.cumsum(actual_waves, axis=0)])

    # Hypothetical case: replace 1st pair (0.5 +/- i*g1) with TWO symmetric pairs
    # at Re(s) = 0.9 and Re(s) = 0.1; all remaining zeros stay on Re(s) = 0.5
    hyp_first = (
        zero_wave_matrix(xs, np.array([0.9]), gammas[:1])[0]
        + zero_wave_matrix(xs, np.array([0.1]), gammas[:1])[0]
    )
    hyp_waves = actual_waves.copy()
    hyp_waves[0] = hyp_first
    hyp_cum = np.vstack([np.zeros(len(xs)), np.cumsum(hyp_waves, axis=0)])

    # Sanity-check exact values at x = 100
    print(f"x=100 | Gauss Li(100): {li_offset[idx_100]:.2f} | Exact pi(100): {int(pi_exact[idx_100])}")
    for k in (0, 10, 100, 1000):
        if k <= MAX_ZEROS:
            print(
                f"x=100 | k={k:>4} | Actual: {S_vals[idx_100] + actual_cum[k, idx_100]:.2f} "
                f"| Hypothetical: {S_vals[idx_100] + hyp_cum[k, idx_100]:.2f}"
            )

    print("Rendering animation frames...")
    frames = []
    durations = []

    for k in FRAME_COUNTS:
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 5.85), dpi=130, sharey=True)
        fig.patch.set_facecolor("white")

        y_act = S_vals + actual_cum[k]
        y_hyp = S_vals + hyp_cum[k]

        panels = [
            (axL, y_act, "#2b5c8f", "Actual zeros (real part 0.5)"),
            (axR, y_hyp, "#a84a32", "Hypothetical zeros (1st at 0.9 & 0.1)"),
        ]

        for ax, y_curve, color, panel_title in panels:
            ax.set_facecolor("white")
            ax.grid(True, color="#e5e7eb", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.axvline(100, color="#cbd5e1", linestyle=":", linewidth=1.0, zorder=1)

            ax.plot(
                xs, li_offset, color="#64748b", linestyle="--",
                linewidth=1.4, label="Gauss's Li(x)", zorder=2,
            )
            ax.scatter(
                [100.0], [li_offset[idx_100]],
                color="#64748b", s=22, zorder=5,
            )
            ax.scatter(
                [100.0], [y_curve[idx_100]],
                color=color, s=22, zorder=5,
            )
            ax.annotate(
                "Gauss's Li(x)",
                xy=(75.0, li_offset[idx_75]),
                xytext=(41.0, 24.8),
                fontsize=8.3,
                color="#475569",
                fontweight="medium",
                arrowprops=dict(
                    arrowstyle="->",
                    color="#94a3b8",
                    linewidth=0.9,
                    shrinkA=2,
                    shrinkB=4,
                ),
                zorder=6,
            )

            ax.step(
                xs_step, pi_step, where="post", color="#1f2933",
                linewidth=1.5, label="Actual prime count π(x)", zorder=3,
            )
            curve_label = "Riemann starting curve" if k == 0 else "Riemann approximation"
            ax.plot(xs, y_curve, color=color, linewidth=1.7, label=curve_label, zorder=4)

            ax.set_xlim(X_MIN, X_MAX)
            ax.set_ylim(Y_MIN, Y_MAX)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_yticks([0, 5, 10, 15, 20, 25, 30, 35])
            ax.set_xlabel("Counting up to x", fontsize=10, color="#334155")
            ax.set_title(panel_title, fontsize=11.5, fontweight="bold", color=color, pad=8)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#cbd5e1")
            ax.spines["bottom"].set_color("#cbd5e1")

            callout = (
                f"At x = 100  (exact: 25)\n"
                f"Riemann: {y_curve[idx_100]:.2f}   |   Gauss Li(x): {li_offset[idx_100]:.2f}"
            )
            ax.text(
                0.03, 0.96,
                callout,
                transform=ax.transAxes,
                va="top",
                fontsize=9.0,
                color="#334155",
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="#f8fafc",
                    edgecolor="#cbd5e1",
                    linewidth=0.8,
                ),
                zorder=6,
            )
            ax.legend(
                loc="lower right",
                fontsize=8.2,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
                edgecolor="#cbd5e1",
            )

        axL.set_ylabel("Number of primes up to x", fontsize=10, color="#334155")

        if k == 0:
            label = "0 zeta zero corrections (Riemann's starting curve)"
        elif k == 1:
            label = "1 zeta zero correction"
        else:
            label = f"{k:,} zeta zero corrections"

        fig.suptitle(
            f"How zeta zeros rebuild the prime staircase  —  {label}",
            fontsize=13, fontweight="bold", color="#0f172a", y=0.97,
        )
        fig.text(
            0.5, 0.095,
            r"Gauss:   $\mathrm{Li}(x) = \int_2^x \frac{dt}{\ln t}$"
            r"      |      Zero-wave scale:   $\sim x^{\mathrm{Re}(\rho)} / \ln x$",
            ha="center", va="center", fontsize=9.0, color="#475569",
        )
        fig.text(
            0.5, 0.038,
            r"Riemann:   "
            r"$\pi(x) = \mathrm{Li}(x) - \frac{1}{2}\mathrm{Li}(x^{1/2}) - \frac{1}{3}\mathrm{Li}(x^{1/3})$"
            r" $+$ smaller known corrections "
            r"$- \sum_{\rho} \mathrm{li}(x^{\rho}) + \cdots$",
            ha="center", va="center", fontsize=8.8, color="#475569",
        )
        fig.tight_layout(rect=[0, 0.135, 1, 0.91])

        with io.BytesIO() as buf:
            fig.savefig(buf, format="png", dpi=130)
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
        durations.append(MILESTONE_HOLD_MS.get(k, DEFAULT_FRAME_MS))

    frames[0].save(
        OUTPUT_GIF,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Done! Wrote {OUTPUT_GIF} ({os.path.getsize(OUTPUT_GIF) / 1024:.1f} KB)")


if __name__ == "__main__":
    build_gif()
