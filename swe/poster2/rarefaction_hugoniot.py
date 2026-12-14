#!/usr/bin/env python3
"""Plot shallow-water integral/Hugoniot curves and a centered rarefaction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BURGUNDY = "#89121b"
BLUE = "#247ba0"
G = 1.0
H_STAR = 1.0
U_STAR = 0.0
H_RIGHT = 0.3


def integral_curve_1(depth: np.ndarray) -> np.ndarray:
    """First-family integral curve through (H_STAR, U_STAR), in (h, u)."""
    return U_STAR + 2.0 * np.sqrt(G) * (np.sqrt(H_STAR) - np.sqrt(depth))


def hugoniot_curve_1(depth: np.ndarray) -> np.ndarray:
    """First-family Rankine--Hugoniot locus through (H_STAR, U_STAR)."""
    factor = np.sqrt(G * (depth + H_STAR) / (2.0 * depth * H_STAR))
    return U_STAR - (depth - H_STAR) * factor


def make_figures(output: Path) -> tuple[Path, Path, Path, Path]:
    """Save the phase-plane and rarefaction plots as separate PDF/PNG files.

    ``output`` is a filename stem. The figures are saved as
    ``<stem>_phase_plane`` and ``<stem>_rarefaction``.
    """
    h = np.linspace(0.08, 2.0, 600)
    xi_left = U_STAR - np.sqrt(G * H_STAR)
    u_right = float(integral_curve_1(np.array([H_RIGHT]))[0])
    xi_right = u_right - np.sqrt(G * H_RIGHT)
    if xi_right <= xi_left:
        raise ValueError("The selected right state does not define a 1-rarefaction.")

    xi = np.linspace(xi_left - 0.2, xi_right + 0.2, 600)
    h_profile = np.empty_like(xi)
    u_profile = np.empty_like(xi)
    left = xi < xi_left
    fan = (xi >= xi_left) & (xi <= xi_right)
    right = xi > xi_right
    h_profile[left], u_profile[left] = H_STAR, U_STAR
    h_profile[fan] = (U_STAR + 2.0 * np.sqrt(G * H_STAR) - xi[fan]) ** 2 / (9.0 * G)
    u_profile[fan] = (U_STAR + 2.0 * np.sqrt(G * H_STAR) + 2.0 * xi[fan]) / 3.0
    h_profile[right], u_profile[right] = H_RIGHT, u_right

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "mathtext.fontset": "dejavuserif",
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "savefig.facecolor": "white",
        }
    )
    fig_phase, ax_phase = plt.subplots()

    ax_phase.plot(
        h,
        integral_curve_1(h),
        color=BLUE,
        linewidth=2.5,
        label=r"1-integral curve: $u+2\sqrt{gh}=\mathrm{const.}$",
    )
    ax_phase.plot(
        h,
        hugoniot_curve_1(h),
        color=BURGUNDY,
        linewidth=2.2,
        linestyle="--",
        label="1-family Hugoniot locus",
    )
    ax_phase.scatter(
        [H_STAR],
        [U_STAR],
        color="black",
        s=32,
        zorder=5,
        label=r"base state $(h_\ast,u_\ast)$",
    )
    ax_phase.axhline(
        U_STAR + 2.0 * np.sqrt(G * H_STAR),
        color=BLUE,
        linewidth=1,
        linestyle=":",
        alpha=0.75,
    )
    ax_phase.annotate(
        r"Integral curve tends to $u_\ast+2\sqrt{gh_\ast}$",
        xy=(0.12, U_STAR + 2.0 * np.sqrt(G * H_STAR) - 2 * np.sqrt(G * 0.12)),
        xytext=(0.36, 2.55),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1},
        color=BLUE,
        fontsize=9,
    )
    ax_phase.annotate(
        r"Curves are tangent at $(h_\ast,u_\ast)$"
        "\nand separate as $h$ decreases",
        xy=(0.72, float(hugoniot_curve_1(np.array([0.72]))[0])),
        xytext=(1.15, 1.55),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.0},
        fontsize=9,
        ha="center",
    )
    ax_phase.set(
        xlabel=r"Depth $h$",
        ylabel=r"Velocity $u$",
        title=r"Phase plane ($g=1$, $(h_\ast,u_\ast)=(1,0)$)",
        xlim=(0.08, 2.0),
        ylim=(-1.5, 3.4),
    )
    ax_phase.grid(color="0.88", linewidth=0.7)
    ax_phase.legend(loc="lower left", frameon=True, framealpha=0.95)

    fig_fan, ax_fan = plt.subplots(figsize=(6.4, 4.8))
    ax_fan.axvspan(
        xi_left, xi_right, color=BURGUNDY, alpha=0.09, label="rarefaction fan"
    )
    ax_fan.plot(
        xi,
        h_profile,
        color=BURGUNDY,
        linewidth=2.4,
        label=r"$h(\xi)$",
    )
    ax_fan.set_xlabel(r"Similarity coordinate $\xi=x/t$")
    ax_fan.set_ylabel(r"Depth $h$", color=BURGUNDY)
    ax_fan.tick_params(axis="y", labelcolor=BURGUNDY)
    ax_fan.set_title(r"Self-similar 1-rarefaction")
    ax_fan.set_xlim(xi[0], xi[-1])
    ax_fan.grid(color="0.88", linewidth=0.7)

    ax_velocity = ax_fan.twinx()
    ax_velocity.plot(
        xi,
        u_profile,
        color=BLUE,
        linewidth=2.4,
        label=r"$u(\xi)$",
    )
    ax_velocity.set_ylabel(r"Velocity $u$", color=BLUE)
    ax_velocity.tick_params(axis="y", labelcolor=BLUE)
    for edge, label in (
        (xi_left, r"$\lambda_1(h_{\mathrm{L}},u_{\mathrm{L}})$"),
        (xi_right, r"$\lambda_1(h_{\mathrm{R}},u_{\mathrm{R}})$"),
    ):
        ax_fan.axvline(edge, color="0.35", linestyle=":", linewidth=1.1)
        ax_fan.text(
            edge,
            1.025,
            label,
            transform=ax_fan.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    handles, labels = ax_fan.get_legend_handles_labels()
    velocity_handles, velocity_labels = ax_velocity.get_legend_handles_labels()
    ax_fan.legend(
        handles + velocity_handles,
        labels + velocity_labels,
        loc="lower right",
        frameon=True,
        framealpha=0.95,
    )
    ax_fan.text(
        0.03,
        0.96,
        rf"$(h_\mathrm{{L}},u_\mathrm{{L}})=(1,0)$, "
        rf"$(h_\mathrm{{R}},u_\mathrm{{R}})=({H_RIGHT:.1f},{u_right:.2f})$",
        transform=ax_fan.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9},
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    phase_stem = output.with_name(f"{output.name}_phase_plane")
    fan_stem = output.with_name(f"{output.name}_rarefaction")
    phase_paths = (phase_stem.with_suffix(".pdf"), phase_stem.with_suffix(".png"))
    fan_paths = (fan_stem.with_suffix(".pdf"), fan_stem.with_suffix(".png"))
    fig_phase.tight_layout()
    fig_fan.tight_layout()
    for fig, paths in ((fig_phase, phase_paths), (fig_fan, fan_paths)):
        fig.savefig(paths[0], bbox_inches="tight")
        fig.savefig(paths[1], dpi=220, bbox_inches="tight")
        plt.close(fig)
    return (*phase_paths, *fan_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figs/rarefaction_hugoniot"),
        help="output filename stem (default: figs/rarefaction_hugoniot)",
    )
    args = parser.parse_args()
    paths = make_figures(args.output)
    print("Saved " + ", ".join(map(str, paths)))


if __name__ == "__main__":
    main()
