"""Matplotlib plotting helpers for the PyQt5 application."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def create_placeholder_figure(message: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=11)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def plot_semblance_figure(
    depth: np.ndarray,
    selected_spr: np.ndarray,
    slowness_axis: np.ndarray,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 8), dpi=120)
    ax.imshow(
        selected_spr,
        aspect="auto",
        cmap="jet",
        extent=[
            slowness_axis[0],
            slowness_axis[-1],
            depth[-1] * 0.00254,
            depth[0] * 0.00254,
        ],
    )
    ax.set_xlabel("Slowness (us/ft)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("STC Semblance")
    fig.tight_layout()
    return fig


def plot_waveform_figure(wf_depth: np.ndarray, title: str = "Waveform") -> plt.Figure:
    if wf_depth.ndim == 1:
        wf_depth = wf_depth[np.newaxis, :]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)

    for idx in range(wf_depth.shape[0]):
        trace = wf_depth[idx].astype(float)
        scale = np.max(np.abs(trace)) + 1e-6
        normalized = trace / scale
        ax.plot(np.arange(normalized.shape[0]), normalized + idx, linewidth=1.0)

    ax.set_title(title)
    ax.set_xlabel("Time samples")
    ax.set_ylabel("Receiver")
    ax.grid(True, linewidth=0.4, alpha=0.4)
    fig.tight_layout()
    return fig


def plot_window_at_depth(
    wf_depth: np.ndarray,
    depth_m: float,
    windows: dict[str, tuple[int, int]],
) -> plt.Figure:
    wf = wf_depth.copy().astype(float)

    n_samples = wf.shape[-1]
    display_end = min(n_samples, 250)
    wf = wf[:, :display_end]

    p_low, p_high = np.percentile(wf, [2, 98])
    scale = max(abs(p_low), abs(p_high), 1e-8)
    wf = np.clip(wf / scale, -1.0, 1.0)

    n_receivers = wf.shape[0]
    fig, ax = plt.subplots(figsize=(9, max(3.5, n_receivers * 0.55)), dpi=130)

    ax.imshow(
        wf,
        cmap="seismic",
        aspect="auto",
        interpolation="bilinear",
        vmin=-1.0,
        vmax=1.0,
        extent=[-0.5, display_end - 0.5, n_receivers - 0.5, -0.5],
    )

    p_start, p_end = windows["p_window"]
    s_start, s_end = windows["s_window"]

    kw_p = dict(color="lime", linewidth=1.8, alpha=0.9)
    kw_s = dict(color="yellow", linewidth=1.8, alpha=0.9)

    ax.axvline(p_start, linestyle="--", label="P start", **kw_p)
    ax.axvline(p_end, linestyle="-", label="P end", **kw_p)
    ax.axvline(s_start, linestyle="--", label="S start", **kw_s)
    ax.axvline(s_end, linestyle="-", label="S end", **kw_s)

    ax.set_xlim(-0.5, display_end - 0.5)
    ax.set_ylim(n_receivers - 0.5, -0.5)
    ax.set_title(f"Wave Windows - Depth {depth_m:.2f} m", fontsize=10, pad=6)
    ax.set_xlabel("Time samples", fontsize=9)
    ax.set_ylabel("Receiver", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.55, edgecolor="none")

    fig.tight_layout(pad=1.0)
    return fig


def plot_velocity_picking_figure(depth: np.ndarray, vp: np.ndarray, vs: np.ndarray) -> plt.Figure:
    depth_m = depth * 0.00254
    fig, ax = plt.subplots(figsize=(5, 6), dpi=120)

    ax.plot(vp, depth_m, color="blue", label="Vp (SPR4)")
    ax.plot(vs, depth_m, color="red", label="Vs (SPR4)")
    ax.invert_yaxis()
    ax.set_xlabel("Velocity (ft/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Velocity from SPR4")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_velocity_comparison_figure(
    depth: np.ndarray,
    vp_tool: np.ndarray,
    vs_tool: np.ndarray,
    vp_spr: np.ndarray,
    vs_spr: np.ndarray,
) -> plt.Figure:
    depth_m = depth * 0.00254
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), dpi=120, sharey=True)

    axes[0].plot(vp_tool, depth_m, "k-", linewidth=1.2, label="DTCO")
    axes[0].plot(vp_spr, depth_m, "r--", linewidth=1.2, label="SPR4")
    axes[0].set_xlabel("Velocity (ft/s)", fontsize=9)
    axes[0].set_title("P-wave", fontsize=10)
    axes[0].invert_yaxis()
    axes[0].grid(True, linewidth=0.5)
    axes[0].legend(fontsize=8)

    axes[1].plot(vs_tool, depth_m, "k-", linewidth=1.2, label="DTSM")
    axes[1].plot(vs_spr, depth_m, "b--", linewidth=1.2, label="SPR4")
    axes[1].set_xlabel("Velocity (ft/s)", fontsize=9)
    axes[1].set_title("S-wave", fontsize=10)
    axes[1].grid(True, linewidth=0.5)
    axes[1].legend(fontsize=8)

    axes[0].set_ylabel("Depth (m)", fontsize=9)

    for ax in axes:
        ax.tick_params(labelsize=8)

    fig.tight_layout()
    return fig
