"""Business logic for the monopole/dipole desktop workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sonic_dashboard.processing.semblance_processing import build_slowness_axis


@dataclass
class FrameAnalysis:
    depth: np.ndarray | None
    waveform: np.ndarray | None
    spr2: np.ndarray | None
    spr4: np.ndarray | None
    slowness: np.ndarray | None
    dtco: np.ndarray | None
    dtsm: np.ndarray | None


def _normalize_key(value: str) -> str:
    return "".join(ch for ch in str(value).upper() if ch.isalnum())


def _get_optional_channel(frame_data: dict, *candidates: str) -> np.ndarray | None:
    channels = frame_data.get("channels", {})
    normalized_candidates = {_normalize_key(name) for name in candidates}

    for name, value in channels.items():
        if _normalize_key(name) in normalized_candidates:
            return value

    return None


def resolve_window_data(
    data: dict,
    selected_frame: str | None,
) -> dict[str, np.ndarray] | None:
    if all(key in data for key in ("depth", "pwf2", "t1r2", "t2r2")):
        return {
            "depth": data["depth"],
            "pwf2": data["pwf2"],
            "t1r2": data["t1r2"],
            "t2r2": data["t2r2"],
        }

    if not selected_frame:
        return None

    frame_data = data.get("frames", {}).get(selected_frame)
    if frame_data is None:
        return None

    return {
        "depth": frame_data.get("depth"),
        "pwf2": frame_data.get("waveforms", {}).get("PWF2"),
        "t1r2": _get_optional_channel(frame_data, "T1R2"),
        "t2r2": _get_optional_channel(frame_data, "T2R2"),
    }


def build_windows(data: dict[str, np.ndarray], dt: float = 1e-6) -> dict[str, tuple[int, int]]:
    """Build global P- and S-wave windows from median picks."""
    pwf2 = np.asarray(data["pwf2"])
    t1r2 = np.asarray(data["t1r2"])
    t2r2 = np.asarray(data["t2r2"])

    if pwf2.ndim != 3:
        raise ValueError("Expected PWF2 shape (depth, receivers, samples).")

    n_samples = pwf2.shape[-1]

    p_pick = float(np.nanmedian(t1r2))
    s_pick = float(np.nanmedian(t2r2))

    p_center = int(np.round(p_pick / dt))
    s_center = int(np.round(s_pick / dt))

    p_start = max(0, p_center - 20)
    p_end = min(n_samples - 1, p_center + 60)
    s_start = max(0, s_center - 20)
    s_end = min(n_samples - 1, s_center + 80)

    return {
        "p_window": (p_start, p_end),
        "s_window": (s_start, s_end),
    }


def extract_velocity_from_spr4(depth: np.ndarray, spr4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_rows, n_slowness = spr4.shape
    slowness = np.linspace(40, 240, n_slowness)

    vp = np.zeros(n_rows)
    vs = np.zeros(n_rows)

    for idx in range(n_rows):
        row = spr4[idx]

        mask_p = (slowness >= 40) & (slowness <= 90)
        idx_p = np.argmax(row[mask_p])
        p_slow = slowness[mask_p][idx_p]

        mask_s = (slowness >= 90) & (slowness <= 220)
        idx_s = np.argmax(row[mask_s])
        s_slow = slowness[mask_s][idx_s]

        vp[idx] = 1e6 / p_slow
        vs[idx] = 1e6 / s_slow

    return vp, vs


def extract_velocity_improved(
    spr4: np.ndarray,
    dtco: np.ndarray,
    dtsm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    del dtco, dtsm
    depth_placeholder = np.arange(spr4.shape[0])
    return extract_velocity_from_spr4(depth_placeholder, spr4)


def get_frame_analysis(data: dict, selected_frame: str) -> FrameAnalysis:
    frame_data = data["frames"][selected_frame]

    return FrameAnalysis(
        depth=frame_data.get("depth"),
        waveform=frame_data.get("waveforms", {}).get("PWF2"),
        spr2=frame_data.get("semblance", {}).get("SPR2"),
        spr4=frame_data.get("semblance", {}).get("SPR4"),
        slowness=frame_data.get("slowness"),
        dtco=frame_data.get("channels", {}).get("DTCO"),
        dtsm=frame_data.get("channels", {}).get("DTSM"),
    )


def nearest_depth_index(depth: np.ndarray, selected_depth: float) -> int:
    return int(np.argmin(np.abs(depth - selected_depth)))


def depth_bounds(depth: np.ndarray) -> tuple[float, float, float]:
    return float(depth.min()), float(depth.max()), float(depth[len(depth) // 2])


def get_semblance_data(
    depth: np.ndarray,
    spr2: np.ndarray | None,
    spr4: np.ndarray | None,
    slowness: np.ndarray | None,
    semblance_label: str,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    if "SPR4" in semblance_label:
        selected_spr = spr4
        wave_label = "P-wave semblance"
    else:
        selected_spr = spr2
        wave_label = "S-wave semblance"

    if selected_spr is None:
        return None, None, f"{wave_label} not available"

    if selected_spr.shape[0] != depth.shape[0]:
        return None, None, "Shape mismatch between selected semblance and depth data."

    slowness_axis = build_slowness_axis(selected_spr, slowness)
    return selected_spr, slowness_axis, None
