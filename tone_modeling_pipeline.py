from __future__ import annotations

import argparse
import math
import re
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


FRAME_SHIFT_SECONDS = 0.01


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def load_pitch_tracks(zip_path: str | Path = "Pitch.zip") -> dict[str, np.ndarray]:
    """Load pitch tracks from Pitch.zip. Values are Hz, with 0 marking unvoiced frames."""
    zip_path = Path(zip_path)
    tracks: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(
            [name for name in archive.namelist() if name.startswith("Pitch/") and name.endswith(".txt")],
            key=natural_key,
        )
        for name in names:
            values = [
                float(line.strip())
                for line in archive.read(name).decode("utf-8").splitlines()
                if line.strip()
            ]
            tracks[name] = np.asarray(values, dtype=float)
    return tracks


def parse_k_values(path: str | Path = "k_values.txt") -> pd.DataFrame:
    """Parse voiced segment boundaries and polynomial-piece counts from k_values.txt."""
    rows: list[dict[str, object]] = []
    current_file: str | None = None

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Pitch/") and stripped.endswith(".txt"):
            current_file = stripped
            continue
        if stripped.lower().startswith("segment"):
            continue
        if current_file is None:
            continue
        parts = stripped.split()
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        segment, start, end, k_est, k_used = map(int, parts[:5])
        rows.append(
            {
                "file": current_file,
                "segment": segment,
                "start_frame": start,
                "end_frame": end,
                "k_est": k_est,
                "k_used": k_used,
            }
        )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["start_s"] = frame["start_frame"] * FRAME_SHIFT_SECONDS
        frame["end_s"] = frame["end_frame"] * FRAME_SHIFT_SECONDS
        frame["duration_s"] = (frame["end_frame"] - frame["start_frame"] + 1) * FRAME_SHIFT_SECONDS
    return frame


def pitch_to_semitones(track_hz: np.ndarray, reference_hz: float | None = None) -> tuple[np.ndarray, float]:
    """Convert Hz into speaker-normalized semitone deviation from an utterance reference."""
    track_hz = np.asarray(track_hz, dtype=float)
    voiced = track_hz > 0
    normalized = np.full(track_hz.shape, np.nan, dtype=float)

    if reference_hz is None:
        if voiced.any():
            reference_hz = float(np.nanmedian(track_hz[voiced]))
        else:
            reference_hz = math.nan

    if voiced.any() and reference_hz and np.isfinite(reference_hz) and reference_hz > 0:
        normalized[voiced] = 12.0 * np.log2(track_hz[voiced] / reference_hz)
    return normalized, float(reference_hz)


def interpolate_missing(values: np.ndarray) -> np.ndarray:
    """Fill NaN values inside a contour so polynomial fitting has contiguous samples."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values.copy()
    valid = np.isfinite(values)
    if valid.sum() == 0:
        return np.zeros_like(values, dtype=float)
    if valid.sum() == 1:
        return np.full_like(values, values[valid][0], dtype=float)
    x = np.arange(len(values))
    return np.interp(x, x[valid], values[valid])


def _fit_local_polynomial(values: np.ndarray, start: int, end: int, degree: int) -> tuple[float, np.ndarray]:
    segment = interpolate_missing(values[start : end + 1])
    degree = max(0, min(int(degree), len(segment) - 1))
    x = np.linspace(0.0, 1.0, len(segment))
    coeffs = np.polyfit(x, segment, degree)
    predicted = np.polyval(coeffs, x)
    error = float(np.sum((segment - predicted) ** 2))
    return error, predicted


def piecewise_polynomial_dp(values: np.ndarray, k: int, degree: int = 1) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Paper-inspired DP segmented polynomial fit minimizing within-segment SSE.

    This implements the dynamic-programming segmented least-squares core used for
    pitch stylization. It fits fixed-order polynomial pieces and chooses the
    minimum-SSE boundaries. The original paper additionally enforces continuity at
    boundaries; for analysis and visualization this implementation keeps the
    simpler unconstrained segmented fit, which is stable and easy to inspect.
    """
    values = interpolate_missing(np.asarray(values, dtype=float))
    n = len(values)
    if n == 0:
        return values.copy(), []

    min_len = max(2, int(degree) + 1)
    k = max(1, min(int(k), max(1, n // min_len)))
    if k == 1 or n < 2 * min_len:
        _, predicted = _fit_local_polynomial(values, 0, n - 1, degree)
        return predicted, [(0, n - 1)]

    costs = np.full((n, n), np.inf, dtype=float)
    predictions: dict[tuple[int, int], np.ndarray] = {}
    for start in range(n):
        for end in range(start + min_len - 1, n):
            error, predicted = _fit_local_polynomial(values, start, end, degree)
            costs[start, end] = error
            predictions[(start, end)] = predicted

    dp = np.full((k + 1, n), np.inf, dtype=float)
    back = np.full((k + 1, n), -1, dtype=int)

    for end in range(min_len - 1, n):
        dp[1, end] = costs[0, end]

    for pieces in range(2, k + 1):
        min_end = pieces * min_len - 1
        for end in range(min_end, n):
            split_min = (pieces - 1) * min_len - 1
            split_max = end - min_len
            best_score = np.inf
            best_split = -1
            for split in range(split_min, split_max + 1):
                score = dp[pieces - 1, split] + costs[split + 1, end]
                if score < best_score:
                    best_score = score
                    best_split = split
            dp[pieces, end] = best_score
            back[pieces, end] = best_split

    if not np.isfinite(dp[k, n - 1]):
        _, predicted = _fit_local_polynomial(values, 0, n - 1, degree)
        return predicted, [(0, n - 1)]

    boundaries: list[tuple[int, int]] = []
    end = n - 1
    for pieces in range(k, 1, -1):
        split = int(back[pieces, end])
        boundaries.append((split + 1, end))
        end = split
    boundaries.append((0, end))
    boundaries.reverse()

    stylized = np.empty(n, dtype=float)
    for start, end in boundaries:
        stylized[start : end + 1] = predictions[(start, end)]
    return stylized, boundaries


def stylize_track(
    normalized_track: np.ndarray,
    segment_rows: pd.DataFrame,
    degree: int = 1,
) -> tuple[np.ndarray, dict[int, list[tuple[int, int]]]]:
    stylized = np.full_like(normalized_track, np.nan, dtype=float)
    boundary_map: dict[int, list[tuple[int, int]]] = {}

    for row in segment_rows.itertuples(index=False):
        start = int(row.start_frame)
        end = int(row.end_frame)
        if start < 0 or end >= len(normalized_track) or end < start:
            continue
        local = normalized_track[start : end + 1]
        predicted, boundaries = piecewise_polynomial_dp(local, int(row.k_used), degree=degree)
        stylized[start : end + 1] = predicted
        boundary_map[int(row.segment)] = [(start + left, start + right) for left, right in boundaries]

    return stylized, boundary_map


def classify_tone(
    segment_values: np.ndarray,
    duration_s: float,
    movement_threshold: float = 0.16,
    level_reference: float = 0.0,
) -> str:
    """Classify a stylized syllable/segment into h, l, r, f, or d."""
    valid = segment_values[np.isfinite(segment_values)]
    if len(valid) < 2 or duration_s <= 0:
        return "d"

    start_value = float(valid[0])
    end_value = float(valid[-1])
    delta = end_value - start_value
    slope = delta / duration_s
    slope_threshold = movement_threshold / duration_s

    if slope > slope_threshold:
        return "r"
    if slope < -slope_threshold:
        return "f"
    return "h" if float(np.nanmean(valid)) >= level_reference else "l"


def _safe_stat(values: np.ndarray, fn, default: float = math.nan) -> float:
    valid = values[np.isfinite(values)]
    if len(valid) == 0:
        return default
    return float(fn(valid))


def extract_segment_features(
    tracks: dict[str, np.ndarray],
    k_values: pd.DataFrame,
    degree: int = 1,
    movement_threshold: float = 0.16,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    rows: list[dict[str, object]] = []
    normalized_tracks: dict[str, np.ndarray] = {}
    stylized_tracks: dict[str, np.ndarray] = {}

    for file_name, track in tracks.items():
        normalized, reference_hz = pitch_to_semitones(track)
        normalized_tracks[file_name] = normalized
        file_segments = k_values[k_values["file"] == file_name].sort_values("segment")
        stylized, _ = stylize_track(normalized, file_segments, degree=degree)
        stylized_tracks[file_name] = stylized

        for row in file_segments.itertuples(index=False):
            start = int(row.start_frame)
            end = int(row.end_frame)
            local_raw = track[start : end + 1]
            local = stylized[start : end + 1]
            voiced_fraction = float(np.mean(local_raw > 0)) if len(local_raw) else 0.0
            valid = local[np.isfinite(local)]
            duration_s = float(row.duration_s)
            tone = classify_tone(local, duration_s, movement_threshold=movement_threshold)
            start_value = float(valid[0]) if len(valid) else math.nan
            end_value = float(valid[-1]) if len(valid) else math.nan
            delta = end_value - start_value if len(valid) else math.nan
            slope = delta / duration_s if len(valid) and duration_s > 0 else math.nan

            rows.append(
                {
                    "file": file_name,
                    "segment": int(row.segment),
                    "start_frame": start,
                    "end_frame": end,
                    "start_s": float(row.start_s),
                    "end_s": float(row.end_s),
                    "duration_s": duration_s,
                    "k_est": int(row.k_est),
                    "k_used": int(row.k_used),
                    "reference_hz": reference_hz,
                    "voiced_fraction": voiced_fraction,
                    "tone": tone,
                    "start_st": start_value,
                    "end_st": end_value,
                    "delta_st": delta,
                    "slope_st_per_s": slope,
                    "mean_st": _safe_stat(local, np.nanmean),
                    "median_st": _safe_stat(local, np.nanmedian),
                    "min_st": _safe_stat(local, np.nanmin),
                    "max_st": _safe_stat(local, np.nanmax),
                    "range_st": _safe_stat(local, lambda x: np.nanmax(x) - np.nanmin(x)),
                }
            )

    segment_features = pd.DataFrame(rows)
    if not segment_features.empty:
        segment_features = add_pitch_prominence(segment_features)
    return segment_features, normalized_tracks, stylized_tracks


def add_pitch_prominence(segment_features: pd.DataFrame, quantile: float = 0.80) -> pd.DataFrame:
    """Add a pitch-only prominence proxy; real prominence should also use energy/duration."""
    frame = segment_features.copy()
    components = ["max_st", "range_st", "delta_st", "slope_st_per_s", "duration_s"]
    for column in components:
        values = frame[column].astype(float)
        center = values.median()
        spread = values.mad() if hasattr(values, "mad") else np.mean(np.abs(values - center))
        if not np.isfinite(spread) or spread == 0:
            spread = values.std(ddof=0)
        if not np.isfinite(spread) or spread == 0:
            spread = 1.0
        frame[f"z_{column}"] = (values - center) / spread

    frame["pitch_prominence_score"] = (
        0.35 * frame["z_max_st"]
        + 0.25 * frame["z_range_st"]
        + 0.20 * frame["z_delta_st"].abs()
        + 0.10 * frame["z_slope_st_per_s"].abs()
        + 0.10 * frame["z_duration_s"]
    )
    cutoff = float(frame["pitch_prominence_score"].quantile(quantile))
    frame["pitch_prominent"] = frame["pitch_prominence_score"] >= cutoff
    return frame


def build_utterance_representations(segment_features: pd.DataFrame) -> pd.DataFrame:
    """Create one compact speaker-independent representation per pitch file."""
    rows: list[dict[str, object]] = []
    tone_inventory = ["h", "l", "r", "f"]

    for file_name, group in segment_features.groupby("file", sort=False):
        row: dict[str, object] = {
            "file": file_name,
            "num_segments": int(len(group)),
            "mean_duration_s": float(group["duration_s"].mean()),
            "mean_k_used": float(group["k_used"].mean()),
            "mean_pitch_prominence": float(group["pitch_prominence_score"].mean()),
            "prominent_fraction": float(group["pitch_prominent"].mean()),
            "mean_range_st": float(group["range_st"].mean()),
            "mean_abs_delta_st": float(group["delta_st"].abs().mean()),
        }
        tones = group["tone"].tolist()
        for tone in tone_inventory:
            row[f"tone_{tone}_fraction"] = float((group["tone"] == tone).mean())
        transitions = list(zip(tones, tones[1:]))
        denom = max(1, len(transitions))
        for first in tone_inventory:
            for second in tone_inventory:
                row[f"transition_{first}{second}_fraction"] = transitions.count((first, second)) / denom
        rows.append(row)

    return pd.DataFrame(rows)


def numeric_matrix(frame: pd.DataFrame, columns: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    selected = [column for column in columns if column in frame.columns]
    matrix = frame[selected].astype(float).to_numpy()
    medians = np.nanmedian(matrix, axis=0)
    row_idx, col_idx = np.where(~np.isfinite(matrix))
    if len(row_idx):
        matrix[row_idx, col_idx] = medians[col_idx]
    return matrix, selected


def standardize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=0)
    std[std == 0] = 1.0
    return (matrix - mean) / std, mean, std


def pca_projection(matrix: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    standardized, _, _ = standardize(matrix)
    _, singular_values, vt = np.linalg.svd(standardized, full_matrices=False)
    projected = standardized @ vt[:n_components].T
    eigenvalues = singular_values**2 / max(1, len(standardized) - 1)
    explained = eigenvalues / eigenvalues.sum() if eigenvalues.sum() else eigenvalues
    return projected, explained[:n_components]


def try_tsne_projection(matrix: np.ndarray, random_state: int = 7) -> tuple[np.ndarray | None, str]:
    try:
        from sklearn.manifold import TSNE
    except Exception:
        return None, "scikit-learn is not installed. Install it with: python3 -m pip install scikit-learn"

    standardized, _, _ = standardize(matrix)
    perplexity = min(30, max(5, (len(standardized) - 1) // 3))
    projection = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    ).fit_transform(standardized)
    return projection, f"t-SNE completed with perplexity={perplexity}."


def dataset_summary(tracks: dict[str, np.ndarray], k_values: pd.DataFrame) -> dict[str, object]:
    lengths = np.asarray([len(track) for track in tracks.values()], dtype=float)
    voiced = np.concatenate([track[track > 0] for track in tracks.values() if np.any(track > 0)])
    return {
        "pitch_files": len(tracks),
        "total_frames": int(lengths.sum()),
        "total_seconds": float(lengths.sum() * FRAME_SHIFT_SECONDS),
        "mean_frames_per_file": float(lengths.mean()) if len(lengths) else 0.0,
        "voiced_frames": int(len(voiced)),
        "voiced_seconds": float(len(voiced) * FRAME_SHIFT_SECONDS),
        "pitch_min_hz": float(np.min(voiced)) if len(voiced) else math.nan,
        "pitch_p05_hz": float(np.quantile(voiced, 0.05)) if len(voiced) else math.nan,
        "pitch_median_hz": float(np.median(voiced)) if len(voiced) else math.nan,
        "pitch_p95_hz": float(np.quantile(voiced, 0.95)) if len(voiced) else math.nan,
        "pitch_max_hz": float(np.max(voiced)) if len(voiced) else math.nan,
        "segments": int(len(k_values)),
        "k_distribution": k_values["k_used"].value_counts().sort_index().to_dict() if not k_values.empty else {},
    }


def run_pipeline(
    pitch_zip: str | Path = "Pitch.zip",
    k_values_path: str | Path = "k_values.txt",
    output_dir: str | Path = "outputs",
    degree: int = 1,
    movement_threshold: float = 0.16,
    make_plots: bool = True,
) -> dict[str, object]:
    tracks = load_pitch_tracks(pitch_zip)
    k_values = parse_k_values(k_values_path)
    segments, normalized_tracks, stylized_tracks = extract_segment_features(
        tracks,
        k_values,
        degree=degree,
        movement_threshold=movement_threshold,
    )
    utterances = build_utterance_representations(segments)

    segment_feature_columns = [
        "duration_s",
        "k_used",
        "voiced_fraction",
        "start_st",
        "end_st",
        "delta_st",
        "slope_st_per_s",
        "mean_st",
        "range_st",
        "pitch_prominence_score",
    ]
    segment_matrix, used_segment_columns = numeric_matrix(segments, segment_feature_columns)
    segment_pca, segment_explained = pca_projection(segment_matrix)
    segments_with_pca = segments.copy()
    segments_with_pca["pc1"] = segment_pca[:, 0]
    segments_with_pca["pc2"] = segment_pca[:, 1]

    utterance_feature_columns = [
        column
        for column in utterances.columns
        if column != "file" and pd.api.types.is_numeric_dtype(utterances[column])
    ]
    utterance_matrix, used_utterance_columns = numeric_matrix(utterances, utterance_feature_columns)
    utterance_pca, utterance_explained = pca_projection(utterance_matrix)
    utterances_with_pca = utterances.copy()
    utterances_with_pca["pc1"] = utterance_pca[:, 0]
    utterances_with_pca["pc2"] = utterance_pca[:, 1]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    segments_with_pca.to_csv(output_dir / "segment_features.csv", index=False)
    utterances_with_pca.to_csv(output_dir / "utterance_representations.csv", index=False)

    plot_paths: list[str] = []
    if make_plots:
        plot_paths = make_diagnostic_plots(
            output_dir,
            tracks,
            normalized_tracks,
            stylized_tracks,
            segments_with_pca,
            utterances_with_pca,
            k_values,
            segment_matrix,
        )

    return {
        "summary": dataset_summary(tracks, k_values),
        "segments": segments_with_pca,
        "utterances": utterances_with_pca,
        "segment_feature_columns": used_segment_columns,
        "utterance_feature_columns": used_utterance_columns,
        "segment_pca_explained": segment_explained,
        "utterance_pca_explained": utterance_explained,
        "plot_paths": plot_paths,
    }


def make_diagnostic_plots(
    output_dir: Path,
    tracks: dict[str, np.ndarray],
    normalized_tracks: dict[str, np.ndarray],
    stylized_tracks: dict[str, np.ndarray],
    segments: pd.DataFrame,
    utterances: pd.DataFrame,
    k_values: pd.DataFrame,
    segment_matrix: np.ndarray,
) -> list[str]:
    import matplotlib.pyplot as plt

    plot_paths: list[str] = []
    tone_colors = {"h": "#2f70b7", "l": "#6a8f3a", "r": "#d2842f", "f": "#b83a4b", "d": "#777777"}

    fig, axis = plt.subplots(figsize=(7, 4.5))
    k_counts = k_values["k_used"].value_counts().sort_index()
    axis.bar(k_counts.index.astype(str), k_counts.values, color="#2f6f73")
    axis.set_title("Stylization complexity by K_used")
    axis.set_xlabel("K_used polynomial pieces")
    axis.set_ylabel("Number of regions")
    axis.grid(axis="y", alpha=0.25)
    path = output_dir / "k_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(path))

    example_file = next(iter(tracks))
    time = np.arange(len(tracks[example_file])) * FRAME_SHIFT_SECONDS
    fig, axis = plt.subplots(figsize=(11, 4))
    axis.plot(time, normalized_tracks[example_file], color="#7c8a99", linewidth=1.2, label="normalized pitch")
    axis.plot(time, stylized_tracks[example_file], color="#c43d30", linewidth=2.2, label="stylized pitch")
    axis.set_title(f"Pitch stylization example: {example_file}")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Semitone deviation from utterance median")
    axis.legend(loc="best")
    axis.grid(alpha=0.25)
    path = output_dir / "example_stylization.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(path))

    fig, axis = plt.subplots(figsize=(7, 4.5))
    tone_counts = segments["tone"].value_counts().reindex(["h", "l", "r", "f", "d"]).dropna()
    axis.bar(tone_counts.index, tone_counts.values, color=[tone_colors.get(tone, "#777777") for tone in tone_counts.index])
    axis.set_title("Estimated tone label distribution")
    axis.set_xlabel("Tone label")
    axis.set_ylabel("Number of regions")
    axis.grid(axis="y", alpha=0.25)
    path = output_dir / "tone_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(path))

    fig, axis = plt.subplots(figsize=(8, 4.8))
    axis.hist(
        segments.loc[~segments["pitch_prominent"], "pitch_prominence_score"],
        bins=32,
        alpha=0.75,
        color="#7c8a99",
        label="not prominent",
    )
    axis.hist(
        segments.loc[segments["pitch_prominent"], "pitch_prominence_score"],
        bins=16,
        alpha=0.85,
        color="#b63f32",
        label="pitch prominent",
    )
    axis.set_title("Pitch-prominence score distribution")
    axis.set_xlabel("Pitch-prominence score")
    axis.set_ylabel("Number of regions")
    axis.legend(loc="best")
    axis.grid(axis="y", alpha=0.25)
    path = output_dir / "pitch_prominence_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(path))

    fig, axis = plt.subplots(figsize=(7, 5))
    for tone, group in segments.groupby("tone"):
        axis.scatter(group["pc1"], group["pc2"], s=18, alpha=0.72, label=tone, color=tone_colors.get(tone, "#777777"))
    axis.set_title("Segment representation: PCA")
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.legend(title="Tone", loc="best")
    axis.grid(alpha=0.25)
    path = output_dir / "segment_pca.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(path))

    fig, axis = plt.subplots(figsize=(7, 5))
    scatter = axis.scatter(
        utterances["pc1"],
        utterances["pc2"],
        s=28,
        alpha=0.78,
        c=utterances["prominent_fraction"],
        cmap="viridis",
    )
    axis.set_title("Utterance representation: PCA")
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.grid(alpha=0.25)
    colorbar = fig.colorbar(scatter, ax=axis)
    colorbar.set_label("Prominent fraction")
    path = output_dir / "utterance_pca.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    plot_paths.append(str(path))

    tsne_projection, message = try_tsne_projection(segment_matrix)
    if tsne_projection is not None:
        fig, axis = plt.subplots(figsize=(7, 5))
        for tone in sorted(segments["tone"].unique()):
            mask = segments["tone"] == tone
            axis.scatter(
                tsne_projection[mask, 0],
                tsne_projection[mask, 1],
                s=18,
                alpha=0.72,
                label=tone,
                color=tone_colors.get(tone, "#777777"),
            )
        axis.set_title("Segment representation: t-SNE")
        axis.set_xlabel("t-SNE 1")
        axis.set_ylabel("t-SNE 2")
        axis.legend(title="Tone", loc="best")
        axis.grid(alpha=0.25)
        path = output_dir / "segment_tsne.png"
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        plot_paths.append(str(path))
    else:
        (output_dir / "segment_tsne_skipped.txt").write_text(message + "\n", encoding="utf-8")

    return plot_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the tone modeling pipeline on local pitch contours.")
    parser.add_argument("--pitch-zip", default="Pitch.zip")
    parser.add_argument("--k-values", default="k_values.txt")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--degree", default=1, type=int)
    parser.add_argument(
        "--movement-threshold",
        default=0.16,
        type=float,
        help="Minimum normalized pitch change used by the h/l/r/f tone rules.",
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    result = run_pipeline(
        pitch_zip=args.pitch_zip,
        k_values_path=args.k_values,
        output_dir=args.output_dir,
        degree=args.degree,
        movement_threshold=args.movement_threshold,
        make_plots=not args.no_plots,
    )
    print("Dataset summary")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")
    print(f"Segment PCA explained variance: {result['segment_pca_explained']}")
    print(f"Utterance PCA explained variance: {result['utterance_pca_explained']}")
    print(f"Wrote outputs to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
