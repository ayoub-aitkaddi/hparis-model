# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Reproducible v7 blend combining full-model scorers for live evaluation.

Standardises each component model's predictions per axis using fixed reference
moments computed once on unlabelled test predictions, combines them with
per-axis weights, optionally adds a per-language standardised `log_n_words`
term, and rescales to the pooled component mean and spread clipped to [0, 1].

    python -m hparis.v7_blend build --out models/v7_blend.joblib
    python -m hparis.live_predict --model models/v7_blend.joblib --nrows 10000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hparis import config
from hparis.ensemble_text import _language

VALENCE, AROUSAL = config.TARGETS
BLEND_FILE = config.MODELS_DIR / "v7_blend.joblib"
DEFAULT_V5_PATH = config.MODELS_DIR / "ensemble_v5_candidate.joblib"
DEFAULT_V6_PATH = config.MODELS_DIR / "ensemble_v6.joblib"
DEFAULT_MIMIC_PATH = config.MODELS_DIR / "v7_mimic.joblib"

# Reference moments (mean, std) computed once on the full unlabelled test predictions.
DEFAULT_REF_STATS: dict[str, dict[str, tuple[float, float]]] = {
    VALENCE: {
        "v5": (0.49932080433863757, 0.09134286181487354),
        "v6": (0.49739473279436164, 0.08837437793093358),
        "mimic": (0.49822804649201446, 0.0897176135931574),
    },
    AROUSAL: {
        "v5": (0.5128544615044858, 0.06561790640602495),
        "v6": (0.515640835934326, 0.066196245174217),
        "mimic": (0.5103031755808012, 0.06765819048147693),
    },
}

DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    VALENCE: {"v5": 0.5, "mimic": 0.5},
    AROUSAL: {"v6": 0.5, "mimic": 0.5},
}

# Spread of the weighted z-score sum so the blended score has unit variance before rescaling.
DEFAULT_Z_STD: dict[str, float] = {
    VALENCE: 0.9380398155161283,
    AROUSAL: 0.9228169041363206,
}

# Pooled component mean and std per axis.
DEFAULT_OUTPUT_SCALE: dict[str, tuple[float, float]] = {
    VALENCE: (0.498774425415326, 0.09053023770401547),
    AROUSAL: (0.5129720057575635, 0.06692721782784697),
}

DEFAULT_LENGTH_WEIGHT: dict[str, float] = {
    VALENCE: 0.0,
    AROUSAL: 0.0,
}

# Reference (mean, std) of log_n_words per language on the unlabelled test speeches.
DEFAULT_LENGTH_STATS: dict[str, tuple[float, float]] = {
    "en": (3.9785507728879543, 1.1492628856939584),
    "fr": (3.123571783337704, 1.4010522488459203),
}


@dataclass
class V7Blend:
    """Standardise-and-blend wrapper over full-model scorers.

    Attributes:
        models: Mapping from component name to a fitted scorer exposing
            `required_columns()` and `predict(df)`.
        weights: Per-target mapping `{component_name: weight}`.
        ref_stats: Per-target mapping `{component_name: (mean, std)}` used to
            standardise each component's raw prediction.
        output_scale: Per-target `(mean, std)` applied after blending.
        z_std: Per-target reference standard deviation of the weighted z-score sum.
        length_weight: Optional per-target weight for per-language standardised
            `log_n_words` (zero by default).
        length_stats: Per-language `(mean, std)` for `log_n_words`.
    """

    models: dict[str, object] = field(default_factory=dict)
    weights: dict[str, dict[str, float]] = field(default_factory=dict)
    ref_stats: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    output_scale: dict[str, tuple[float, float]] = field(default_factory=dict)
    z_std: dict[str, float] = field(default_factory=dict)
    length_weight: dict[str, float] = field(default_factory=dict)
    length_stats: dict[str, tuple[float, float]] = field(default_factory=dict)

    def active_models(self) -> list[str]:
        """Return component names with a non-zero weight on at least one axis."""
        seen: list[str] = []
        for target in config.TARGETS:
            for name, weight in self.weights.get(target, {}).items():
                if weight != 0.0 and name not in seen:
                    seen.append(name)
        return seen

    def _uses_length(self) -> bool:
        """Whether any target axis has a non-zero `log_n_words` adjustment."""
        return any(self.length_weight.get(t, 0.0) != 0.0 for t in config.TARGETS)

    def required_columns(self) -> list[str]:
        """Union of required input columns across all active component models."""
        cols: list[str] = []
        seen: set[str] = set()
        for name in self.active_models():
            model = self.models[name]
            for col in model.required_columns():
                if col not in seen:
                    cols.append(col)
                    seen.add(col)
        if self._uses_length():
            for col in ("source", "log_n_words"):
                if col not in seen:
                    cols.append(col)
                    seen.add(col)
        return cols

    def _standardized_length(self, df: pd.DataFrame) -> np.ndarray:
        """Compute `log_n_words` standardised within each language."""
        if "log_n_words" not in df.columns:
            raise KeyError("`log_n_words` column is required when `length_weight` is non-zero")
        lang = _language(df).to_numpy()
        raw = pd.to_numeric(df["log_n_words"], errors="coerce").to_numpy(dtype=float)
        z_len = np.zeros(len(df), dtype=float)
        for code, (mean, sd) in self.length_stats.items():
            if sd > 0.0:
                mask = (lang == code) & np.isfinite(raw)
                z_len[mask] = (raw[mask] - mean) / sd
        return z_len

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict blended `[0, 1]` valence and arousal scores for `df`."""
        active = self.active_models()
        if not active:
            raise ValueError("V7Blend has no active component models")
        preds = {name: self.models[name].predict(df) for name in active}
        z_len = self._standardized_length(df) if self._uses_length() else None

        out: dict[str, np.ndarray] = {}
        for target in config.TARGETS:
            comp_weights = self.weights.get(target, {})
            target_stats = self.ref_stats.get(target, {})
            z_sum = np.zeros(len(df), dtype=float)
            for name, weight in comp_weights.items():
                if weight == 0.0:
                    continue
                mean, sd = target_stats[name]
                if sd <= 0.0:
                    raise ValueError(f"Non-positive reference std for {name}/{target}: {sd}")
                raw = preds[name][target].to_numpy(dtype=float)
                z_sum += weight * ((raw - mean) / sd)

            scale_z = self.z_std.get(target, 1.0)
            z_blend = z_sum / scale_z if scale_z > 0.0 else z_sum
            lw = self.length_weight.get(target, 0.0)
            if z_len is not None and lw != 0.0:
                z_blend = z_blend + lw * z_len

            out_mean, out_sd = self.output_scale.get(target, (0.5, 0.1))
            out[target] = np.clip(out_mean + out_sd * z_blend, 0.0, 1.0)

        return pd.DataFrame(out, index=df.index, columns=config.TARGETS)

    def save(self, path: Path = BLEND_FILE) -> Path:
        """Serialise the blend to `path` with joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path = BLEND_FILE) -> V7Blend:
        """Load a serialised `V7Blend` from `path`."""
        return joblib.load(path)


def build_default_blend(
    v5_path: Path = DEFAULT_V5_PATH,
    v6_path: Path = DEFAULT_V6_PATH,
    mimic_path: Path = DEFAULT_MIMIC_PATH,
) -> V7Blend:
    """Assemble the default `V7Blend` from saved v5, v6 and v7 mimic artefacts."""
    models = {
        "v5": joblib.load(v5_path),
        "v6": joblib.load(v6_path),
        "mimic": joblib.load(mimic_path),
    }
    return V7Blend(
        models=models,
        weights={k: dict(v) for k, v in DEFAULT_WEIGHTS.items()},
        ref_stats={k: dict(v) for k, v in DEFAULT_REF_STATS.items()},
        output_scale=dict(DEFAULT_OUTPUT_SCALE),
        z_std=dict(DEFAULT_Z_STD),
        length_weight=dict(DEFAULT_LENGTH_WEIGHT),
        length_stats=dict(DEFAULT_LENGTH_STATS),
    )


def main(argv: list[str] | None = None) -> None:
    """CLI: `build` the serialised `V7Blend` artefact."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    build_p = sub.add_parser("build")
    build_p.add_argument("--v5", type=Path, default=DEFAULT_V5_PATH)
    build_p.add_argument("--v6", type=Path, default=DEFAULT_V6_PATH)
    build_p.add_argument("--mimic", type=Path, default=DEFAULT_MIMIC_PATH)
    build_p.add_argument("--out", type=Path, default=BLEND_FILE)
    args = p.parse_args(argv)

    if args.cmd == "build":
        blend = build_default_blend(v5_path=args.v5, v6_path=args.v6, mimic_path=args.mimic)
        out_path = blend.save(args.out)
        print(f"saved -> {out_path} (cols={len(blend.required_columns())}, active={blend.active_models()})")


if __name__ == "__main__":
    # Run through the package so the pickled class is hparis.v7_blend.V7Blend.
    from hparis.v7_blend import main as package_main

    package_main()
