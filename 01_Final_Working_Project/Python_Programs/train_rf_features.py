
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# DEV A RF FEATURE-RANGE TRAINING
#
# Registered device: Dev A ONLY
#
# PRIMARY:    Amplitude_Variation
# SUPPORTING: Phase_Variation, IQ_Gain_Imbalance
# QUALITY:    CFO_Hz, CFO_Spread_Hz, Alignment_Score, Valid_Chirps
#
# S01-S06: Learn reference ranges
# S07-S08: Calibrate ranges
# S09-S10: Held-out genuine-device evaluation
#
# This script uses neither SVM nor weighted Euclidean distance.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "data" / "features" / "A_features_final.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = (
    MODEL_DIR / "device_A_rf_feature_ranges.joblib"
)

SUMMARY_FILE = (
    MODEL_DIR / "device_A_rf_feature_ranges_summary.json"
)

EVALUATION_FILE = (
    BASE_DIR / "results" / "feature_range_evaluation.csv"
)

FEATURES = [
    "Amplitude_Variation",
    "Phase_Variation",
    "IQ_Gain_Imbalance",
]

PRIMARY = "Amplitude_Variation"

SUPPORTING = [
    "Phase_Variation",
    "IQ_Gain_Imbalance",
]

REQUIRED_COLUMNS = [
    "Session",
    "Burst",
    "CFO_Hz",
    "CFO_Spread_Hz",
    "Alignment_Score",
    "Valid_Chirps",
    *FEATURES,
]

TRAIN_SESSIONS = list(range(1, 7))
TUNE_SESSIONS = [7, 8]
TEST_SESSIONS = [9, 10]

MAX_ABS_CFO_HZ = 2000.0
MAX_CFO_SPREAD_HZ = 20.0
MIN_ALIGNMENT_SCORE = 0.90
MIN_VALID_CHIRPS = 4

RANGE_MARGIN_FRACTION = 0.05


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quality_mask(df):
    return (
        df["CFO_Hz"].abs().le(MAX_ABS_CFO_HZ)
        & df["CFO_Spread_Hz"].ge(0)
        & df["CFO_Spread_Hz"].le(MAX_CFO_SPREAD_HZ)
        & df["Alignment_Score"].ge(MIN_ALIGNMENT_SCORE)
        & df["Alignment_Score"].le(1.0)
        & df["Valid_Chirps"].ge(MIN_VALID_CHIRPS)
    )


def classify_row(row, ranges):
    checks = {}

    for name in FEATURES:
        value = float(row[name])
        lower = ranges[name]["lower"]
        upper = ranges[name]["upper"]

        checks[name] = (
            lower <= value <= upper
        )

    # Primary feature must match.
    primary_ok = checks[PRIMARY]

    # Both supporting features must also match.
    supporting_ok = all(
        checks[name] for name in SUPPORTING
    )

    return bool(primary_ok and supporting_ok), checks


def main():
    print("=" * 72)
    print("DEV A RF FEATURE-RANGE TRAINING")
    print("=" * 72)

    print("Registered device: Dev A ONLY")
    print("Classifier: Direct feature-range comparison")
    print("Primary: Amplitude_Variation")
    print("Supporting: Phase_Variation, IQ_Gain_Imbalance")
    print("CFO: Quality checks only")
    print("Input:", FEATURE_FILE)

    require(
        FEATURE_FILE.is_file(),
        f"Feature CSV not found:\n{FEATURE_FILE}",
    )

    df = pd.read_csv(FEATURE_FILE)

    require(not df.empty, "Feature CSV is empty.")

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    require(
        not missing,
        f"Missing CSV columns: {missing}",
    )

    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    finite = np.isfinite(
        df[REQUIRED_COLUMNS].to_numpy(dtype=float)
    ).all(axis=1)

    removed_nonfinite = int((~finite).sum())
    df = df.loc[finite].copy()

    require(
        not df.empty,
        "No valid numeric rows remain.",
    )

    for column in ["Session", "Burst", "Valid_Chirps"]:
        values = df[column].to_numpy(dtype=float)

        require(
            np.all(values == np.floor(values)),
            f"{column} contains non-integer values.",
        )

        df[column] = df[column].astype(int)

    require(
        not df.duplicated(["Session", "Burst"]).any(),
        "Duplicate Session/Burst rows found.",
    )

    good_quality = quality_mask(df)
    rejected_quality = int((~good_quality).sum())
    df = df.loc[good_quality].copy()

    require(
        not df.empty,
        "No rows passed the signal-quality checks.",
    )

    train = df[df["Session"].isin(TRAIN_SESSIONS)].copy()
    tune = df[df["Session"].isin(TUNE_SESSIONS)].copy()
    test = df[df["Session"].isin(TEST_SESSIONS)].copy()

    require(not train.empty, "No usable S01-S06 training rows.")
    require(not tune.empty, "No usable S07-S08 tuning rows.")
    require(not test.empty, "No usable S09-S10 test rows.")

    # --------------------------------------------------------
    # 1. Learn initial ranges from training sessions ONLY.
    # --------------------------------------------------------

    ranges = {}

    for name in FEATURES:
        values = train[name].to_numpy(dtype=float)

        train_min = float(np.min(values))
        train_max = float(np.max(values))
        span = train_max - train_min

        # Small numerical floor when a feature is constant.
        margin = max(
            span * RANGE_MARGIN_FRACTION,
            np.finfo(float).eps,
        )

        ranges[name] = {
            "training_min": train_min,
            "training_max": train_max,
            "training_span": span,
            "calibration_margin": margin,
            "lower": train_min,
            "upper": train_max,
        }

    # --------------------------------------------------------
    # 2. Calibrate range boundaries using S07-S08 only.
    #
    # Include the tuning extrema, then add 5% of the training
    # range on each side. This is a calibration policy, not
    # a guarantee of unknown-device rejection.
    # --------------------------------------------------------

    for name in FEATURES:
        tuning_values = tune[name].to_numpy(dtype=float)
        bounds = ranges[name]
        margin = bounds["calibration_margin"]

        bounds["tuning_min"] = float(
            np.min(tuning_values)
        )

        bounds["tuning_max"] = float(
            np.max(tuning_values)
        )

        bounds["lower"] = float(
            min(
                bounds["training_min"],
                bounds["tuning_min"],
            ) - margin
        )

        bounds["upper"] = float(
            max(
                bounds["training_max"],
                bounds["tuning_max"],
            ) + margin
        )

    # --------------------------------------------------------
    # 3. Evaluate train, tuning and held-out test sessions.
    # --------------------------------------------------------

    evaluation_rows = []

    for split, subset in [
        ("TRAIN", train),
        ("TUNE", tune),
        ("TEST", test),
    ]:
        for _, row in subset.iterrows():
            accepted, checks = classify_row(row, ranges)

            result = {
                "Split": split,
                "Session": int(row["Session"]),
                "Burst": int(row["Burst"]),
                "Accepted_As_Dev_A": accepted,
            }

            for name in FEATURES:
                result[name] = float(row[name])
                result[f"{name}_Inside_Range"] = checks[name]
                result[f"{name}_Range_Lower"] = ranges[name]["lower"]
                result[f"{name}_Range_Upper"] = ranges[name]["upper"]

            evaluation_rows.append(result)

    evaluation_df = pd.DataFrame(evaluation_rows)

    EVALUATION_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    evaluation_df.to_csv(
        EVALUATION_FILE, index=False
    )

    split_results = {}

    for split in ["TRAIN", "TUNE", "TEST"]:
        part = evaluation_df[
            evaluation_df["Split"] == split
        ]

        total = len(part)
        accepted = int(part["Accepted_As_Dev_A"].sum())

        split_results[split] = {
            "accepted": accepted,
            "total": total,
            "acceptance_percent": (
                100.0 * accepted / total if total else None
            ),
        }

    # --------------------------------------------------------
    # 4. Save a separate model. Do not overwrite old models.
    # --------------------------------------------------------

    model = {
        "method": "direct_feature_ranges",
        "registered_profile": "Dev A",
        "features": FEATURES,
        "primary_feature": PRIMARY,
        "supporting_features": SUPPORTING,
        "ranges": ranges,
        "quality_gate": {
            "MAX_ABS_CFO_HZ": MAX_ABS_CFO_HZ,
            "MAX_CFO_SPREAD_HZ": MAX_CFO_SPREAD_HZ,
            "MIN_ALIGNMENT_SCORE": MIN_ALIGNMENT_SCORE,
            "MIN_VALID_CHIRPS": MIN_VALID_CHIRPS,
        },
        "train_sessions": TRAIN_SESSIONS,
        "tune_sessions": TUNE_SESSIONS,
        "test_sessions": TEST_SESSIONS,
        "warning": (
            "Training and tuning contain genuine Dev A only. "
            "Unknown-device false-acceptance performance is unmeasured."
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    summary = {
        "model_file": str(MODEL_FILE),
        "feature_file": str(FEATURE_FILE),
        "evaluation_file": str(EVALUATION_FILE),
        "removed_nonfinite_rows": removed_nonfinite,
        "quality_rejected_rows": rejected_quality,
        "quality_passed_rows": int(len(df)),
        "split_results": split_results,
        "ranges": ranges,
        "warning": model["warning"],
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nLEARNED FEATURE RANGES")

    for name in FEATURES:
        bounds = ranges[name]
        print(
            f"{name}: "
            f"{bounds['lower']:.8g} to "
            f"{bounds['upper']:.8g}"
        )

    print("\nGENUINE DEVICE EVALUATION")

    for split, result in split_results.items():
        print(
            f"{split}: {result['accepted']}/"
            f"{result['total']} accepted "
            f"({result['acceptance_percent']:.2f}%)"
        )

    print("\nSaved model:", MODEL_FILE)
    print("Saved summary:", SUMMARY_FILE)
    print("Saved evaluation:", EVALUATION_FILE)

    print(
        "\nWARNING: genuine-only evaluation cannot establish "
        "unknown-device false-acceptance performance."
    )


if __name__ == "__main__":
    main()
