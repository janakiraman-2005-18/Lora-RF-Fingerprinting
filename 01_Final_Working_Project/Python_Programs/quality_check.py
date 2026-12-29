import pandas as pd
import numpy as np

import config


# ============================================================
# LOAD FEATURE TABLE
# ============================================================

input_file = (
    config.FEATURES_DIR
    / "A_features_final.csv"
)

if not input_file.exists():
    print("ERROR: A_features_final.csv not found.")
    raise SystemExit(1)

df = pd.read_csv(input_file)

print("=" * 60)
print("RF FINGERPRINT FEATURE QUALITY CHECK")
print("=" * 60)

print(f"Input file : {input_file}")
print(f"Total rows : {len(df)}")
print()


# ============================================================
# QUALITY FLAGS
# ============================================================

df["Quality_Flag"] = "PASS"


# ------------------------------------------------------------
# 1. BURST STARTED AT RECORDING EDGE
# ------------------------------------------------------------

edge_start = df["Start_Sample"] <= 100

df.loc[edge_start, "Quality_Flag"] = "REVIEW_EDGE"


# ------------------------------------------------------------
# 2. BURST ENDED AT RECORDING EDGE
# ------------------------------------------------------------

total_samples = 10_000_000

edge_end = (
    df["End_Sample"]
    >= total_samples - 100
)

df.loc[
    edge_end,
    "Quality_Flag"
] = "REVIEW_EDGE"


# ------------------------------------------------------------
# 3. VERY SHORT BURST
# ------------------------------------------------------------

short_burst = df["Duration_ms"] < 35

df.loc[
    short_burst & (df["Quality_Flag"] == "PASS"),
    "Quality_Flag"
] = "REVIEW_SHORT"


# ------------------------------------------------------------
# 4. VERY LONG BURST
# ------------------------------------------------------------

long_burst = df["Duration_ms"] > 45

df.loc[
    long_burst & (df["Quality_Flag"] == "PASS"),
    "Quality_Flag"
] = "REVIEW_LONG"


# ------------------------------------------------------------
# 5. EXTREME CFO
# ------------------------------------------------------------

extreme_cfo = df["CFO_Hz"].abs() > 2500

df.loc[
    extreme_cfo & (df["Quality_Flag"] == "PASS"),
    "Quality_Flag"
] = "REVIEW_CFO"


# ============================================================
# PRINT SUMMARY
# ============================================================

print("QUALITY SUMMARY")
print("-" * 60)

print(
    df["Quality_Flag"]
    .value_counts()
)

print()


# ============================================================
# PRINT REVIEW ROWS
# ============================================================

review = df[
    df["Quality_Flag"] != "PASS"
]

if len(review) > 0:

    print("BURSTS REQUIRING REVIEW")
    print("-" * 60)

    print(
        review[
            [
                "Session",
                "Burst",
                "Start_Sample",
                "End_Sample",
                "Duration_ms",
                "CFO_Hz",
                "Quality_Flag"
            ]
        ].to_string(index=False)
    )

else:

    print("No questionable bursts detected.")


# ============================================================
# SAVE QUALITY REPORT
# ============================================================

output_file = (
    config.FEATURES_DIR
    / "A_features_quality_checked.csv"
)

df.to_csv(
    output_file,
    index=False
)

print()
print("=" * 60)
print("QUALITY CHECK COMPLETE")
print("=" * 60)

print(f"Saved report:")
print(output_file)