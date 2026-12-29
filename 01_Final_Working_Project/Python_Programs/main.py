import subprocess
import sys

import config


# ============================================================
# LoRa RF FINGERPRINTING PIPELINE
# ============================================================

print("=" * 60)
print("LoRa RF FINGERPRINTING PIPELINE")
print("=" * 60)

print()
print("Project directory:")
print(config.PROJECT_DIR)

print()
print("Enrollment directory:")
print(config.ENROLLMENT_DIR)

print()


# ============================================================
# CHECK IQ FILES
# ============================================================

iq_files = sorted(
    config.ENROLLMENT_DIR.glob(
        "A_s*.iq"
    )
)

print(
    f"IQ sessions found: {len(iq_files)}"
)

for iq_file in iq_files:

    print(
        f"  - {iq_file.name}"
    )

print()


if len(iq_files) == 0:

    print(
        "ERROR: No IQ files found."
    )

    sys.exit(1)


# ============================================================
# STEP 1 - BURST DETECTION
# ============================================================

print("=" * 60)
print("STEP 1: BURST DETECTION")
print("=" * 60)

result = subprocess.run(
    [
        sys.executable,
        "burst_detect.py"
    ],
    check=False
)

if result.returncode != 0:

    print()
    print(
        "ERROR: Burst detection failed."
    )

    sys.exit(
        result.returncode
    )


# ============================================================
# CHECK BURST INDEX
# ============================================================

burst_index = (
    config.FEATURES_DIR
    / "burst_index.csv"
)

print()

if not burst_index.exists():

    print(
        "ERROR: burst_index.csv was not created."
    )

    sys.exit(1)


print(
    f"Burst index created:"
)
print(
    burst_index
)


# ============================================================
# FINISHED FOR NOW
# ============================================================

print()
print("=" * 60)
print("BURST DETECTION STAGE COMPLETE")
print("=" * 60)

print()
print(
    "Next stage:"
)

print(
    "Run feature extraction after "
    "we verify the detected bursts."
)

print()
print(
    "Do NOT train the SVM yet."
)