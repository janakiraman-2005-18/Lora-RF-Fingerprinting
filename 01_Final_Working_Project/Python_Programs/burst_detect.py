import csv
import numpy as np

import config


# ============================================================
# LOAD IQ FILE
# ============================================================

def load_iq(iq_file):
    """
    Load one complex64 RTL-SDR IQ file.
    """

    print(f"Loading: {iq_file}")

    iq = np.fromfile(
        iq_file,
        dtype=np.complex64
    )

    print(f"Total IQ samples: {len(iq):,}")

    return iq


# ============================================================
# BURST DETECTION
# ============================================================

def detect_bursts(
    iq,
    sample_rate
):
    """
    Detect active LoRa transmissions using received power.

    Returns:
        list of (start_sample, end_sample)
    """

    if len(iq) == 0:
        return []

    # --------------------------------------------------------
    # 1. Calculate instantaneous power
    # --------------------------------------------------------

    power = np.abs(iq) ** 2

    # --------------------------------------------------------
    # 2. Smooth power
    # --------------------------------------------------------

    window = 256

    kernel = (
        np.ones(window, dtype=np.float64)
        / window
    )

    smoothed = np.convolve(
        power,
        kernel,
        mode="same"
    )

    # --------------------------------------------------------
    # 3. Estimate noise floor
    # --------------------------------------------------------

    noise_floor = np.percentile(
        smoothed,
        20
    )

    # --------------------------------------------------------
    # 4. Detection threshold
    # --------------------------------------------------------

    threshold = (
        noise_floor * 8.0
    )

    active = (
        smoothed > threshold
    )

    # --------------------------------------------------------
    # 5. Find rising/falling edges
    # --------------------------------------------------------

    changes = np.diff(
        active.astype(np.int8)
    )

    starts = (
        np.where(changes == 1)[0]
        + 1
    )

    ends = (
        np.where(changes == -1)[0]
        + 1
    )

    # Signal already active at beginning
    if active[0]:
        starts = np.insert(
            starts,
            0,
            0
        )

    # Signal still active at end
    if active[-1]:
        ends = np.append(
            ends,
            len(active)
        )

    # --------------------------------------------------------
    # 6. Match starts and ends
    # --------------------------------------------------------

    bursts = []

    for start, end in zip(
        starts,
        ends
    ):

        duration_samples = (
            end - start
        )

        duration_ms = (
            duration_samples
            / sample_rate
            * 1000.0
        )

        # ----------------------------------------------------
        # Basic duration filtering
        #
        # We intentionally use a broad range here.
        # Actual detected durations will be inspected first.
        # ----------------------------------------------------

        if duration_ms < 5:
            continue

        if duration_ms > 200:
            continue

        # ----------------------------------------------------
        # Add small margin around burst
        # ----------------------------------------------------

        margin = int(
            0.002
            * sample_rate
        )

        start = max(
            0,
            start - margin
        )

        end = min(
            len(iq),
            end + margin
        )

        bursts.append(
            (
                int(start),
                int(end)
            )
        )

    return bursts


# ============================================================
# PROCESS ONE IQ FILE
# ============================================================

def process_file(iq_file):

    iq = load_iq(
        iq_file
    )

    bursts = detect_bursts(
        iq,
        config.SAMPLE_RATE
    )

    print(
        f"Detected bursts: {len(bursts)}"
    )

    for number, (
        start,
        end
    ) in enumerate(
        bursts,
        start=1
    ):

        duration_ms = (
            (end - start)
            / config.SAMPLE_RATE
            * 1000.0
        )

        print(
            f"  Burst {number:03d}: "
            f"{start:,} -> {end:,} "
            f"({duration_ms:.2f} ms)"
        )

    return bursts


# ============================================================
# SAVE BURST INDEX
# ============================================================

def save_burst_index(rows):

    output_file = (
        config.FEATURES_DIR
        / "burst_index.csv"
    )

    with open(
        output_file,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Session",
            "Burst",
            "Start_Sample",
            "End_Sample",
            "Duration_ms"
        ])

        writer.writerows(rows)

    print()
    print("=" * 60)
    print("BURST INDEX SAVED")
    print("=" * 60)

    print(
        f"File        : {output_file}"
    )

    print(
        f"Total bursts: {len(rows)}"
    )


# ============================================================
# DETECT ALL ENROLLMENT SESSIONS
# ============================================================

def detect_all_sessions():

    print("=" * 60)
    print("LoRa RF FINGERPRINT - BURST DETECTION")
    print("=" * 60)

    iq_files = sorted(
        config.ENROLLMENT_DIR.glob(
            "A_s*.iq"
        )
    )

    if not iq_files:

        print(
            "ERROR: No A_s*.iq files found."
        )

        raise SystemExit(1)

    print(
        f"Found {len(iq_files)} IQ files."
    )

    print()

    all_rows = []

    # --------------------------------------------------------
    # Process every session
    # --------------------------------------------------------

    for iq_file in iq_files:

        print("=" * 60)
        print(
            f"SESSION FILE: {iq_file.name}"
        )
        print("=" * 60)

        bursts = process_file(
            iq_file
        )

        # Extract session number
        #
        # A_s01 -> 01
        # A_s10 -> 10
        #
        session_text = (
            iq_file.stem
            .split("_s")[1]
        )

        session = int(
            session_text
        )

        # ----------------------------------------------------
        # Store burst information
        # ----------------------------------------------------

        for burst_number, (
            start,
            end
        ) in enumerate(
            bursts,
            start=1
        ):

            duration_ms = (
                (end - start)
                / config.SAMPLE_RATE
                * 1000.0
            )

            all_rows.append([
                session,
                burst_number,
                start,
                end,
                round(
                    duration_ms,
                    3
                )
            ])

        print()

    # --------------------------------------------------------
    # Save all sessions
    # --------------------------------------------------------

    save_burst_index(
        all_rows
    )

    # --------------------------------------------------------
    # Summary by session
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("BURST DETECTION SUMMARY")
    print("=" * 60)

    for session in sorted(
        set(row[0] for row in all_rows)
    ):

        count = sum(
            1
            for row in all_rows
            if row[0] == session
        )

        print(
            f"Session {session:02d}: "
            f"{count} bursts"
        )

    print()
    print(
        f"TOTAL: {len(all_rows)} bursts"
    )

    return all_rows


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    detect_all_sessions()