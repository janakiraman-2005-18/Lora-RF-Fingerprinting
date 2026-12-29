from __future__ import annotations

import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path

ARDUINO_PORT = "COM10"
ARDUINO_BAUD = 9600

import joblib
import numpy as np

import features
from burst_detect import detect_bursts


# ============================================================
# RF FINGERPRINT AUTHENTICATION
# Registered device: Dev A ONLY
#
# Classifier: Direct feature-range comparison
# Primary: Amplitude_Variation
# Supporting: Phase_Variation, IQ_Gain_Imbalance
# Quality only: CFO_Hz, CFO_Spread_Hz, Alignment_Score, Valid_Chirps
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_FILE = (
    PROJECT_DIR / "models" / "device_A_rf_feature_ranges.joblib"
)

RTL_SDR_EXE = Path(
    r"C:\Users\janakiraman\Downloads\rtl-sdr-release\x64\rtl_sdr.exe"
)

LIVE_IQ_FILE = PROJECT_DIR / "live_authentication.iq"
RESULTS_FILE = PROJECT_DIR / "authentication_results.json"

CENTER_FREQ = 433_000_000
SAMPLE_RATE = 1_000_000
GAIN = 20.7
CAPTURE_SECONDS = 30

ACCEPTANCE_PERCENT = 60.0
MIN_USABLE_BURSTS = 5

DEFAULT_MAX_ABS_CFO_HZ = 2000.0
DEFAULT_MAX_CFO_SPREAD_HZ = 20.0
DEFAULT_MIN_ALIGNMENT_SCORE = 0.90
DEFAULT_MIN_VALID_CHIRPS = 4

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


def finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return number if math.isfinite(number) else None


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (str, int, bool)) or value is None:
        return value

    return str(value)


def save_report(report):
    with RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            json_safe(report),
            file,
            indent=4,
            allow_nan=False,
        )


def send_arduino_command(command):
    """
    Send an indicator command without changing authentication logic.
    Arduino failures must not change the Python classification.
    """
    import serial

    if command not in {"REGISTERED", "UNREGISTERED", "CLEAR"}:
        raise ValueError("Invalid Arduino indicator command.")

    try:
        with serial.Serial(
            ARDUINO_PORT,
            ARDUINO_BAUD,
            timeout=1,
            write_timeout=2,
        ) as board:
            # The Uno may reset when the serial connection opens.
            time.sleep(2)
            board.reset_input_buffer()
            board.write((command + "\n").encode("ascii"))
            board.flush()

        print(f"Arduino command sent: {command}")
        return True

    except (serial.SerialException, OSError, ValueError) as exc:
        print(f"Arduino indication unavailable: {exc}")
        return False


def make_report():
    return {
        "timestamp": datetime.now().astimezone().isoformat(),
        "registered_profile": "Dev A",
        "classifier": "direct_feature_ranges",
        "model_path": str(MODEL_FILE),
        "feature_roles": {
            "primary": PRIMARY,
            "supporting": SUPPORTING,
            "quality_checks": [
                "CFO_Hz",
                "CFO_Spread_Hz",
                "Alignment_Score",
                "Valid_Chirps",
            ],
        },
        "capture_settings": {
            "center_frequency_hz": CENTER_FREQ,
            "sample_rate_hz": SAMPLE_RATE,
            "gain_db": GAIN,
            "capture_seconds": CAPTURE_SECONDS,
        },
        "status": "NOT_COMPLETED",
        "final_result": None,
        "candidate_bursts": 0,
        "quality_passed": 0,
        "quality_rejected": 0,
        "processing_failed": 0,
        "usable_bursts": 0,
        "accepted": 0,
        "rejected": 0,
        "acceptance_rate": None,
        "features_used": FEATURES,
        "bursts": [],
        "message": "",
    }


def load_model():
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Feature-range model not found:\n{MODEL_FILE}\n"
            "Run train_rf_features.py first."
        )

    model = joblib.load(MODEL_FILE)

    if not isinstance(model, dict):
        raise TypeError("Feature-range model must be a dictionary.")

    if model.get("method") != "direct_feature_ranges":
        raise ValueError("Unexpected model classifier.")

    if model.get("registered_profile") != "Dev A":
        raise ValueError("Only Dev A may be registered in this model.")

    if list(model.get("features", [])) != FEATURES:
        raise ValueError(
            f"Unexpected model feature order: {model.get('features')}"
        )

    ranges = model.get("ranges")

    if not isinstance(ranges, dict):
        raise ValueError("Model does not contain feature ranges.")

    for name in FEATURES:
        bounds = ranges.get(name)

        if not isinstance(bounds, dict):
            raise ValueError(f"Missing range for {name}.")

        lower = finite_float(bounds.get("lower"))
        upper = finite_float(bounds.get("upper"))

        if lower is None or upper is None or lower > upper:
            raise ValueError(f"Invalid bounds for {name}.")

    print("=" * 70)
    print("RF FINGERPRINT AUTHENTICATION")
    print("=" * 70)
    print("Registered device: Dev A ONLY")
    print("Classifier: Direct feature-range comparison")
    print("Primary: Amplitude_Variation")
    print("Supporting: Phase_Variation, IQ_Gain_Imbalance")
    print("CFO: Quality check only")
    print("Model:", MODEL_FILE)
    print(f"Acceptance requirement: {ACCEPTANCE_PERCENT:.1f}%")
    print(f"Minimum usable bursts: {MIN_USABLE_BURSTS}")

    for name in FEATURES:
        bounds = ranges[name]
        print(
            f"  {name}: "
            f"{bounds['lower']:.8g} to "
            f"{bounds['upper']:.8g}"
        )

    return model


def get_quality_limits(model):
    saved = model.get("quality_gate", {})

    limits = {
        "MAX_ABS_CFO_HZ": float(
            saved.get("MAX_ABS_CFO_HZ", DEFAULT_MAX_ABS_CFO_HZ)
        ),
        "MAX_CFO_SPREAD_HZ": float(
            saved.get("MAX_CFO_SPREAD_HZ", DEFAULT_MAX_CFO_SPREAD_HZ)
        ),
        "MIN_ALIGNMENT_SCORE": float(
            saved.get("MIN_ALIGNMENT_SCORE", DEFAULT_MIN_ALIGNMENT_SCORE)
        ),
        "MIN_VALID_CHIRPS": int(
            saved.get("MIN_VALID_CHIRPS", DEFAULT_MIN_VALID_CHIRPS)
        ),
    }

    if limits["MAX_ABS_CFO_HZ"] < 0:
        raise ValueError("Invalid absolute CFO limit.")

    if limits["MAX_CFO_SPREAD_HZ"] < 0:
        raise ValueError("Invalid CFO spread limit.")

    if not 0 <= limits["MIN_ALIGNMENT_SCORE"] <= 1:
        raise ValueError("Invalid alignment limit.")

    if limits["MIN_VALID_CHIRPS"] < 0:
        raise ValueError("Invalid minimum chirp count.")

    print("\nQUALITY GATES")

    for key, value in limits.items():
        print(f"  {key}: {value}")

    return limits


def capture_live_iq():
    if not RTL_SDR_EXE.is_file():
        raise FileNotFoundError(
            f"rtl_sdr.exe not found:\n{RTL_SDR_EXE}\n"
            "Update RTL_SDR_EXE to the installed executable path."
        )

    # Avoid accidentally reading a previous capture.
    if LIVE_IQ_FILE.exists():
        LIVE_IQ_FILE.unlink()

    command = [
        str(RTL_SDR_EXE),
        "-f", str(CENTER_FREQ),
        "-s", str(SAMPLE_RATE),
        "-g", str(GAIN),
        str(LIVE_IQ_FILE),
    ]

    print("\nLIVE IQ CAPTURE")
    print(f"Frequency: {CENTER_FREQ / 1e6:.3f} MHz")
    print(f"Sample rate: {SAMPLE_RATE:,} samples/sec")
    print(f"Gain: {GAIN} dB")
    print(f"Duration: {CAPTURE_SECONDS} seconds")

    process = None

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        time.sleep(CAPTURE_SECONDS)

        if process.poll() is not None:
            raise RuntimeError(
                f"rtl_sdr.exe exited early with code {process.returncode}."
            )

    finally:
        if process is not None and process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    if not LIVE_IQ_FILE.is_file():
        raise RuntimeError("RTL-SDR did not create an IQ file.")

    raw = np.fromfile(LIVE_IQ_FILE, dtype=np.uint8)

    if raw.size < 2:
        raise RuntimeError("Captured IQ file is empty.")

    if raw.size % 2:
        raw = raw[:-1]

    i_samples = raw[0::2].astype(np.float32)
    q_samples = raw[1::2].astype(np.float32)

    iq = (
        (i_samples - 127.5)
        + 1j * (q_samples - 127.5)
    ) / 127.5

    iq = np.asarray(iq, dtype=np.complex64)

    if iq.size == 0:
        raise RuntimeError("No usable IQ samples were captured.")

    print(f"Capture completed: {len(iq):,} complex samples")
    print(f"Measured duration: {len(iq) / SAMPLE_RATE:.2f} seconds")

    return iq


def check_quality(values, limits):
    reasons = []

    cfo = finite_float(values.get("CFO_Hz"))
    spread = finite_float(values.get("CFO_Spread_Hz"))
    alignment = finite_float(values.get("Alignment_Score"))
    chirps = finite_float(values.get("Valid_Chirps"))

    if cfo is None:
        reasons.append("Missing or invalid CFO_Hz")
    elif abs(cfo) > limits["MAX_ABS_CFO_HZ"]:
        reasons.append(
            f"Absolute CFO {abs(cfo):.3f} Hz exceeds "
            f"{limits['MAX_ABS_CFO_HZ']:.3f} Hz"
        )

    if spread is None:
        reasons.append("Missing or invalid CFO_Spread_Hz")
    elif spread < 0:
        reasons.append("CFO spread is negative")
    elif spread > limits["MAX_CFO_SPREAD_HZ"]:
        reasons.append(
            f"CFO spread {spread:.3f} Hz exceeds "
            f"{limits['MAX_CFO_SPREAD_HZ']:.3f} Hz"
        )

    if alignment is None:
        reasons.append("Missing or invalid Alignment_Score")
    elif not 0 <= alignment <= 1:
        reasons.append("Alignment score is outside [0, 1]")
    elif alignment < limits["MIN_ALIGNMENT_SCORE"]:
        reasons.append(
            f"Alignment {alignment:.4f} is below "
            f"{limits['MIN_ALIGNMENT_SCORE']:.4f}"
        )

    if chirps is None:
        reasons.append("Missing or invalid Valid_Chirps")
    elif chirps < 0 or chirps != math.floor(chirps):
        reasons.append("Valid_Chirps must be a non-negative integer")
    elif chirps < limits["MIN_VALID_CHIRPS"]:
        reasons.append(
            f"Valid chirps {chirps:.0f} is below "
            f"{limits['MIN_VALID_CHIRPS']}"
        )

    return not reasons, reasons


def classify_features(values, model):
    """
    Compare raw live features directly against Dev A ranges.

    No scaler, Euclidean distance, SVM, or Dev B model is used.
    """

    checks = {}

    for name in FEATURES:
        value = finite_float(values.get(name))

        if value is None:
            raise ValueError(
                f"Missing or invalid identity feature: {name}"
            )

        bounds = model["ranges"][name]
        lower = float(bounds["lower"])
        upper = float(bounds["upper"])

        checks[name] = {
            "value": value,
            "lower": lower,
            "upper": upper,
            "inside": bool(lower <= value <= upper),
        }

    primary_ok = checks[PRIMARY]["inside"]

    supporting_ok = all(
        checks[name]["inside"] for name in SUPPORTING
    )

    accepted = bool(primary_ok and supporting_ok)

    return accepted, checks


def process_burst(number, bounds, iq, model, limits):
    record = {
        "burst": number,
        "start_sample": None,
        "end_sample": None,
        "status": "PROCESSING_ERROR",
        "quality": "NOT_CHECKED",
        "quality_reasons": [],
        "features": {},
        "range_checks": {},
        "accepted": None,
        "error": None,
    }

    try:
        start, end = map(int, bounds)

        record["start_sample"] = start
        record["end_sample"] = end

        if start < 0 or end <= start or end > len(iq):
            raise ValueError(
                f"Invalid burst boundaries: {start}, {end}"
            )

        burst_iq = iq[start:end]

        if burst_iq.size == 0:
            raise ValueError("Empty burst.")

        # Use the existing project feature extractor unchanged.
        values, error_message = features.extract_live_burst_features(
            burst_iq,
            verbose=True,
        )

        if error_message:
            record["status"] = "FEATURE_EXTRACTION_FAILED"
            record["error"] = str(error_message)
            return record

        if not isinstance(values, dict):
            record["status"] = "FEATURE_EXTRACTION_FAILED"
            record["error"] = "Feature extractor returned no dictionary."
            return record

        record["features"] = json_safe(values)

        # Stage 1: signal quality, not device identity.
        quality_ok, reasons = check_quality(values, limits)
        record["quality_reasons"] = reasons

        if not quality_ok:
            record["quality"] = "FAIL"
            record["status"] = "QUALITY_REJECTED"

            print("\nQUALITY GATE: FAIL")

            for reason in reasons:
                print("  -", reason)

            return record

        record["quality"] = "PASS"

        # Stage 2: direct feature-range identity comparison.
        accepted, checks = classify_features(values, model)

        record["range_checks"] = checks
        record["accepted"] = bool(accepted)
        record["status"] = (
            "RANGE_ACCEPTED" if accepted else "RANGE_REJECTED"
        )

        print("\nFEATURE-RANGE COMPARISON")

        for name in FEATURES:
            check = checks[name]
            role = "PRIMARY" if name == PRIMARY else "SUPPORT"

            print(
                f"  {role:7s} {name}: "
                f"{check['value']:.8g} in "
                f"[{check['lower']:.8g}, {check['upper']:.8g}] "
                f"-> {'IN RANGE' if check['inside'] else 'OUT OF RANGE'}"
            )

        print(
            "Burst identity result:",
            "MATCH" if accepted else "NO MATCH",
        )

        return record

    except Exception as exc:
        record["status"] = "PROCESSING_ERROR"
        record["error"] = f"{type(exc).__name__}: {exc}"

        print(
            f"\nBurst {number} processing error: "
            f"{record['error']}"
        )

        return record


def make_final_decision(report):
    records = report["bursts"]

    quality_passed = sum(
        item["quality"] == "PASS" for item in records
    )

    quality_rejected = sum(
        item["status"] == "QUALITY_REJECTED"
        for item in records
    )

    processing_failed = sum(
        item["status"] in {
            "PROCESSING_ERROR",
            "FEATURE_EXTRACTION_FAILED",
        }
        for item in records
    )

    usable = [
        item for item in records
        if item["status"] in {
            "RANGE_ACCEPTED",
            "RANGE_REJECTED",
        }
    ]

    accepted = sum(
        item["accepted"] is True for item in usable
    )

    rejected = sum(
        item["accepted"] is False for item in usable
    )

    report["candidate_bursts"] = len(records)
    report["quality_passed"] = int(quality_passed)
    report["quality_rejected"] = int(quality_rejected)
    report["processing_failed"] = int(processing_failed)
    report["usable_bursts"] = len(usable)
    report["accepted"] = int(accepted)
    report["rejected"] = int(rejected)

    rate = (
        100.0 * accepted / len(usable)
        if usable else None
    )

    report["acceptance_rate"] = rate

    if len(usable) < MIN_USABLE_BURSTS:
        report["status"] = "INSUFFICIENT_QUALITY"
        report["final_result"] = "INSUFFICIENT_QUALITY"
        report["message"] = (
            f"Only {len(usable)} usable bursts were classified; "
            f"{MIN_USABLE_BURSTS} are required. No reliable decision "
            "was made."
        )

    elif rate >= ACCEPTANCE_PERCENT:
        report["status"] = "COMPLETED"
        report["final_result"] = "REGISTERED"
        report["message"] = (
            "The capture met the configured Dev A feature-range "
            "match rule. This is a model decision, not proof of "
            "physical device identity."
        )

    else:
        report["status"] = "COMPLETED"
        report["final_result"] = "UNREGISTERED"
        report["message"] = (
            "The capture did not meet the configured Dev A "
            "feature-range match rule."
        )

    return report


def plot_authentication_results(report, model):

    import matplotlib.pyplot as plt
    import numpy as np

    features_to_plot = [
        "Amplitude_Variation",
        "Phase_Variation",
        "IQ_Gain_Imbalance"
    ]

    # Use only bursts that passed quality checks
    usable = [
        b for b in report["bursts"]
        if b["status"] in ("RANGE_ACCEPTED", "RANGE_REJECTED")
    ]

    if not usable:
        print("No usable bursts available for plotting.")
        return

    burst_numbers = [b["burst"] for b in usable]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()

    # ---------------------------------------
    # Three offline vs live feature plots
    # ---------------------------------------

    for i, feature in enumerate(features_to_plot):

        ax = axes[i]

        bounds = model["ranges"][feature]

        lower = float(bounds["lower"])
        upper = float(bounds["upper"])

        live_values = [
            b["range_checks"][feature]["value"]
            for b in usable
        ]

        # Offline Dev A registration range - RED
        ax.axhspan(
            lower, upper,
            color="red",
            alpha=0.20,
            label="Offline Dev A Range"
        )

        ax.axhline(lower, color="red", linewidth=1.5)
        ax.axhline(upper, color="red", linewidth=1.5)

        # Live captured features - GREEN
        ax.scatter(
            burst_numbers,
            live_values,
            color="green",
            edgecolors="black",
            s=65,
            label="Live Device Features",
            zorder=5
        )

        ax.set_title(feature)
        ax.set_xlabel("Live Burst Number")
        ax.set_ylabel("Feature Value")
        ax.set_xticks(burst_numbers)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # ---------------------------------------
    # Burst-by-burst authentication result
    # ---------------------------------------

    ax = axes[3]

    accepted = [
        bool(b["accepted"])
        for b in usable
    ]

    colors = [
        "green" if value else "red"
        for value in accepted
    ]

    ax.bar(
        burst_numbers,
        [100 if value else 0 for value in accepted],
        color=colors,
        edgecolor="black",
        alpha=0.8
    )

    ax.set_ylim(0, 120)
    ax.set_yticks([0, 100])
    ax.set_yticklabels(["NO MATCH", "MATCH"])
    ax.set_xlabel("Live Burst Number")
    ax.set_title("Direct Feature-Range Authentication")
    ax.set_xticks(burst_numbers)
    ax.grid(axis="y", alpha=0.3)

    # ---------------------------------------
    # Actual final acceptance percentage
    # ---------------------------------------

    rate = report["acceptance_rate"]
    final_result = report["final_result"]

    rate_text = (
        f"{rate:.2f}%"
        if rate is not None
        else "Unavailable"
    )

    fig.suptitle(
        f"RF Fingerprint Authentication | "
        f"Acceptance Rate: {rate_text} | "
        f"Final Result: {final_result}",
        fontsize=15,
        fontweight="bold",
        color="green" if final_result == "REGISTERED" else "red"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    output_file = PROJECT_DIR / "live_authentication_plot.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nAuthentication plot saved:", output_file)

    plt.show(block=True)
    plt.close(fig)

def main():
    report = make_report()

    try:
        model = load_model()
        limits = get_quality_limits(model)

        print("\nStarting live authentication...")
        iq = capture_live_iq()

        print("\nBURST DETECTION")

        bursts = list(
            detect_bursts(iq, SAMPLE_RATE)
        )

        print("Candidate bursts:", len(bursts))

        if not bursts:
            report["status"] = "INSUFFICIENT_QUALITY"
            report["final_result"] = "INSUFFICIENT_QUALITY"
            report["message"] = (
                "No bursts detected; no device decision was made."
            )

            # Clear any stale LED state from a previous capture.
            send_arduino_command("CLEAR")

            save_report(report)
            print(report["message"])
            return

        for number, bounds in enumerate(bursts, start=1):
            print(
                f"\n--- BURST {number}/{len(bursts)} ---"
            )

            report["bursts"].append(
                process_burst(
                    number, bounds, iq, model, limits
                )
            )

        report = make_final_decision(report)

        # Indicate only the final classification.
        # Insufficient quality is not a registered/unregistered decision.
        if report["final_result"] in {"REGISTERED", "UNREGISTERED"}:
            send_arduino_command(report["final_result"])
        else:
            send_arduino_command("CLEAR")

        save_report(report)

        print("\n" + "=" * 70)
        print("FINAL AUTHENTICATION SUMMARY")
        print("=" * 70)
        print("Registered profile: Dev A")
        print("Classifier: Direct feature-range comparison")
        print("Candidate bursts:", report["candidate_bursts"])
        print("Quality passed:", report["quality_passed"])
        print("Quality rejected:", report["quality_rejected"])
        print("Processing failures:", report["processing_failed"])
        print("Usable bursts:", report["usable_bursts"])
        print("Accepted:", report["accepted"])
        print("Rejected:", report["rejected"])

        if report["acceptance_rate"] is None:
            print("Acceptance rate: unavailable")
        else:
            print(
                f"Acceptance rate: "
                f"{report['acceptance_rate']:.2f}%"
            )

        print("Required acceptance rate:", ACCEPTANCE_PERCENT, "%")
        print("Minimum usable bursts:", MIN_USABLE_BURSTS)
        print("FINAL RESULT:", report["final_result"])
        print(report["message"])
        print("Report saved:", RESULTS_FILE)

        print(
            "\nValidation note: test with separate genuine and "
            "unknown-device captures. Genuine-only evaluation "
            "does not measure unknown-device false acceptance."
        )
    
        # Display actual offline vs live authentication plot
        try:
            plot_authentication_results(report, model)

        except Exception as plot_error:
            print("\nPLOT ERROR:", plot_error)

    except KeyboardInterrupt:
        report["status"] = "INTERRUPTED"
        report["final_result"] = "INCOMPLETE"
        report["message"] = "Authentication was interrupted."

        save_report(report)
        print("\nAuthentication interrupted.")

    except Exception as exc:
        report["status"] = "ERROR"
        report["final_result"] = "INCOMPLETE"
        report["message"] = f"{type(exc).__name__}: {exc}"

        save_report(report)

        print("\nAUTHENTICATION ERROR")
        print(report["message"])
        print("Details saved to:", RESULTS_FILE)


if __name__ == "__main__":
    main()