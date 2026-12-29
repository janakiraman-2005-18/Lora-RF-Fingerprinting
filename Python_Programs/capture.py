import numpy as np
from rtlsdr import RtlSdr
import config


def capture_session(session_number, duration_seconds):
    """
    Capture one LoRa RF session and save it as:
    A_s01.iq, A_s02.iq, ..., A_s10.iq
    """

    output_file = (
        config.ENROLLMENT_DIR /
        f"A_s{session_number:02d}.iq"
    )

    print()
    print("=" * 60)
    print(f"CAPTURING SESSION S{session_number:02d}")
    print("=" * 60)

    print(f"Output file : {output_file.name}")
    print(f"Frequency   : {config.CENTER_FREQ / 1e6:.3f} MHz")
    print(f"Sample rate : {config.SAMPLE_RATE / 1e6:.3f} MHz")
    print(f"Gain        : {config.GAIN_DB:.1f} dB")
    print(f"Duration    : {duration_seconds} seconds")
    print()

    sdr = RtlSdr()

    try:
        sdr.sample_rate = config.SAMPLE_RATE
        sdr.center_freq = config.CENTER_FREQ
        sdr.gain = config.GAIN_DB

        total_samples = int(
            config.SAMPLE_RATE * duration_seconds
        )

        chunk_samples = 256 * 1024
        captured = 0

        with open(output_file, "wb") as f:

            while captured < total_samples:

                remaining = total_samples - captured
                n = min(chunk_samples, remaining)

                iq = sdr.read_samples(n)
                iq = np.asarray(iq, dtype=np.complex64)

                f.write(iq.tobytes())

                captured += len(iq)

        print()
        print("Capture complete.")
        print(f"Session     : S{session_number:02d}")
        print(f"IQ samples  : {captured:,}")
        print(f"Saved as    : {output_file.name}")

    finally:
        sdr.close()


def main():

    print("=" * 60)
    print("LoRa RF FINGERPRINT - 10 SESSION CAPTURE")
    print("=" * 60)

    print()
    print("Capture plan:")
    print("  Sessions       : S01 - S10")
    print("  Duration       : 30 seconds/session")
    print("  Expected       : ~15 bursts/session")
    print("  Expected total : ~150 bursts")
    print()
    print("Training:")
    print("  S01 - S08  (~120 bursts)")
    print()
    print("Validation:")
    print("  S09 - S10  (~30 bursts)")
    print()
    print("=" * 60)

    input("Press ENTER to start S01...")

    for session in range(1, 11):

        capture_session(
            session_number=session,
            duration_seconds=30
        )

        print()
        print("=" * 60)
        print(f"S{session:02d} COMPLETED")
        print("=" * 60)

        if session < 10:
            input(
                f"Press ENTER to start S{session + 1:02d}..."
            )

    print()
    print("=" * 60)
    print("ALL 10 SESSIONS COMPLETED")
    print("=" * 60)

    print()
    print("Saved files:")

    for session in range(1, 11):

        filename = (
            config.ENROLLMENT_DIR /
            f"A_s{session:02d}.iq"
        )

        print(f"  S{session:02d} -> {filename.name}")

    print()
    print("Next step:")
    print("python burst_detect.py")


if __name__ == "__main__":
    main()