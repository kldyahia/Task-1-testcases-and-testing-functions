"""
Automated test script for DFT and IDFT functions.
Tests both forward and inverse transforms on all test cases.
"""
import sys
import os
import math

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions import ReadSignalFile, DFT, IDFT
import docx


def read_docx_amplitude_phase(filepath):
    """Read amplitude and phase data from a .docx file."""
    doc = docx.Document(filepath)
    amplitudes = []
    phases = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        # Parse lines like "20.9050074380220f 1.96349540849362f"
        parts = text.split()
        if len(parts) == 2:
            # Remove trailing 'f' if present
            amp_str = parts[0].rstrip('f')
            phase_str = parts[1].rstrip('f')
            try:
                amplitudes.append(float(amp_str))
                phases.append(float(phase_str))
            except ValueError:
                pass

    return amplitudes, phases


def read_docx_header(filepath):
    """Read header from .docx file (first line with N)."""
    doc = docx.Document(filepath)
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts = text.split()
            if len(parts) >= 2:
                try:
                    n = int(parts[0])
                    flag = int(parts[1])
                    return n, flag
                except ValueError:
                    pass
    return None, None


def compare_amplitudes(expected, actual, tolerance=0.001):
    """Compare amplitude arrays with tolerance."""
    if len(expected) != len(actual):
        return False, f"Length mismatch: expected {len(expected)}, got {len(actual)}"

    for i, (exp, act) in enumerate(zip(expected, actual)):
        if abs(exp - act) > tolerance:
            return False, f"Amplitude[{i}] mismatch: expected {exp:.6f}, got {act:.6f} (diff={abs(exp-act):.6f})"
    return True, "Amplitudes match"


def compare_phases(expected, actual, tolerance=0.0001):
    """Compare phase arrays with tolerance (accounting for 2π wrapping)."""
    if len(expected) != len(actual):
        return False, f"Length mismatch: expected {len(expected)}, got {len(actual)}"

    for i, (exp, act) in enumerate(zip(expected, actual)):
        # Normalize phases to [-π, π] for comparison
        exp_norm = ((exp + math.pi) % (2 * math.pi)) - math.pi
        act_norm = ((act + math.pi) % (2 * math.pi)) - math.pi

        if abs(exp_norm - act_norm) > tolerance:
            return False, f"Phase[{i}] mismatch: expected {exp:.6f}, got {act:.6f} (diff={abs(exp_norm-act_norm):.6f})"
    return True, "Phases match"


def compare_signals(expected, actual, tolerance=0.001):
    """Compare signal samples with tolerance."""
    if len(expected) != len(actual):
        return False, f"Length mismatch: expected {len(expected)}, got {len(actual)}"

    for i, (exp, act) in enumerate(zip(expected, actual)):
        if abs(exp - act) > tolerance:
            return False, f"Sample[{i}] mismatch: expected {exp:.6f}, got {act:.6f} (diff={abs(exp-act):.6f})"
    return True, "Signals match"


def test_dft():
    """Test DFT on the provided test case."""
    print("=" * 60)
    print("Testing DFT")
    print("=" * 60)

    # Read input signal
    input_file = os.path.join(os.path.dirname(__file__), "DFT", "input_Signal_DFT.txt")
    indices, samples = ReadSignalFile(input_file)
    print(f"Input signal: {len(samples)} samples")
    print(f"Samples: {samples}")

    # Compute DFT (sampling frequency = N for normalized frequency)
    N = len(samples)
    frequencies, amplitudes, phases = DFT((indices, samples), N)

    print(f"\nComputed DFT:")
    print(f"Frequencies: {frequencies}")
    print(f"Amplitudes: {[round(a, 6) for a in amplitudes]}")
    print(f"Phases: {[round(p, 6) for p in phases]}")

    # Read expected output
    output_file = os.path.join(os.path.dirname(__file__), "DFT", "Output_Signal_DFT_A,Phase.docx")
    expected_n, expected_flag = read_docx_header(output_file)
    expected_amplitudes, expected_phases = read_docx_amplitude_phase(output_file)

    print(f"\nExpected (from docx):")
    print(f"Header: N={expected_n}, flag={expected_flag}")
    print(f"Amplitudes ({len(expected_amplitudes)}): {[round(a, 6) for a in expected_amplitudes]}")
    print(f"Phases ({len(expected_phases)}): {[round(p, 6) for p in expected_phases]}")

    # The expected output seems to skip the DC component (k=0)
    # Our DFT includes k=0, so we compare k=1 onwards
    if len(expected_amplitudes) == len(amplitudes) - 1:
        print("\nComparing k=1 to N-1 (skipping DC component)...")
        amp_ok, amp_msg = compare_amplitudes(expected_amplitudes, amplitudes[1:])
        phase_ok, phase_msg = compare_phases(expected_phases, phases[1:])
    else:
        print("\nComparing all components...")
        amp_ok, amp_msg = compare_amplitudes(expected_amplitudes, amplitudes)
        phase_ok, phase_msg = compare_phases(expected_phases, phases)

    print(f"Amplitude test: {'PASS' if amp_ok else 'FAIL'} - {amp_msg}")
    print(f"Phase test: {'PASS' if phase_ok else 'FAIL'} - {phase_msg}")

    return amp_ok and phase_ok


def test_idft():
    """Test IDFT on the provided test case."""
    print("\n" + "=" * 60)
    print("Testing IDFT")
    print("=" * 60)

    # Read input amplitudes and phases (from IDFT input file, which is DFT output)
    input_file = os.path.join(os.path.dirname(__file__), "IDFT", "Input_Signal_IDFT_A,Phase.docx")
    expected_n, expected_flag = read_docx_header(input_file)
    amplitudes, phases = read_docx_amplitude_phase(input_file)

    print(f"Input amplitudes ({len(amplitudes)}): {[round(a, 6) for a in amplitudes]}")
    print(f"Input phases ({len(phases)}): {[round(p, 6) for p in phases]}")

    # The IDFT input file already contains the full DFT output including DC component
    # It has 8 amplitudes and 8 phases (for N=8)
    # So we can use them directly

    # Compute IDFT
    reconstructed_indices, reconstructed_samples = IDFT(amplitudes, phases, len(amplitudes))

    print(f"\nReconstructed signal:")
    print(f"Indices: {reconstructed_indices}")
    print(f"Samples: {[round(s, 6) for s in reconstructed_samples]}")

    # Expected original signal (from DFT input)
    dft_input_file = os.path.join(os.path.dirname(__file__), "DFT", "input_Signal_DFT.txt")
    _, expected_samples = ReadSignalFile(dft_input_file)

    print(f"\nExpected original signal:")
    print(f"Samples: {expected_samples}")

    # Compare
    sig_ok, sig_msg = compare_signals(expected_samples, reconstructed_samples)
    print(f"Signal reconstruction test: {'PASS' if sig_ok else 'FAIL'} - {sig_msg}")

    return sig_ok


def test_round_trip():
    """Test DFT -> IDFT round trip on various signals."""
    print("\n" + "=" * 60)
    print("Testing DFT -> IDFT Round Trip")
    print("=" * 60)

    # Test with the original signal
    input_file = os.path.join(os.path.dirname(__file__), "DFT", "input_Signal_DFT.txt")
    indices, samples = ReadSignalFile(input_file)
    N = len(samples)

    # DFT
    frequencies, amplitudes, phases = DFT((indices, samples), N)

    # IDFT
    reconstructed_indices, reconstructed_samples = IDFT(amplitudes, phases, N)

    sig_ok, sig_msg = compare_signals(samples, reconstructed_samples)
    print(f"Original signal round trip: {'PASS' if sig_ok else 'FAIL'} - {sig_msg}")

    # Test with a few generated signals
    import numpy as np

    test_signals = [
        ("Sine wave", [np.sin(2 * np.pi * i / 16) for i in range(16)]),
        ("Cosine wave", [np.cos(2 * np.pi * i / 16) for i in range(16)]),
        ("Impulse", [1.0 if i == 8 else 0.0 for i in range(16)]),
        ("Step", [1.0 if i >= 8 else 0.0 for i in range(16)]),
        ("Ramp", [i / 15.0 for i in range(16)]),
    ]

    all_pass = sig_ok
    for name, test_samples in test_signals:
        test_indices = list(range(len(test_samples)))
        frequencies, amplitudes, phases = DFT((test_indices, test_samples), len(test_samples))
        _, reconstructed = IDFT(amplitudes, phases, len(test_samples))
        ok, msg = compare_signals(test_samples, reconstructed)
        print(f"{name} round trip: {'PASS' if ok else 'FAIL'} - {msg}")
        all_pass = all_pass and ok

    return all_pass


def main():
    """Run all tests."""
    print("DFT/IDFT Automated Test Suite")
    print("=" * 60)

    results = []

    # Test DFT
    try:
        results.append(("DFT", test_dft()))
    except Exception as e:
        print(f"DFT test failed with exception: {e}")
        results.append(("DFT", False))

    # Test IDFT
    try:
        results.append(("IDFT", test_idft()))
    except Exception as e:
        print(f"IDFT test failed with exception: {e}")
        results.append(("IDFT", False))

    # Test round trip
    try:
        results.append(("Round Trip", test_round_trip()))
    except Exception as e:
        print(f"Round trip test failed with exception: {e}")
        results.append(("Round Trip", False))

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    all_pass = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")
        all_pass = all_pass and passed

    print("=" * 60)
    if all_pass:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")

    return all_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)