def ReadSignalFile(file_name):
    indices = []
    samples = []

    with open(file_name, "r") as file:

        lines = []

        for line in file:
            line = line.strip()

            if line != "":
                lines.append(line)



    if len(lines[0].split()) == 1:

        n = int(lines[0])

        if len(lines) >= n + 1 and len(lines[1].split()) == 2:

            for i in range(1, n + 1):

                parts = lines[i].split()

                indices.append(int(parts[0]))
                samples.append(float(parts[1]))

            return indices, samples


    n = int(lines[2])

    for i in range(3, 3 + n):

        parts = lines[i].split()

        indices.append(int(parts[0]))
        samples.append(float(parts[1]))

    return indices, samples


def AddSignals(signals):

    if len(signals) == 0:
        return [], []

    all_indices = []

    for indices, samples in signals:

        for index in indices:

            if index not in all_indices:
                all_indices.append(index)

    all_indices.sort()

    result_samples = []

    for index in all_indices:

        total = 0

        for indices, samples in signals:

            if index in indices:

                position = indices.index(index)

                total = total + samples[position]

        result_samples.append(total)

    return all_indices, result_samples


def MultiplySignal(signal, constant):

    indices, samples = signal

    result_samples = []

    for sample in samples:

        result_samples.append(sample * constant)

    return indices.copy(), result_samples


def SubtractSignals(signal1, signal2):

    negative_signal2 = MultiplySignal(
        signal2,
        -1
    )

    result = AddSignals([
        signal1,
        negative_signal2
    ])

    return result


def ShiftSignal(signal, k):

    indices, samples = signal

    new_indices = []

    for index in indices:

        new_indices.append(index + k)

    return new_indices, samples.copy()


def FoldSignal(signal):

    indices, samples = signal

    new_indices = []

    for index in indices:

        new_indices.append(-index)


    folded_signal = list(zip(new_indices, samples))

    folded_signal.sort()

    result_indices = []
    result_samples = []

    for index, sample in folded_signal:

        result_indices.append(index)
        result_samples.append(sample)

    return result_indices, result_samples


def QuantizeSignal(signal, bits=None, levels=None):
    indices, samples = signal

    if bits is not None and levels is None:
        levels = 2 ** bits
        bits_count = bits
    elif levels is not None:
        import math
        bits_count = math.ceil(math.log2(levels))
        if bits is None:
            bits = bits_count
    else:
        raise ValueError("Either bits or levels must be provided.")

    min_val = min(samples)
    max_val = max(samples)
    delta = (max_val - min_val) / levels

    intervals = []
    for i in range(levels):
        start = min_val + i * delta
        end = min_val + (i + 1) * delta
        mid = (start + end) / 2.0
        intervals.append((start, end, mid))

    interval_indices = []
    encoded_signals = []
    quantized_samples = []
    quantization_errors = []

    for x in samples:
        idx = int((x - min_val) / delta)
        if idx >= levels:
            idx = levels - 1
        if idx < 0:
            idx = 0

        mid = intervals[idx][2]
        interval_index = idx + 1
        encoded = format(idx, f"0{bits_count}b")
        q_val = round(mid, 3)
        error = round(q_val - x, 3)

        interval_indices.append(interval_index)
        encoded_signals.append(encoded)
        quantized_samples.append(q_val)
        quantization_errors.append(error)

    return indices, quantized_samples, quantization_errors, encoded_signals, interval_indices, bits_count, levels


def MovingAverage(signal, window_size):

    if window_size < 1:
        raise ValueError("window_size must be >= 1")

    indices, samples = signal
    n = len(samples)
    half = window_size // 2
    result_samples = []

    for i in range(n):
        # Determine window bounds (centered when possible)
        start = max(0, i - half)
        end = min(n, i + half + 1)

        # Adjust for even window sizes to keep window_size elements when possible
        if end - start < window_size:
            if start == 0:
                end = min(n, start + window_size)
            elif end == n:
                start = max(0, end - window_size)

        window = samples[start:end]
        avg = sum(window) / len(window)
        result_samples.append(avg)

    return indices.copy(), result_samples


def FirstDerivative(signal):
    indices, samples = signal
    n=len(samples)

    if n<2:
        return [],[]

    result_indices=[]
    result_samples=[]

    for i in range(1, n):
        deriv=samples[i] - samples[i - 1]
        result_indices.append(indices[i])
        result_samples.append(deriv)

    return result_indices, result_samples


def SecondDerivative(signal):
    indices, samples = signal
    n = len(samples)

    if n < 3:
        return [], []
    
    result_indices=[]
    result_samples=[]
    for i in range(1,n-1):
        deriv=samples[i+1]-2*samples[i]+samples[i-1]
        result_indices.append(indices[i])
        result_samples.append(deriv)


    return result_indices, result_samples


def Convolve(signal1, signal2):

    indices1, samples1 = signal1
    indices2, samples2 = signal2

    n1 = len(samples1)
    n2 = len(samples2)
    n_out = n1 + n2 - 1

    # Output indices start at sum of starting indices
    start_idx = indices1[0] + indices2[0]
    conv_indices = [start_idx + i for i in range(n_out)]
    conv_samples = [0.0] * n_out

    for i in range(n1):
        for j in range(n2):
            conv_samples[i + j] += samples1[i] * samples2[j]

    return conv_indices, conv_samples


def _compute_dft_idft(samples, inverse=False):
    """
    Core computation for both DFT and IDFT.

    DFT: X[k] = Σ(x[n] * e^(-j*2π*k*n/N))
    IDFT: x[n] = (1/N) * Σ(X[k] * e^(j*2π*k*n/N))

    The only differences are:
    1. Sign of the exponent (- for DFT, + for IDFT)
    2. Scaling factor (1 for DFT, 1/N for IDFT)

    Args:
        samples: Input samples (time-domain for DFT, frequency-domain complex for IDFT)
        inverse: If True, compute IDFT; if False, compute DFT

    Returns:
        For DFT: (amplitudes, phases) - lists of magnitude and phase for each frequency bin
        For IDFT: (indices, samples) - reconstructed time-domain signal
    """
    import math
    import cmath

    N = len(samples)
    if N == 0:
        if inverse:
            return [], []
        return [], []

    sign = 1 if inverse else -1  # +j for IDFT, -j for DFT
    scale = 1.0 / N if inverse else 1.0  # 1/N for IDFT

    result = []

    for k in range(N):
        # Compute sum: Σ(samples[n] * e^(sign * j * 2π * k * n / N))
        total = 0 + 0j
        for n in range(N):
            angle = sign * 2 * math.pi * k * n / N
            total += samples[n] * cmath.exp(1j * angle)

        total *= scale

        if inverse:
            # IDFT: return real part as time-domain sample
            result.append(total.real)
        else:
            # DFT: return amplitude and phase
            amplitude = abs(total)
            phase = cmath.phase(total)  # Returns value in [-π, π]
            result.append((amplitude, phase))

    if inverse:
        # For IDFT, return indices starting from 0 and reconstructed samples
        indices = list(range(N))
        return indices, result
    else:
        # For DFT, return amplitudes and phases as separate lists
        amplitudes = [r[0] for r in result]
        phases = [r[1] for r in result]
        return amplitudes, phases


def DFT(signal, sampling_freq):
    """
    Compute Discrete Fourier Transform of a signal.

    Args:
        signal: Tuple of (indices, samples) - time domain signal
        sampling_freq: Sampling frequency in Hz

    Returns:
        Tuple of (frequencies, amplitudes, phases)
        - frequencies: List of frequency values in Hz for each bin
        - amplitudes: List of magnitude values for each frequency bin
        - phases: List of phase values in radians for each frequency bin
    """
    indices, samples = signal
    N = len(samples)

    # Compute DFT
    amplitudes, phases = _compute_dft_idft(samples, inverse=False)

    # Compute frequency axis: k * fs / N for k = 0 to N-1
    frequencies = [k * sampling_freq / N for k in range(N)]

    return frequencies, amplitudes, phases


def IDFT(amplitudes, phases, sampling_freq):
    """
    Compute Inverse Discrete Fourier Transform to reconstruct signal.

    Args:
        amplitudes: List of magnitude values for each frequency bin
        phases: List of phase values in radians for each frequency bin
        sampling_freq: Sampling frequency in Hz (used for time axis)

    Returns:
        Tuple of (indices, samples) - reconstructed time domain signal
    """
    N = len(amplitudes)
    if N != len(phases):
        raise ValueError("Amplitudes and phases must have the same length")

    # Convert amplitude/phase to complex frequency domain samples
    import cmath
    freq_samples = [amplitudes[k] * cmath.exp(1j * phases[k]) for k in range(N)]

    # Compute IDFT
    indices, samples = _compute_dft_idft(freq_samples, inverse=True)

    return indices, samples
