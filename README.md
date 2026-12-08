# Acoustic-Messenger-by-HZ-
IUT Signals and Systems term project. Transmit binary messages through sound, decode microphone recordings, and measure the bit error rate.
Acoustic Messenger: A BFSK-Based Acoustic Communication System

Signals and Systems — Term Project
INHA University in Tashkent
Project Team

Student ID

Full Name

U2410003 ABDIJABBOROVA LAZIZA
U2410004 ABDIKADIROVA MALIKAXON
U2410081 GULOMJONOVA EZOZAKHON
U2410237 SOY YEKATERINA

Project Overview

Acoustic Messenger is a Python-based digital communication system designed to transmit and recover binary information through an acoustic channel. The system employs Binary Frequency Shift Keying (BFSK) modulation, in which binary symbols are represented by two distinct sinusoidal frequencies.

The project implements an end-to-end communication framework consisting of an audio transmitter, a microphone-based receiver, signal processing algorithms, and experimental evaluation tools.

The receiver uses frequency-domain analysis to identify transmitted symbols and reconstruct the original binary sequence. System performance is evaluated using the Bit Error Rate (BER).

The project also includes a direct implementation of the Discrete Fourier Transform (DFT), numerical validation against the Fast Fourier Transform (FFT), and experimental investigations of the factors affecting communication reliability.

The primary objectives are to:

Implement binary data transmission using acoustic BFSK modulation.

Recover transmitted information through frequency-domain signal analysis.

Validate the correctness of the direct DFT implementation.

Evaluate decoding accuracy under different experimental conditions.

Identify practical limitations associated with acoustic transmission and hardware characteristics.

1. System Architecture and Operating Principle

The communication system consists of two independent devices:

Transmitter: Generates and plays a BFSK-modulated acoustic signal.

Receiver: Records the transmitted signal, identifies its frequency components, and reconstructs the original binary message.

1.1 BFSK Modulation

Binary Frequency Shift Keying represents each binary symbol using a predefined carrier frequency:

Bit 0: f0 = 1000 Hz

Bit 1: f1 = 2000 Hz

The transmitted acoustic signal can be represented as:

s(t) = A × sin(2π × f × t + φ)

where:

A — signal amplitude.

f — frequency associated with the transmitted bit.

φ — signal phase.

t — time.

The transmitter generates a sequence of sinusoidal signals corresponding to the input binary message.

1.2 Communication Process

                  TRANSMITTER
                       |
                 Binary Message
                       |
                 BFSK Modulation
                       |
                Audio Generation
                       |
                    Speaker
                       |
                       v
              ACOUSTIC CHANNEL
                 (Air / Noise)
                       |
                       v
                   Microphone
                       |
                Audio Recording
                       |
             Message Synchronization
                       |
               FFT / DFT Analysis
                       |
               Frequency Detection
                       |
                Bit Reconstruction
                       |
                 BER Evaluation
                       |
                    RECEIVER

The receiver determines the frequency components within each analysis interval and uses the spectral information to classify binary symbols.

The transmitted and reconstructed bit sequences are subsequently compared to evaluate communication accuracy.

1.3 System Configuration

Parameter

Value

Modulation technique

Binary Frequency Shift Keying (BFSK)

Frequency representing bit 0

1000 Hz

Frequency representing bit 1

2000 Hz

Default bit duration

0.1 s

Evaluation message length

32 bits

Sampling frequency

44,100 Hz

Default timing offset

0 ms

Main evaluation metric

Bit Error Rate (BER)

Programming language

Python

The default transmitted bit sequence is:

10110010111000101101001110010110

1.4 Sampling Frequency Selection

The system uses a sampling frequency of 44,100 Hz, which satisfies the Nyquist sampling criterion:

fs > 2 × fmax

For the default carrier frequencies:

fmax = 2000 Hz

Minimum required sampling frequency > 4000 Hz

Selected sampling frequency = 44,100 Hz

The selected sampling frequency exceeds this requirement and is widely supported by conventional computer audio hardware.

At a bit duration of 0.1 seconds, the number of samples per transmitted bit is:

N = fs × T

N = 44,100 × 0.1

N = 4,410 samples per bit

Thus, the nominal signal contains 4,410 samples per bit, providing sufficient data for frequency-domain analysis.

2. Project Structure

The repository contains the following primary modules:

Acoustic-Messenger-by-HZ-/
│
├── transmitter.py
├── receiver.py
├── signal_analysis.py
├── dft_receiver.py
├── dft_validation.py
├── plot_test.py
├── tone_experiment.py
├── test_bits.py
├── test_spectrum.py
├── requirements.txt
├── README.md
│
└── results/
    └── dft_evaluation/

2.1 Module Descriptions

File

Function

transmitter.py

BFSK signal generation, WAV creation, and acoustic playback

receiver.py

Microphone recording, FFT-based decoding, BER calculation, and trial logging

signal_analysis.py

Direct DFT implementation and spectral analysis utilities

dft_receiver.py

DFT-based decoding of previously recorded WAV signals

dft_validation.py

Mathematical and spectral validation of DFT against FFT

plot_test.py

Statistical visualization of experimental BER measurements

tone_experiment.py

Simulated investigation of tone separation under synthetic noise

test_bits.py

Tests associated with binary decoding

test_spectrum.py

Tests associated with frequency-domain analysis

requirements.txt

Python dependencies

Additional output directories are generated during execution, including audio/, results/plots/, and results/dft_receiver/.

3. Installation and System Requirements

3.1 Software Requirements

The project requires:

Python 3

NumPy

SciPy

Matplotlib

SoundDevice

A Python environment capable of recording and reproducing audio

3.2 Hardware Requirements

The experimental implementation uses two laptops:

A transmitting laptop equipped with a functional speaker.

A receiving laptop equipped with a microphone.

Both devices must support the selected audio sampling frequency.

3.3 Repository Installation

Clone the repository:

git clone https://github.com/laziza-alx/Acoustic-Messenger-by-HZ-.git
cd Acoustic-Messenger-by-HZ-

Create a Python virtual environment:

python -m venv .venv

Activate the environment on Windows:

.\.venv\Scripts\Activate.ps1

Alternatively, on Linux or macOS:

source .venv/bin/activate

Install the required dependencies:

python -m pip install -r requirements.txt

The provided dependency file includes packages from the development environment in addition to the core signal-processing libraries.

4. System Execution

4.1 Transmitter Operation

Execute the transmitter program:

python transmitter.py

The program requests the following parameters:

Binary message

Bit duration

Frequency representing binary 0

Frequency representing binary 1

After parameter configuration, the transmitter generates the BFSK waveform, saves an audio file, and prepares the signal for acoustic playback.

4.2 Receiver Operation

Execute the receiver program on the second laptop:

python receiver.py

The receiver requires:

Audio source (microphone or existing WAV file)

Bit duration

Carrier frequencies

Timing offset

Original transmitted bit sequence

Experimental trial identifier

For a real acoustic transmission, select mic as the recording source.

4.3 Transmission Procedure

The transmission sequence is conducted as follows:

Configure identical bit durations and carrier frequencies on both devices.

Enter the original binary sequence into the receiver for subsequent BER evaluation.

Initiate microphone recording on the receiving laptop.

Activate signal playback on the transmitting laptop.

Allow the receiver to complete the recording and decoding process.

Examine the reconstructed bit sequence, BER, and diagnostic plots.

Record the trial parameters and repeat the procedure when required.

The receiver automatically stores experimental records and diagnostic visualizations.

5. Experimental Setup and Evaluation Methodology

5.1 Experimental Objective

The experimental study investigates the influence of selected transmission and reception parameters on the reliability of BFSK-based acoustic communication.

Four experimental factors are considered:

Bit Duration

Tone Separation

Background Interference

Timing Offset

5.2 Experimental Design

A controlled experimental approach is adopted.

During each experiment, one primary variable is modified while other relevant system parameters are maintained as consistently as possible.

The standard evaluation message consists of 32 binary symbols.

For each experimental configuration:

The transmitter generates the predefined binary message.

The receiver records the acoustic transmission.

The recorded signal is processed using frequency-domain analysis.

The decoded symbols are compared with the transmitted sequence.

The number of incorrectly decoded bits is determined.

BER is calculated and stored.

Measurements are repeated to evaluate variability.

Repeated trials are retained, including trials with decoding errors.

5.3 Performance Metric

The primary evaluation metric is Bit Error Rate (BER).

BER represents the proportion of transmitted bits that were incorrectly decoded by the receiver.

General formula:

BER = Number of incorrect bits / Total number of transmitted bits

For the standard 32-bit message used in this project:

BER = Number of incorrect bits / 32

Example calculation

If the receiver incorrectly decodes 2 out of 32 bits:

BER = 2 / 32

BER = 0.0625

BER = 6.25%

A BER of 0% indicates that all transmitted bits were correctly reconstructed.

A higher BER indicates an increased proportion of incorrectly decoded symbols.

5.4 Experimental Data Recording

The receiver stores individual experimental observations in:

results/trials.csv

Recorded information includes:

Trial timestamp

Input recording

Bit duration

Carrier frequencies

Timing offset

Detected message start

Transmitted bit sequence

Reconstructed bit sequence

Number of decoding errors

BER

Experimental notes

5.5 Trial Identification

Experiments are identified through structured metadata entered in the receiver's Trial note field.

The required naming conventions are:

experiment=bit_duration; trial=1
experiment=tone_separation; trial=1
experiment=background_interference; setting=quiet; trial=1
experiment=timing_offset; trial=1

For repeated measurements, the trial number is incremented while the experiment identifier is preserved.

For background interference experiments, the environmental condition is specified using the setting field.

These identifiers allow the plotting program to group measurements by experimental category and parameter value.

6. Experimental Investigations

6.1 Experiment 1 — Bit Duration

Objective

To investigate the relationship between bit duration and the accuracy of binary signal reconstruction.

Independent Variable

Bit duration (T).

Controlled Parameters

Binary message

Carrier frequencies

Timing offset

Recording environment, where practical

Methodology

The duration assigned to each transmitted bit is systematically varied.

Both transmitter and receiver are configured using the same duration for each experimental setting.

For each configuration, a predefined binary message is transmitted, recorded, and decoded.

Repeated trials are performed, and the resulting BER values are compared.

Experimental Identifier

experiment=bit_duration; trial=1

Generated Visualization

results/plots/bit_duration_ber.png

Theoretical Consideration

The number of samples representing one bit is determined by:

N = fs × T

Reducing bit duration decreases the number of samples available for frequency analysis.

Since frequency resolution is related to the observation interval, shorter durations may reduce the reliability of frequency discrimination.

The extent of this effect is evaluated using the recorded BER measurements.

6.2 Experiment 2 — Tone Separation

Objective

To investigate how the frequency difference between BFSK symbols influences decoding accuracy.

Independent Variable

Tone separation:

Δf = |f1 - f0|

Controlled Parameters

Binary message

Bit duration

Timing offset

Acoustic environment, where practical

Methodology

Different pairs of carrier frequencies are selected.

The transmitter and receiver use identical frequency configurations for each trial.

After each transmission, the received message is decoded and its BER is recorded.

Multiple trials are conducted to compare performance under different tone separations.

Experimental Identifier

experiment=tone_separation; trial=1

Generated Visualization

results/plots/tone_separation_ber.png

Theoretical Consideration

Frequency discrimination depends on the separation between spectral components and the frequency resolution of the analysis window.

When carrier frequencies are closely spaced, their spectral components may become more difficult to distinguish, particularly under noisy conditions.

The relationship between tone separation and BER is therefore investigated experimentally.

Additional Validation

The repository also contains tone_experiment.py, which performs a separate simulated investigation using synthetic noise.

Its simulated results must be distinguished from measurements obtained through physical acoustic transmission.

6.3 Experiment 3 — Background Interference

Objective

To evaluate the influence of external acoustic interference on the accuracy of binary message decoding.

Independent Variable

Environmental acoustic condition.

Experimental Conditions

Quiet environment

Background conversation

Background music

Controlled Parameters

Binary message

Bit duration

Carrier frequencies

Timing offset

Equipment arrangement, where practical

Methodology

The same binary message is transmitted under different environmental sound conditions.

The receiver records and decodes each transmission.

The corresponding BER values are used to compare the influence of background interference on signal recovery.

Experimental Identifiers

experiment=background_interference; setting=quiet; trial=1
experiment=background_interference; setting=talking; trial=1
experiment=background_interference; setting=music; trial=1

Generated Visualization

results/plots/background_interference_ber.png

Theoretical Consideration

External acoustic signals may introduce additional frequency components into the recorded waveform.

Interference near the BFSK carrier frequencies can reduce the distinction between the two transmitted symbols and increase the probability of decoding errors.

The experimental investigation examines this effect under the selected environmental conditions.

6.4 Experiment 4 — Timing Offset

Objective

To evaluate the sensitivity of the receiver to temporal misalignment between the incoming signal and the decoding intervals.

Independent Variable

Timing offset (Δt).

Controlled Parameters

Bit duration: 0.1 s

Carrier frequencies: 1000 Hz and 2000 Hz

Transmitted binary sequence



Methodology

The receiver first estimates the beginning of the transmitted message.

A configurable temporal offset is subsequently applied to the sequence of analysis windows used for bit classification.

The beginning of the analysis interval for bit i can be expressed as:

t_i = t_start + i × T + Δt

where:

t_start — detected message start.

i — bit index, beginning at zero.

T — nominal bit duration.

Δt — applied timing offset.

The offset is applied uniformly to the decoding timeline and does not accumulate across successive bits.

The transmitted waveform remains unchanged. Only the receiver's analysis intervals are displaced.

Experimental Identifier

experiment=timing_offset; trial=1

Generated Visualization

results/plots/timing_offset_ber.png

Theoretical Consideration

Temporal misalignment may cause an analysis interval to contain portions of adjacent bits.

When consecutive bits correspond to different carrier frequencies, the resulting spectrum may contain contributions from both BFSK tones.

This reduces the distinction between the spectral components used for bit classification and may increase the error rate.

The experiment evaluates the relationship between the applied timing offset and the measured BER.

7. Experimental Data Processing and Visualization

Experimental BER data are processed using:

python plot_test.py

Alternatively, explicit input and output paths may be specified:

python plot_test.py --csv results/trials.csv --output results/plots

The script reads previously recorded measurements from results/trials.csv.

Experimental observations are grouped according to the labels supplied in the Trial note field.

7.1 Visualization Method

Each experimental plot includes:

Individual BER measurements for each trial

Mean BER for each tested configuration

Minimum and maximum BER across repeated trials

Number of observations associated with each setting

A reference line corresponding to 5% mean BER

The mean BER for repeated trials is calculated as:

Mean BER = Sum of BER values / Number of trials

The 5% reference line is an evaluation criterion used for visualization and does not imply error-free decoding.

7.2 Output Files

The generated experimental figures are stored as:

results/plots/bit_duration_ber.png
results/plots/tone_separation_ber.png
results/plots/background_interference_ber.png
results/plots/timing_offset_ber.png

The plotting procedure uses recorded measurements rather than generating simulated BER values.

8. Direct DFT Implementation and FFT Validation

8.1 Mathematical Background

The Discrete Fourier Transform converts a finite sequence of time-domain samples into its frequency-domain representation.

The DFT is defined as:

X[k] = Σ x[n] × exp(-j × 2π × k × n / N)
       for n = 0, 1, ..., N-1

where:

x[n] — input signal.

X[k] — complex frequency-domain coefficient.

N — number of samples.

k — frequency-bin index.

The corresponding frequency-bin spacing is:

Δf = fs / N

8.2 Direct DFT Implementation

The project contains an explicit DFT implementation in signal_analysis.py.

The algorithm evaluates the DFT summation directly using nested loops.

Its computational complexity is:

O(N²)

The implementation is used to study the mathematical behavior of the transform and to validate frequency-domain calculations.

8.3 FFT-Based Analysis

The live receiver implemented in receiver.py uses NumPy FFT operations for computationally efficient frequency analysis.

The FFT is an efficient algorithm for evaluating the DFT and generally requires:

O(N log N)

operations for common transform lengths.

8.4 Numerical Validation

The direct DFT implementation is compared against NumPy FFT using predefined test signals.

Execute:

python dft_validation.py

The validation procedure includes three principal categories:

Mathematical Correctness

Comparison of direct DFT and FFT outputs using controlled signals with known spectral properties.

Spectral Characteristics

Evaluation of frequency resolution, windowing effects, and spectral leakage.

BFSK Frequency Analysis

Examination of signals containing the carrier frequencies used by the acoustic communication system.

The results are stored in:

results/dft_evaluation/

The recorded validation results indicate close numerical agreement between the direct DFT implementation and NumPy FFT for the tested signals.

This supports the numerical correctness of the implemented transform within the evaluated test cases.

8.5 Offline DFT Receiver

Previously recorded WAV signals can also be analyzed using the dedicated DFT receiver:

python dft_receiver.py --wav audio/your_recording.wav --bit-duration 0.1 --f0 1000 --f1 2000 --offset-ms 0 --bits 10110010111000101101001110010110

The offline receiver performs message-boundary detection, frequency analysis, binary reconstruction, and optional comparison with the original sequence.

Its diagnostic results are stored separately under:

results/dft_receiver/

9. Experimental Observations and Limitations

9.1 Performance Variability During Repeated Transmission

During repeated acoustic transmissions, variations in decoding accuracy were observed.

In some cases, the receiver produced additional errors even when the timing offset was returned to its baseline value of 0 ms.

Subsequent testing with another laptop produced different decoding results.

These observations suggest that the measured performance was influenced by factors beyond the experimentally configured timing offset.

9.2 Hardware-Dependent Frequency Detection

Differences in decoding behavior were observed when using different laptops.

Certain devices exhibited a greater tendency to incorrectly classify one binary symbol as the other.

Potential contributing factors include:

Speaker frequency response

Microphone sensitivity

Automatic gain control

Audio signal processing performed by the operating system

Differences in recording and playback hardware

These factors may modify the amplitudes of the received frequency components and influence the final binary decision.

9.3 Potential Thermal Effects

Temperature-dependent electronic noise and speaker thermal compression were considered as possible explanations for performance degradation during extended testing.

Thermal noise is associated with random electrical fluctuations in electronic components.

Speaker thermal compression may occur when elevated voice-coil temperature modifies electrical resistance and acoustic output.

However, component temperatures and thermal compression were not directly measured during the experiments.

Consequently, these mechanisms remain possible explanations rather than experimentally confirmed causes.

9.4 Experimental Limitations

The experimental study has several limitations:

Audio hardware characteristics were not identical across all test configurations.

Environmental conditions could not be perfectly controlled.

Individual experiments contained different numbers of repeated trials.

Some sources of hardware variability were observed but not independently quantified.

Temperature-related effects were not directly measured.

The experimental measurements do not establish universal performance limits for all acoustic communication systems.

These limitations must be considered when interpreting the measured BER values.

10. Conclusion

This project demonstrates the implementation of a binary acoustic communication system based on BFSK modulation and frequency-domain signal processing.

Binary messages were generated, transmitted through a laptop speaker, recorded using a microphone, and reconstructed through spectral analysis.

The project also implemented a direct DFT algorithm and evaluated its numerical correctness through comparisons with NumPy FFT.

Four experimental investigations were conducted to examine the influence of bit duration, tone separation, background interference, and timing offset on decoding accuracy.

The experimental observations further indicated that acoustic communication performance may vary with hardware characteristics and recording conditions.

Overall, the study demonstrates that reliable acoustic data transmission requires accurate frequency discrimination, appropriate timing synchronization, and sufficiently stable acoustic and hardware conditions.

Course: Signals and Systems
Institution: INHA University in Tashkent
Project: Acoustic Messenger by HZ
