# Brake temperature ordering

Minimal reproduction package for *Finite-Time Identification of Brake Temperature Ordering Under Unknown Fade Laws and Bounded Measurement Errors*.

## Run

Use Python 3.12 and NumPy. From the package root, in a fresh virtual environment, run

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The default run checks package file hashes, enumerates the finite ordering designs and sign decision tree, checks the P5 sampling bounds in floating point and summarizes archived comparison rows. It is offline and does not rerun the sensors or plant. The table below lists the full calculations.

| Command | Calculation | Extra requirements |
|---|---|---|
| `python reproduce.py --download` | Table 7, S84, calibration by run, 200 shifts | curl, network, about 370 MB of WHU input |
| `python reproduce.py --whu /path/to/Calibration` | Same calculations on local WHU files | 17 files listed in yaw/inputs.csv |
| `python reproduce.py --angles` | Simulate 4000 development, 9600 R2 and 9600 R3 queries for Table 8 and the associated calibration comparison | g++ with C++17 on 64-bit Linux |
| `python reproduce.py --angles --download` | Both calculations | Both sets of requirements |

Use a writable directory and allow approximately 1 GB of free disk space for a full run. The scripts write under output/ and replace earlier generated results there. Use normal Python with assertions enabled. Tested with Python 3.12, NumPy 2.3.5 and GCC 14.2 on x86-64 Linux. The exact numerical comparisons can expose platform differences. The raw replay and angle calculations compare generated CSV rows with expected/yaw.csv and expected/angles.csv.

## How to interpret the results

- orders.py enumerates 22 placements, binary designs and the opposite-side sign tree. intervals.py checks selected grid and window inequalities against phase.csv. These numerical checks complement the proofs. They do not establish the full interval enclosures.
- yaw/replay.py reads compensated rates and a reference from [i2Nav-WHU IMU-Array, Group 1](https://github.com/i2Nav-WHU/IMU-Array/tree/d99396149a03cf1d4cf400313a8fadd407d1547a/Calibration). The data remain with the original provider. Consult its terms before downloading. All 17 SHA-256 hashes are checked before the analysis. No third-party measurements are bundled.
- Each of 1479 backgrounds supplies a control and both signs of a prescribed signal. The joint test accepts 11 signed records. The late contrast at calibration fractions 0.002 and 0.02 gives respectively 59 and 234 correct, 0 and 1 wrong, and 4 and 29 control declarations at the reference alignment. Calibration excludes the entire run under evaluation. The analysis is retrospective. The 200 shifts reuse the same acquisition.
- In counts.csv, M is the number of backgrounds averaged per group. The signed denominator is twice the group count. For B=0 the last columns give observed counts. For B>0 they bound the counts for an additional initial-rate component of magnitude at most B in microradians per second along the nominal attenuation vector. A correct lower bound cannot be added to a wrong upper bound to infer exact coverage. The late contrast uses six of the nine available reports and has no one-fault guarantee.
- angles/study.py first calibrates thresholds on ties and then generates two sets of simulations. In results.csv, select jitter_us=10, calibrate_us=10 and policy=clean for Table 8. Columns right5 and tie_calls have denominators of 1200 each. The fault adds 4096 counts to one left-front query code. The supplementary transfer comparison uses the protected policy where indicated. R2 and R3 are specified alternatives. They do not reconstruct the missing historical F2 and F3 parameters.

This package covers selected results only. It does not include the paper, earlier simulation archives, vehicle trials, installation certificates, or raw third-party files. Simulated directions superimposed on stationary noise do not measure detection accuracy on a braking vehicle.
