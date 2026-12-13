# Technical Supplement: Duty-Cycle Scheduling, Recorder Startup Transients, and Cross-Ocean Vessel Detection for South African Hydrophones

**Author:** Sadat Bashir (Zindi username: `saadte`)

This supplement accompanies `vessel_noise_research_paper.pdf`. It documents the archive screening rules, the 120 acoustic features and classifier settings, development comparisons, simulation protocols, sensitivity tables, and external benchmark breakdowns. All numeric tables are generated directly from the study evaluation and sensitivity outputs.

## S1. Data Quality Screening, Band Support, and External Archives

### S1.1 South African Archive Screening
We exclude the unlabelled file `Test.csv` from `South_African_Real_Acoustics.zip` and screen the remaining 1,715,779 one-minute spectra across ten coastal stations with six quality checks. Together, these checks retain 1,692,208 valid spectra:
1. **Integer-minute alignment:** Discard rows whose reported timestamp deviates by more than 5 s from an integer minute.
2. **Integration duration:** Retain only one-minute spectra whose clip duration falls within 55–65 s.
3. **Duplicate removal:** Drop all rows that share the same recorder and rounded timestamp (`keep=False`), rather than keeping an arbitrary copy.
4. **Finite common-band support:** Require finite levels across all 22 common IEC 61260-1 base-10 third-octave bands from 31.6 to 3,981.1 Hz. We exclude the 5.0, 6.3, and 7.9 kHz bands because 12 kHz recordings at Bird Island and St Croix have unverified support above 4 kHz.
5. **Non-flat spectrum check:** Require a 22-band range (maximum minus minimum) of at least 1.0 dB.
6. **Placeholder exclusion:** Exclude records where all 22 bands equal the `-156.5 dB` placeholder value within `10^-3 dB`.

### S1.2 NOAA SanctSound Band Integration
Calibrated 1-min SoundTrap ST300 Hybrid Millidecade (HMD) spectra (CC BY 4.0, Google Cloud Storage bucket `noaa-passive-bioacoustic`) are integrated into IEC 61260-1 base-10 third-octave bands using exact fractional frequency-bin overlap weights. Table S1.1 checks hourly linear energy averages of these integrated spectra against NOAA's published hourly third-octave medians:

| Deployment | Analytical Role | Date Span (UTC) | Valid Min | Ship Presence (%) | Hourly Median Diff. (dB) | DOI |
|---|---|---|---:|---:|---:|---|
| `SB01_14` | Development (train) | 2021-01-26–2021-03-21 | 79,200 | 53.18% | 0.39 | https://doi.org/10.25921/ke4j-pp29 |
| `SB03_14` | Development (train) | 2021-01-26–2021-02-28 | 48,960 | 68.04% | 0.67 | https://doi.org/10.25921/ehg3-4937 |
| `SB03_16` | Held-out US | 2021-05-27–2021-07-27 | 89,280 | 54.95% | 1.03 | https://doi.org/10.25921/zc77-te72 |
| `SB01_16` | Held-out US | 2021-05-27–2021-07-27 | 89,280 | 44.28% | 1.95 | https://doi.org/10.25921/fhvj-jm31 |
| `GR01_06` | Unseen subtropical reef | 2021-04-18–2021-08-12 | 168,480 | 1.75% | 2.16 | https://doi.org/10.25921/gcpd-vg09 |

### S1.3 MovingShip Audio Conversion
Each of the ten 32 kHz FLAC vessel-passage recordings from the Canadian MovingShip Preview Subset (Zenodo record `24652482`, CC BY 4.0) is converted to 1-min third-octave spectra. We compute 1 s Hann-windowed Welch power spectral densities and integrate them over exact fractional IEC 61260-1 band edges across 31.6–3,981.1 Hz.

## S2. Calibration-Independent Features, Model Settings, and Development Checks

### S2.1 Complete 120-Feature Inventory
Every feature uses only the minutes retained by the active duty-cycle schedule; unrecorded minutes are discarded before background estimation. Trailing ambient backgrounds are past-only 25th percentiles on a 1-min grid over `[t - W, t - 15]` min, with a 15-min guard interval before minute *t*. We compute backgrounds over three horizons: 4 h (at least 6 retained minutes), 24 h (at least 10), and 72 h (at least 10). Each horizon's buffer resets across any outage longer than that horizon. Five frequency groups partition the 22 common bands: 31.6–50.1 Hz (3 bands), 63.1–125.9 Hz (4 bands), 158.5–501.2 Hz (6 bands), 631.0–1,995.3 Hz (6 bands), and 2,511.9–3,981.1 Hz (3 bands).

| Feature Group | Count | Definition |
|---|---:|---|
| Single-band excesses | 44 | Excess above 24 h and 4 h trailing 25th-percentile backgrounds for each of the 22 common bands (31.6–3,981.1 Hz). |
| Multi-horizon band-group features | 35 | Across the 5 frequency groups: 4 h, 24 h, and 72 h mean excess; `24 h - 4 h` and `72 h - 24 h` differences; most recent retained excess 20–65 min earlier; and 20–65 min change. |
| Within-burst $\pm 1$ min summaries | 30 | Across the 5 frequency groups inside the same contiguous burst (clipped to burst edges): 3-min mean, max, min, span (`max - min`), centre-minus-mean deviation, and centre-minus-max-edge contrast. |
| Spectral shape and band coherence | 11 | Simultaneous `min(e_63.1, e_125.9)` above 24 h and 4 h backgrounds; 5 inter-group spectral tilts (63–125 minus high, 63–125 minus mid, 158–501 minus high, mid minus high, and 31–50 minus 63–125 Hz); across-band SD (all 22 bands and 63–501 Hz); fractions of 63–1,000 Hz bands exceeding `+3 dB` and `+6 dB`. |
| **Total** | **120** | **All 120 features satisfy offset invariance and schedule isolation.** |

Under arbitrary per-band constant shifts $\delta_b \in [-20, +20]$ dB, the maximum feature shift is `7.63e-06` (`< 10^-4`). Randomising unrecorded minutes changes the features on retained minutes by exactly `0.0`.

### S2.2 Classifier Hyperparameters
All five classifiers are fit once on pooled winter Stellwagen Bank deployments `SB01_14` and `SB03_14` (124,774 minutes after dropping each deployment's opening 24 h background window). Both deployments receive equal total weight (`random_state = 101`):

- **1-feature logistic regression (`LR (1)`):** `StandardScaler` + `LogisticRegression(max_iter=500)` on 24 h `min(e_63.1, e_125.9)`.
- **5-feature logistic regression (`LR (5)`):** `StandardScaler` + `LogisticRegression(max_iter=500)` on `min(e_63.1, e_125.9)`, 63–125 minus 2.5–4.0 kHz tilt, 158–501 minus 2.5–4.0 kHz tilt, `24 h - 4 h` excess in 63–125 Hz, and 20–65 min lagged 63–125 Hz excess.
- **120-feature logistic regression (`LR (120)`):** `StandardScaler` + `LogisticRegression(C=0.05, max_iter=1000)` on all 120 features.
- **Gradient-boosted trees (`GBT`, primary):** `HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=100, l2_regularization=30.0, max_iter=200, learning_rate=0.05, random_state=101)`.
- **Extremely randomised trees (`Extra-Trees`):** `ExtraTreesClassifier(n_estimators=120, max_depth=10, min_samples_leaf=40, max_features=0.35, random_state=101)`.

### S2.3 Winter Cross-Site Comparisons (Local Window Width and HMM Smoothing)
Before evaluating any held-out deployment, we compared local window widths and hidden Markov smoothing across the two winter development deployments (`SB01_14` and `SB03_14`). The tempered continuous-time hidden Markov model (HMM) used a 35-min mean state duration and emission temperature `0.20` (`vessel_noise/sensitivity.py`) to handle gaps between bursts. Strong minute-to-minute autocorrelation still pushed posterior probabilities toward 0 and 1, which worsened both Brier score and bias-removed daily MAE at every window width:

| Local Window | Direction | GBT Cont. AUROC | GBT Brier | GBT Bias-Rem. MAE (cont. / 3x5, pp) | HMM Cont. AUROC | HMM Brier | HMM Bias-Rem. MAE (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Single-minute (0 min) | `SB01_14 -> SB03_14` | 0.7829 | 0.1903 | 10.66 / 10.71 | 0.7451 | 0.2704 | 19.14 |
| Single-minute (0 min) | `SB03_14 -> SB01_14` | 0.7343 | 0.2295 | 11.20 / 11.19 | 0.7227 | 0.2674 | 14.07 |
| ±1 min (3-min burst window) | `SB01_14 -> SB03_14` | 0.7987 | 0.1806 | 10.08 / 10.15 | 0.7572 | 0.2541 | 17.95 |
| ±1 min (3-min burst window) | `SB03_14 -> SB01_14` | 0.7448 | 0.2221 | 11.02 / 11.03 | 0.7320 | 0.2606 | 13.63 |
| ±7 min (15-min burst window) | `SB01_14 -> SB03_14` | 0.8021 | 0.1769 | 10.49 / 10.53 | 0.7536 | 0.2508 | 19.08 |
| ±7 min (15-min burst window) | `SB03_14 -> SB01_14` | 0.7454 | 0.2157 | 11.39 / 11.09 | 0.7301 | 0.2667 | 13.75 |

### S2.4 Schedule-Matched vs. Continuous Training (Winter `SB01_14 -> SB03_14`, GBT)
To compare schedule-matched and continuous training at equal sample size (about 79,000 minutes), the `1x15` and `3x5` training sets pooled four non-overlapping start offsets (`0, 15, 30, 45` min for `1x15`; `0, 5, 10, 15` min for `3x5`). Continuous 60-min/h training yields slightly higher AUROC (`+0.0017` to `+0.0036` over `3x5`) on every target schedule, whereas schedule-matched training yields slightly lower Brier scores (`-0.0020` to `-0.0025`):

| Training Schedule | Eval Continuous (AUROC / Brier) | Eval 1x15 (AUROC / Brier) | Eval 3x5 (AUROC / Brier) | Eval 3x5 1st-Min Excl. (AUROC / Brier) |
|---|---:|---:|---:|---:|
| Continuous (60 min/h) | 0.7987 / 0.1806 | 0.7825 / 0.1902 | 0.7869 / 0.1890 | 0.7875 / 0.1894 |
| 1x15 (raw) | 0.7882 / 0.1799 | 0.7718 / 0.1880 | 0.7728 / 0.1885 | 0.7731 / 0.1886 |
| 3x5 (raw) | 0.7970 / 0.1786 | 0.7802 / 0.1877 | 0.7835 / 0.1866 | 0.7839 / 0.1869 |

## S3. Simulation Protocols, Test Signals, and Pre-Specified Criteria

### S3.1 Schedule Subsampling and Empirical ST600 Impulse Pool
- **Start-offset averaging:** Pure sampling error (`|S - D|`) averages over all unique integer-minute start offsets (`60` for hourly schedules, `20` for `3x5`). Trailing-background simulations average over 12 evenly spaced start offsets (every 5 min) for hourly schedules (`1x15`, `1x13`, `2x7.5`) and 10 evenly spaced offsets (every 2 min) for `3x5`. Paired contrasts use only calendar days that are valid under every schedule being compared.
- **Empirical ST600 startup impulse pool:** The impulse pool holds all 773 field bursts recorded by duty-cycled ST600 loggers at Cape Recife (`8210_ST600`, $n=456$) and Riy Banks (`8230_ST600`, $n=317$). For each burst, we subtract the median spectrum of the remaining minutes from the first minute (pooled medians `+31.05 dB` at 63.1 Hz and `+32.90 dB` at 125.9 Hz). In ST600 simulations, random 22-band draws from this pool are added to each burst's opening minute before background estimation.
- **MovingShip ambient preamble:** MovingShip clips last 12–48 min, which is shorter than the 24 h background window. Primary benchmarks therefore prepend a 180-min synthetic ambient preamble set to each clip's 15th percentile per band plus 1.2 dB SD Gaussian noise. A 5-min gap separates the preamble from real audio so the preamble never enters the $\pm 1$ min window. Table S5.2 also reports strictly causal GBT initialisation from each clip's opening 3 min.

### S3.2 Simulated Acoustic Test Signals
Four test signals are added to a 36 h stationary background (a linear spectral slope from 82 dB at 31.6 Hz to 58 dB at 3,981.1 Hz plus 1.2 dB SD independent Gaussian noise):
1. **60-min ship plateau:** `+5` to `+10 dB` across 31.6–501.2 Hz, tapering linearly to `0–0.3 dB` at 2.5–4.0 kHz (inside this plateau, 11-min contrast $Y$ drops to `-1.01 dB`).
2. **180-min smooth wind ramp:** Half-sine envelope peaking at `+5 dB` (31.6 Hz) to `+10 dB` (3,981.1 Hz).
3. **60-min uniform broadband increase:** Flat `+8 dB` across all 22 bands.
4. **1-min impulse:** `+30 dB` across 31.6–398.1 Hz for a single minute.

| Simulated Signal | LR (1) | LR (5) | LR (120) | GBT | Extra-Trees |
|---|---:|---:|---:|---:|---:|
| Stationary ambient baseline | 0.490 | 0.518 | 0.550 | 0.531 | 0.465 |
| 60-min low-frequency ship plateau | 0.762 | 0.735 | 0.655 | 0.630 | 0.558 |
| 180-min smooth half-sine wind ramp | 0.666 | 0.839 | 0.938 | 0.879 | 0.876 |
| 60-min uniform +8 dB broadband rise | 0.716 | 0.843 | 0.942 | 0.891 | 0.884 |
| 1-min +30 dB low-frequency impulse | 0.972 | 0.989 | 0.088 | 0.588 | 0.543 |

### S3.3 Pre-Specified Criteria and Multiple-Testing Families
All acceptance thresholds were fixed before evaluating any held-out deployment (parameters in `config/study_config.json`; RB denotes Richards Bay). Family-wise error is controlled with Holm-Bonferroni correction across three separate families: South African prospective holdouts ($m=6$), South African secondary holdouts ($m=9$), and held-out US Stellwagen Bank deployments ($m=6$).

| Criterion | Pre-Specified Requirement (Holm $p < 0.05$) | Observed Outcome | Status |
|---|---|---|---|
| **Criterion 1** | Prospective Richards Bay 2024 without transients: 95% CI of $\text{MAE}(3\times5) - \text{MAE}(1\times15) < 0$ and drop $\ge 0.50$ pp | $-0.58$ pp $[-0.83, -0.35]$, Holm $p = 0.0024$ | **PASS** |
| **Criterion 2** | Prospective Richards Bay 2024 under ST600 simulation: entire 95% CI of raw $3\times5 - 1\times15 > +3.0$ pp AND 1st-min excluded 95% CI $< 0$ | Raw $+10.53$ pp $[+9.65, +11.35]$; Excl. $-0.48$ pp $[-0.74, -0.26]$ (both Holm $p = 0.0024$) | **PASS** |
| **Criterion 3** | Held-out `SB03_16` and `SB01_16`: GBT beats 11-min $Y$ by $\ge +0.15$ AUROC AND $3\times5$ lifts passage detection by $\ge +10$ pp | AUROC $+0.322$ / $+0.333$; Detection $+17.3$ / $+20.2$ pp (all Holm $p = 0.0024$) | **PASS** |
| **Unseen Reef** | `GR01_06`: exploratory habitat transfer test (no pass threshold) | GBT AUROC $0.627$, bias $+58.8$ pp; sampling MAE $-56.5\%$, uncalibrated GBT AIS hits $63.1\% \to 87.1\%$ | Reported verbatim |

## S4. South African Sensitivity Tables

### S4.1 Bootstrap Block-Width Sensitivity (24 h, 48 h, and 96 h Blocks; No Transients, `3x5 - 1x15`)
Table S4.1 compares non-overlapping 24 h, 48 h, and 96 h calendar-block bootstrap intervals for the no-transient `3x5 - 1x15` daily MAE difference (raw two-sided block $p$-values in parentheses):

| Holdout Span | Point Diff. (pp) | 24 h Blocks [95% CI] ($p$) | 48 h Blocks [95% CI] ($p$) | 96 h Blocks [95% CI] ($p$) |
|---|---:|---|---|---|
| RB 7005 Jan–Apr '24 (Prospective, 64 d) | -0.58 | 64: [-0.82, -0.36] (0.0004) | 33: [-0.83, -0.35] (0.0004) | 18: [-0.84, -0.33] (0.0004) |
| St Croix 8321 Jun '24+ (Prospective, 13 d) | -0.88 | 13: [-1.51, -0.29] (0.0024) | 7: [-1.57, -0.14] (0.0256) | 4: [-1.68, +0.04] (0.0924) |
| St Croix 8321 >=45% cov. (Sensitivity, 49 d) | -0.91 | 49: [-1.20, -0.62] (0.0004) | 43: [-1.22, -0.61] (0.0004) | 26: [-1.22, -0.58] (0.0004) |
| Durban 8230 Oct–Dec '25 (Secondary, 30 d) | -1.13 | 30: [-1.57, -0.72] (0.0004) | 16: [-1.55, -0.67] (0.0004) | 8: [-1.56, -0.68] (0.0004) |
| St Croix 8321 Apr–May '24 (Secondary, 41 d) | -0.82 | 41: [-1.07, -0.59] (0.0004) | 21: [-1.08, -0.61] (0.0004) | 11: [-1.15, -0.54] (0.0004) |
| RB 7005 May '24 (Secondary, 16 d) | -0.95 | 16: [-1.53, -0.47] (0.0004) | 9: [-1.59, -0.38] (0.0004) | 5: [-1.79, -0.43] (0.0004) |

### S4.2 One-Sided vs. Two-Sided Burst-Edge Exclusion (Without Transients, MAE in pp)
To check whether a recorder that also glitches at burst shutdown would overturn the schedule ranking, we excluded both the first and last minute of every burst. Even though this leaves only 9 usable minutes per hour under `3x5` versus 13 under `1x15`, `3x5` still lowers daily MAE by 0.40–1.07 pp across every holdout:

| Holdout Span | 1st-Min Excl. `1x14` | 1st-Min Excl. `3x4` | Diff. (`3x4 - 1x14`) | Both-Edges Excl. `1x13` | Both-Edges Excl. `3x3` | Diff. (`3x3 - 1x13`) |
|---|---:|---:|---:|---:|---:|---:|
| RB 7005 Jan–Apr '24 (Prospective, 64 d) | 1.76 | 1.28 | -0.48 | 1.82 | 1.43 | -0.40 |
| St Croix 8321 Jun '24+ (Prospective, 13 d) | 1.98 | 1.12 | -0.86 | 2.03 | 1.25 | -0.78 |
| St Croix 8321 >=45% cov. (Sensitivity, 49 d) | 2.55 | 1.68 | -0.87 | 2.63 | 1.85 | -0.78 |
| Durban 8230 Oct–Dec '25 (Secondary, 30 d) | 2.46 | 1.35 | -1.11 | 2.55 | 1.48 | -1.07 |
| St Croix 8321 Apr–May '24 (Secondary, 41 d) | 1.70 | 0.93 | -0.77 | 1.74 | 1.03 | -0.71 |
| RB 7005 May '24 (Secondary, 16 d) | 1.63 | 0.76 | -0.87 | 1.66 | 0.84 | -0.82 |

### S4.3 Development Threshold and Background-Window Sensitivity (Pure Sampling MAE in pp)
Table S4.3 reports pure daily sampling MAE (`|S - D|`, using the dense reference background) across alternative occupancy thresholds and trailing background windows on three development series:

| Development Series | Window / Threshold | `1x15` | `2x7.5` | `3x5` | `3x5 - 1x15` |
|---|---|---:|---:|---:|---:|
| Richards Bay 2019 (94 d) | 24 h / 3 dB | 2.53 | 1.75 | 1.66 | -0.87 |
| Richards Bay 2019 (94 d) | 24 h / 6 dB (primary) | 2.19 | 1.54 | 1.47 | -0.72 |
| Richards Bay 2019 (94 d) | 24 h / 9 dB | 1.78 | 1.20 | 1.07 | -0.70 |
| Richards Bay 2019 (94 d) | 6 h / 6 dB | 2.25 | 1.58 | 1.47 | -0.79 |
| Richards Bay 2019 (94 d) | 72 h / 6 dB | 2.14 | 1.53 | 1.38 | -0.77 |
| Richards Bay 7005 Dev (2022–23, 149 d) | 24 h / 3 dB | 2.53 | 1.95 | 1.61 | -0.92 |
| Richards Bay 7005 Dev (2022–23, 149 d) | 24 h / 6 dB (primary) | 2.13 | 1.67 | 1.30 | -0.83 |
| Richards Bay 7005 Dev (2022–23, 149 d) | 24 h / 9 dB | 1.82 | 1.46 | 1.17 | -0.65 |
| Richards Bay 7005 Dev (2022–23, 149 d) | 6 h / 6 dB | 2.10 | 1.65 | 1.31 | -0.79 |
| Richards Bay 7005 Dev (2022–23, 149 d) | 72 h / 6 dB | 2.14 | 1.67 | 1.35 | -0.80 |
| Saldanha 5350 (2023, 47 d) | 24 h / 3 dB | 2.46 | 1.61 | 1.29 | -1.17 |
| Saldanha 5350 (2023, 47 d) | 24 h / 6 dB (primary) | 2.70 | 1.53 | 1.24 | -1.46 |
| Saldanha 5350 (2023, 47 d) | 24 h / 9 dB | 2.73 | 1.34 | 0.95 | -1.78 |
| Saldanha 5350 (2023, 47 d) | 6 h / 6 dB | 2.63 | 1.48 | 1.08 | -1.55 |
| Saldanha 5350 (2023, 47 d) | 72 h / 6 dB | 2.66 | 1.51 | 1.20 | -1.46 |

## S5. External Benchmark Breakdowns (AccessAIS and MovingShip)

### S5.1 NOAA AccessAIS Independent Vessel Verification (Ten Sampled Weekly Dates)
We sampled five weekly dates at Stellwagen Bank (`SB03_16`) and five at Gray's Reef (`GR01_06`), separating moving vessels (`<= 5 km`, `>= 2 kn`) from slow or stationary craft. Table S5.1 compares analyst-reviewed ship overlap during those tracks against day-shifted null controls (moving each track to the same clock time on another sampled date at the same mooring) and against minutes with no AIS track within 10 km:

| Deployment | Sampled Dates (2021) | Moving <=5 km | Reviewed Ship Overlap (AIS <=5 km / Shifted Null / No AIS <=10 km) | Median 63/125 Excess (AIS <=5 / No AIS, dB) | Mean GBT (AIS <=5 / No AIS) | Passage Detection (`1x15` / `2x7.5` / `3x5` / `3x5` excl.) |
|---|---|---:|---|---|---|---|
| Stellwagen Bank (SB03_16) | 2021-06-02, 2021-06-16, 2021-06-30, 2021-07-07, 2021-07-21 | 24 (68 <=10 km) | 85.6% / 69.9% / 60.8% | +7.76 / +0.69 | 0.804 / 0.664 | 81.3% / 90.3% / 92.9% / 91.7% |
| Gray's Reef (GR01_06) | 2021-05-05, 2021-05-26, 2021-06-16, 2021-07-07, 2021-07-28 | 7 (12 <=10 km) | 29.1% / 0.0% / 1.0% | -0.42 / +1.17 | 0.590 / 0.637 | 63.1% / 86.9% / 87.1% / 78.6% |

### S5.2 Canadian MovingShip Preview Subset (Per-Hull Breakdown, 10 Vessels)
Across the ten MovingShip passages, offset-averaged GBT passage detection rises from `57.5%` (`1x13`) and `58.3%` (`1x15`) to `83.3%` (`2x7.5`), `92.0%` (`3x5`), and `89.5%` (`3x5` with first-minute exclusion). Detections within $\pm 2$ min of closest point of approach (CPA) rise from `31.6%` (`1x15`) to `45.0%` (`3x5`):

| Passage ID (`SCVIP-` prefix omitted) | Dur. (min) | CPA Excess (dB) | CPA GBT (Preamble / Causal 3-min) | CPA LR (5) | GBT `1x15` (%) | GBT `2x7.5` (%) | GBT `3x5` (%) | GBT `3x5` Excl. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20200501T104310945Z-MMSI316014750` | 48 | +28.0 | 0.969 / 0.969 | 1.000 | 91.7 | 100.0 | 100.0 | 100.0 |
| `20200510T183842814Z-MMSI316011408` | 23 | +20.9 | 0.981 / 0.981 | 0.999 | 58.3 | 83.3 | 100.0 | 100.0 |
| `20200512T145302170Z-MMSI366983840` | 41 | +18.5 | 0.963 / 0.968 | 0.997 | 75.0 | 100.0 | 100.0 | 100.0 |
| `20200513T055646548Z-MMSI367018680` | 37 | +28.5 | 0.974 / 0.967 | 1.000 | 75.0 | 100.0 | 100.0 | 100.0 |
| `20200517T065214587Z-MMSI316034963` | 18 | +15.6 | 0.960 / 0.957 | 0.990 | 50.0 | 75.0 | 95.0 | 90.0 |
| `20200517T192027158Z-MMSI316115000` | 12 | +8.7 | 0.964 / 0.964 | 0.932 | 41.7 | 66.7 | 70.0 | 65.0 |
| `20200522T145459539Z-MMSI367105510` | 24 | +11.7 | 0.963 / 0.941 | 0.976 | 58.3 | 100.0 | 100.0 | 100.0 |
| `20200525T000415756Z-MMSI368637000` | 14 | +11.6 | 0.977 / 0.977 | 0.973 | 41.7 | 66.7 | 80.0 | 75.0 |
| `20200526T185656934Z-MMSI316011407` | 17 | +15.5 | 0.982 / 0.982 | 0.996 | 50.0 | 75.0 | 90.0 | 85.0 |
| `20200528T211456294Z-MMSI316001245` | 16 | +16.4 | 0.967 / 0.976 | 0.992 | 41.7 | 66.7 | 85.0 | 80.0 |

## S6. Software Environment, Runtime, and Core Tests

- **Software environment:** Open-source Python 3.12 (`numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`, `netCDF4`, `soundfile`, `matplotlib`). Exact runtime versions are pinned in `requirements.txt` inside `vessel_noise_repro_code.zip`, and `pytest` is listed as an optional development dependency in `pyproject.toml`.
- **Runtime and memory (16-core Linux machine):** Running `python run_all.py --sa-zip /path/to/South_African_Real_Acoustics.zip --out-dir ./repro_out` (`vessel_noise/evaluate.py --max-workers 10` plus figure rendering) completes in **36.4 min** wall-clock time at **7.60 GiB** peak RAM. Passing `--include-sensitivity` re-runs the development window and threshold sweeps (`vessel_noise/sensitivity.py`, **61.6 min**). Re-rendering all five figures from saved reports (`--figures-only`) takes **4 s**.
- **Core mathematical tests (`tests/test_core.py`, 6 tests via `pytest`):** Check exact fractional HMD-to-third-octave integration, the Eq. (1)–(2) error decomposition identity, exact `0.0` schedule-mask isolation and `< 10^-4` gain-offset invariance across local window widths, past-only trailing-quantile causality across outage resets, schedule minute counts and first-minute exclusion immunity, and 0% eligibility of 11-min contrast $Y$ under `3x5`.
