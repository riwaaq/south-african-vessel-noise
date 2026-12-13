# Duty-Cycle Scheduling, Recorder Startup Transients, and Cross-Ocean Vessel Detection

`vessel-noise` reproduces the held-out evaluations and five publication figures for `vessel_noise_research_paper.pdf`, accompanied by the Technical Supplement in `docs/SUPPLEMENT.md` and `docs/SUPPLEMENT.pdf`. The package runs on CPU hardware in Python 3.11 or 3.12 and distributes no competition files, external audio, or credentials. Competition `Test.csv` is excluded throughout.

## Installation

Download `South_African_Real_Acoustics.zip` from the Zindi competition Data page. On Debian or Ubuntu, install `libsndfile1` for FLAC decoding, then install the Python dependencies and editable package:

```bash
sudo apt-get update && sudo apt-get install -y libsndfile1
pip install -r requirements.txt
pip install --no-deps -e .
```

## Running the reproduction

Execute the held-out evaluation and figure renderer with one command:

```bash
python run_all.py --sa-zip /path/to/South_African_Real_Acoustics.zip --max-workers 8
```

`run_all.py` validates CLI arguments, streams public archives directly from their official repositories, fits the five calibration-independent classifiers on pooled `SB01_14` and `SB03_14` spectra, evaluates the held-out US, NOAA AccessAIS, Canadian MovingShip, and South African archives into `repro_out/eval/evaluation_report.json`, and renders all five PDF and PNG figures into `repro_out/figures/`. To run the six core mathematical invariance tests separately, install the optional dev dependency (`pip install -e ".[dev]"`) and execute `pytest`.

Public datasets fetched automatically during execution:

- **NOAA SanctSound HMD 1-min spectra and ship intervals (CC BY 4.0):** public GCS bucket `noaa-passive-bioacoustic` (`SB01_14`, `SB03_14`, `SB03_16`, `SB01_16`, `GR01_06`).
- **NOAA AccessAIS daily archives (public domain):** MarineCadastre bulk CSV files for five weekly dates each on `SB03_16` and `GR01_06`.
- **ONC MovingShip Preview Subset (CC BY 4.0):** Zenodo record `24652482` (`MovingShip Preview Subset.zip`).

Pass `--include-sensitivity` to recompute the development window comparisons, simulated signal tests, and South African threshold sweeps from scratch instead of reading the precomputed aggregate file `data_summaries/sensitivity_summary.json` for Appendix Figure A1. Pass `--figures-only` (without `--sa-zip`) to re-render all five figures from saved outputs in `--out-dir/eval`.

To execute the same workflow in Jupyter, open `reproduce.ipynb` or run:

```bash
SA_ZIP_PATH=/path/to/South_African_Real_Acoustics.zip \
  jupyter nbconvert --to notebook --execute --inplace reproduce.ipynb
```

## Repository layout

| Path | Role |
|---|---|
| `run_all.py` | CLI entrypoint running evaluation and figure rendering |
| `reproduce.ipynb` | Jupyter notebook calling `run_all.py` and printing summary metrics |
| `pyproject.toml`, `requirements.txt` | Package metadata, Ruff and Pytest settings, and pinned CPU dependencies |
| `config/study_config.json` | Local window width, seeds, bootstrap settings, day thresholds, and AIS dates |
| `docs/SUPPLEMENT.md`, `docs/SUPPLEMENT.pdf` | Accompanying Technical Supplement (Sections S1 to S6) |
| `data_summaries/sensitivity_summary.json` | Aggregate development summary used for Appendix Figure A1 |
| `vessel_noise/bands.py` | IEC 61260-1 third-octave bands and spectral density integration |
| `vessel_noise/schedules.py` | Duty-cycle masks (`1x15`, `2x7.5`, `3x5`, `1x13`, edge exclusions), error decomposition, and mask-isolation check |
| `vessel_noise/features.py` | Outage-split trailing quantile, 120 offset-invariant features, 11-min contrast Y, five classifiers, and Markov probability smoother |
| `vessel_noise/stats.py` | Calendar-block bootstrap intervals, minute-weighted CIs, Holm-Bonferroni correction, and JSON helpers |
| `vessel_noise/sa_archive.py` | South African minute screening, ST600 startup transient extraction, and episode-duration metrics |
| `vessel_noise/sa_eval.py` | South African dense-deployment schedule evaluation and ten-station coastal map calculations |
| `vessel_noise/noaa.py` | Public GCS NOAA SanctSound HMD NetCDF and ship-interval ingestion with hourly median comparison |
| `vessel_noise/ais.py` | Public NOAA AccessAIS streaming filter and geometric encounter grouping |
| `vessel_noise/movingship.py` | Zenodo MovingShip FLAC pairing, Welch PSD conversion, and 10-passage evaluation |
| `vessel_noise/evaluate.py` | Held-out US, AccessAIS, MovingShip, and South African evaluation runner |
| `vessel_noise/sensitivity.py` | Development window comparisons, simulated acoustic signals, and South African threshold sweeps |
| `vessel_noise/figures.py` | Native A4-width figure renderer (`fig1` to `fig4` and `figA1`) |
| `tests/test_core.py` | 6 core mathematical, offset-invariance, mask-isolation, and causality tests |
