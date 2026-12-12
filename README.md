# Marker-aware EEG pipeline — MethodsX revision
**MEX-D-26-02648:** *A Marker-Aware, Baseline-Sensitive EEG Analysis Pipeline for Generative-AI-Assisted Academic Writing*.

This is the executable review revision, not a claim of independent-cohort validation. The original exploratory notebook remains available in Git history at commit `1b6e13cc23b2a0c0063f744102b6d30c89473190`. The current notebook is a small entry point to the same tested Python pipeline.

## Data and reproducible execution
1. Obtain the public EEG RKI dataset, OpenNeuro [ds008496 version 1.0.3](https://doi.org/10.18112/openneuro.ds008496.v1.0.3) (CC0; alternatively the [NEMAR copy](https://doi.org/10.82901/nemar.on008496), v1.0.0). Follow the source data-use and institutional requirements. The analysis requires the original continuous .set/.fdt recordings and BIDS metadata, **not a checked-in copy**. The manifest verifies all 30 recording SHA-256 digests/sizes against the original git-annex keys and all 48 analysis metadata Git-blob hashes against the pinned upstream tree. The actual rerun used the byte-identical NEMAR archive; it did not access a personal Desktop directory.
2. From the repository root, use Python 3.12.16 (verified Linux execution; other operating systems are not certified):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verified.txt
export EEG_DATA_ROOT=/path/to/the/BIDS/dataset
python -m unittest discover -s tests -v
python -m eeg_pipeline --data-root "$EEG_DATA_ROOT" --out results/run-001
python tools/verify_run.py --run results/run-001 --out results/verification-001.json
```

The output directory must be new or empty. Every input, scientific intermediate, selected epoch, inferred quantity, manifest, table and figure has an explicit filename. The runner fails on missing/mismatched inputs or incomplete primary cohorts. It records the executed configuration, package versions, timestamps and warnings, and SHA-256 hashes of all completed outputs. The historical benchmarks in `config/legacy_reference.json` are comparison targets only, never computational or plotting inputs.

## What changed
- `eeg_pipeline/io.py`: read the named continuous EEG and marker channels directly, distinguish raw marker pulses from sparse EEGLAB/BIDS entries, independently check every nonzero raw sample, strictly pair signed baseline boundaries, preserve repeated task codes and select the first complete closed Active sequence structurally.
- `eeg_pipeline/core.py`: explicit MNE FIR and average reference, phase-contained earliest eligible epochs, 250/500 µV primary screen; stricter thresholds, state-blind ocular/muscle/transient proxies, diagnostic FastICA, and a 50-Hz notch sensitivity.
- `eeg_pipeline/run.py`: common A/B/task exposure up to 30 s (same task samples for both baselines), correct continuous band integration and relative power; absolute power, natural-log ratios, robust log-log aperiodic residuals and legacy median-power log ratios retained as distinct estimands.
- MNE-Connectivity 0.7.0 multitaper `wpli2_debiased`, 91 unique sensor edges, negative estimates retained; independent NumPy/SciPy formula check; fixed nine 2-s epochs as the primary all-participant comparison. A complete 36-setting grid of duration/count/bandwidth records infeasible settings and eligible cohorts, including 10-epoch sensitivity.
- `eeg_pipeline/stats.py`: exact participant-level group and paired tests, 10,000 stratified or paired bootstrap replicates, paired mean-difference d_z, full BH families; all 54 secondary phase contrasts also corrected together. No prospective registration is asserted.
- `eeg_pipeline/report.py`: regenerates 13 PNG/PDF figures (including graphical abstract) and 12 LaTeX table fragments from explicit calculated CSVs. No shape/size-based CSV discovery or manually injected effect values.

## Executed review evidence (2026-12-12 UTC)
See [evidence](evidence/) and [validation matrix](docs/reviewer_validation_matrix.md).
- 15/15 recordings completed (8 Active, 7 Passive), 167 raw pulses; all 15 independent raw-stream checks passed.
- 18 EEGLAB event entries and 18 BIDS event rows; 14 raw-pulse correspondences within 3 samples, four nonmatching entries in sub-003. This validates source timing reconstruction, not unrecorded behavioral semantics.
- 196 common matched epochs per state; 405 fixed-nine connectivity epochs; 288 within-Active epochs.
- 61 real-data estimator cross-checks, maximum absolute difference 7.77e-16; seven unit tests passed.
- 91/91 historical rounded numerical benchmarks reproduced, including original absolute-power log ratios and original Hamming/half-open endpoint analysis. The original manuscript inaccurately described the absolute-power estimator as a relative-power contrast; the corrected primary estimates are intentionally different.
- Two clean full executions produced identical bytes for all 47 numerical CSVs. Final verifier checked all 90 hashed outputs.

**Interpretation:** No corrected primary group spectral, global connectivity, network, or four-phase omnibus effect was established. One secondary frontal theta pairwise contrast met within-feature BH adjustment; none met adjustment across all 54 comparisons. Beta connectivity direction is not uniformly stable across the parameter grid. All results are bounded to this dataset and montage, not a demonstration of general AI-related cognitive effects.

Public evidence contains aggregate results and source-marker audit counts only. Full per-participant feature/selection outputs should remain in the investigator's private run directory; do not commit original EEG or bulky derivatives. Original ethics approval/consent must be confirmed by the investigators; the source archive does not supply an approval identifier. Publish an archival release/DOI only after author review. Keep the review branch draft until these non-computational requirements are complete.
