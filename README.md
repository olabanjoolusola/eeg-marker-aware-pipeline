# Marker-aware EEG pipeline — MethodsX reproducibility review

Manuscript: **MEX-D-26-02648**, *A Marker-Aware, Baseline-Sensitive EEG Analysis Pipeline for Generative-AI-Assisted Academic Writing*.

## Current status (reviewer revision)

The repository currently includes `MethodsX_EEG_Analysis.ipynb`. It is an exploratory, multi-stage notebook, **not yet a verified one-command reproduction** of the paper. The notebook contains machine-specific paths and its committed cells have no saved execution outputs. Do **not** interpret manuscript numerical values or illustrations as independently reproduced until an end-to-end execution has been recorded and compared.

### Reproduction prerequisites

1. Obtain the original EEG dataset from its authoritative public dataset page and follow its terms and ethics documentation. Do not upload participant recordings to this repository.
2. Install Python and the scientific packages used by the notebook in a clean environment. Capture the actual versions with `python -m pip freeze > environment-verified.txt` after a successful run; this file must be reviewed before release. No pinned versions are asserted without testing.
3. Set `EEG_DATA_ROOT` to the local BIDS dataset directory (for example `export EEG_DATA_ROOT=/path/to/eeg-data`).
4. Run `python tools/repro_audit.py --notebook MethodsX_EEG_Analysis.ipynb --out audit.json` to identify notebook portability and traceability risks. **This is a static audit, not EEG execution.**
5. Run the analysis on an independent working copy after replacing the notebook's hard-coded `ROOT` assignments with `Path(os.environ["EEG_DATA_ROOT"])`. Save a clean execution log and participant-level tables; independently compare every manuscript table/figure to computed files.

### Reviewer validation gates

- **Markers:** audit every participant against original EEGLAB event entries and BIDS TSV; manually inspect an independent sample; document signed indices, duplicates, overlaps and missing boundaries.
- **Task equivalence:** report Active T1_V1 and Passive T1_V4 as marker-defined intervals, not behaviorally equivalent without external documentation.
- **Artifacts:** compare threshold-based primary preprocessing against ocular/muscle/motion sensitivity approaches; record exclusions.
- **Connectivity:** compare epoch counts (including 9 and 10), window lengths and spectral parameters; distinguish Hilbert from multitaper dwPLI and report the final estimator.
- **Spectral:** examine absolute PSD and aperiodic components alongside 4–30 Hz relative band power.
- **Inference:** use participant-level tests, documented correction families, adjusted p-values, bootstrap units and intervals; distinguish exploratory contrasts.
- **Traceability:** remove fixed results from manuscript table and figure generation unless they are explicit, checked reference values.

### Repository hygiene

Do not commit raw `.set`, `.fdt`, participant-level sensitive data, local paths, credentials or bulky derived EEG files. Reviewer responses must distinguish *implemented*, *executed*, and *independently verified* work. The current branch is an audit foundation; **it does not claim to resolve the scientific sensitivity analyses**.
