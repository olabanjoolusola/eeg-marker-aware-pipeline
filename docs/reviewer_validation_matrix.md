# Reviewer validation matrix — MEX-D-26-02648

**Computational evidence, not a journal acceptance or independent-data replication.** Complete run status and checksum manifest are in `evidence/`; every full output can be regenerated using the README. Review materials and manuscript are maintained privately.

| Concern | Implemented and executed evidence | Status |
|---|---|---|
| R1-1 reproducibility | `config/ds008496_v1.0.3_manifest.json`, pinned requirements, single CLI, `evidence/run_status.json`, `run_manifest.json`, `verification.json`, 47/47 identical repeated numerical CSVs | Computational gate passed; archival DOI and original ethics documentation outstanding |
| R1-2 hard-coded consolidation | `eeg_pipeline/report.py` explicitly reads named calculated CSVs; `legacy_reference_checks.csv`: 91/91 rounded historical comparisons | Verified; correct absolute-vs-relative labeling and regenerate all visuals |
| R1-3 event reconstruction | `io.py`, unit tests, `marker_audit_counts.csv`; 167 raw pulses, 18 sparse SET/TSV entries each; no arbitrary merged repetitions; sub-003 discrepancy explicit | Verified at recording-stream level; no unrecorded event semantics inferred |
| R1-4 preprocessing, baseline | `core.py`, `baseline_inference.csv`, all artifact scenarios and notch sensitivity; A first by temporal rule, B comparison, no prospective preregistration | Executed; sensor-only artifact classification remains exploratory |
| R1-5 matching and connectivity | `run.py`, `connectivity_grid_coverage.csv`, `connectivity_grid_global.csv`; same task epochs under A/B; 61 independent formula checks | Verified; longer windows and higher counts limited by actual exposure |
| R1-6 statistics | `stats.py`, full primary spectral/network tables, 9 omnibus and 54 pairwise tests; 6-within-feature and 54-all-pairwise adjustments; 10,000 participant bootstraps | Verified computationally; secondary contrasts exploratory |
| R1-7 validation/reporting | Generated workflow, graphical abstract, PSD IQR envelopes, complete inference tables, and numerical provenance; dataset-limited method demonstration | Executed; manuscript separate |
| R2-1 task equivalence | Marker-defined Active T1_V1 vs Passive T1_V4; first task durations and exposure capped, task semantics not established | Confounding limitation |
| R2-2 167 markers | `io.py`, independent checks on all nonzero samples; explicit source discrepancies | Verified pulse reconstruction; no ground-truth behavioral timing |
| R2-3 small n | All primary analyses include n=8/7, exact inference, CIs, LOO; subset sizes shown in grid | Verified; independent cohort not claimed |
| R2-4 artifact sensitivity | Amplitude 150/300 and 100/200, state-blind slow/high-frequency/transient proxies, ICA, 50-Hz notch | Executed; no independent EOG/EMG/motion channels |
| R2-5 settings | 36 settings including 2, 3, 4-s windows, 6/9/10/15 counts and 1/2/4-Hz bandwidths; six settings all 15, 10 epochs 8/6 | Executed for eligible cohorts, infeasible settings documented |
| R2-6 absolute/aperiodic | Matched relative, absolute, log absolute, legacy median-log and log-log residual metrics in `spectral_inference.csv` | Executed; residual is exploratory, not full peak-model parameterization |
| R2-7 secondary theta | All adjusted pairwise values; no corrected omnibus; no all-54 corrected contrast | Verified; not confirmation of a four-phase effect |
| R2-8 reproducibility/ethics | SHA-pinned review branch and execution artifacts; source metadata public CC0 | Computational gate passed; original approval/consent and archival release still require author confirmation |

The names of the concerns are summaries; journal peer-review reports are not reproduced here.
