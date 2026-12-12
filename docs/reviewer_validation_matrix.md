# Reviewer validation matrix — MEX-D-26-02648

Status meanings: **Open** = not computationally verified; **Documented** = audit requirement specified; **Verified** requires traceable execution evidence.

| Reviewer | Concern | Evidence required | Status |
|---|---|---|---|
| R1-1 | Permanent release, pinned versions, configuration, execution | DOI/tag, clean environment, full log, participant outputs, ethics | Open |
| R1-2 | Fixed Task 10A/10B values and ambiguous CSV discovery | Computed lineage, assertions, explicit input manifest | Open |
| R1-3 | Signed/repeated/missing/overlapping markers | All-subject audit and independent manual sample | Open |
| R1-4 | 250/500 µV, ICA, filter, Baseline A | Settings, sensitivity outputs, independent selection rationale | Open |
| R1-5 | 15 vs 9 epochs; dwPLI variants | Epoch manifests and parameter-grid outputs | Open |
| R1-6 | Secondary comparisons, FDR, paired dz | Adjusted full tables, exploratory designation, paired unit | Open |
| R1-7 | Validation, Figure 1, Table 10, Figure 6 | Traceable outputs and revised legends | Open |
| R2-1 | T1_V1 versus T1_V4 equivalence | Original task documentation or explicit confounding limitation | Open |
| R2-2 | 167 marker accuracy | Source-by-source count, all-subject verification, blinded/manual sample | Open |
| R2-3 | n=15, CIs and replication | Participant-level CIs, power limitations, external replication scope | Open |
| R2-4 | Ocular/muscle/motion artifacts | Alternative preprocessing sensitivity | Open |
| R2-5 | Nine epochs and spectral settings | Epoch/window/multitaper parameter sweep | Open |
| R2-6 | Relative vs absolute/aperiodic | Absolute PSD and aperiodic sensitivity | Open |
| R2-7 | Secondary theta tests and multiplicity | Analysis provenance and FDR family definitions | Open |
| R2-8 | Public reproducibility and ethics | Release, versions, outputs, source ethics verification | Open |

**No item should be marked Verified until the underlying data and complete pipeline have been executed and checked.**
