# Changelog

## 1.0.0 (2026-12)

First public release.

* Four origin classes (germline, somatic, CH-like, artifact) plus a conformal unresolved layer.
* Tumor-fraction context from allelic imbalance.
* 13 labelling functions, EM label model, TabM-style ensemble end model (NumPy, no GPU).
* Truth-set benchmark: SEQC2 mixtures and BAMSurgeon spike-in genomes; Mutect2 tumor-only and tumor/normal comparators; germline filter.
* Synthetic end-to-end test, Docker container, SLURM profile.
* Numbers are rounded half up everywhere (page and paper checks), so an F1 of 0.245 shows as 0.25.
* Germline accuracy by variant rarity (`scripts/private_germline.py`): private germline variants and the cost of germline filtering.
* Results tables rebuilt from a results bundle (`export_public_results.py`, `private_germline_tables.py`) and every number quoted in the paper checked against them (`check_paper_numbers.py`, also run in CI).
* Interactive results page in `docs/`.
