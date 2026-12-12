<h1 align="center">OrigoVar</h1>

<p align="center">
  <a href="https://github.com/FPalizban/OrigoVar/actions/workflows/test.yml"><img alt="synthetic end-to-end test" src="https://github.com/FPalizban/OrigoVar/actions/workflows/test.yml/badge.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3670A0">
  <img alt="Snakemake 8.30" src="https://img.shields.io/badge/snakemake-%E2%89%A58.30-039475">
  <img alt="No GPU needed" src="https://img.shields.io/badge/GPU-not%20needed-6E665A">
  <a href="https://fpalizban.github.io/OrigoVar/"><img alt="Interactive page" src="https://img.shields.io/badge/interactive-page-2F5DA8"></a>
</p>

<p align="center"><b>Where did this variant come from?</b><br>
OrigoVar gives every small variant in <b>one</b> whole-genome sample an origin, without a matched normal.</p>

<p align="center"><a href="https://fpalizban.github.io/OrigoVar/"><b>Open the interactive page →</b></a> &nbsp;·&nbsp; <a href="#quick-start-no-data-needed">Quick start</a> &nbsp;·&nbsp; <a href="#when-to-use-origovar">When to use</a> &nbsp;·&nbsp; <a href="#main-results">Results</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a></p>

---

## Why OrigoVar

In pediatric leukemia, a clean matched normal sample is often not available: blood and bone marrow can contain the leukemia itself, and skin or remission samples are often not collected. Without a normal sample it is hard to know whether a variant is

| Origin | Meaning |
|---|---|
| 🟦 **germline** | inherited, present in every cell |
| 🟥 **somatic** | acquired by the leukemia |
| 🟪 **CH-like** | acquired by normal blood cells (clonal-hematopoiesis-like) |
| 🟩 **artifact** | made by sequencing or mapping errors |
| 🟨 **unresolved** | not clear enough to assign; kept for review, not forced into a class |

OrigoVar (from the Latin *origo*, "origin") learns these classes from simple expert rules (**weak supervision**), adds the **tumor fraction** of the sample, and keeps uncertain variants in an **unresolved layer**. Its accuracy is measured on **truth genomes that it never sees during training**. It is designed for samples with a **low tumor fraction**, where rare private germline variants are the main source of false somatic calls.


## When to use OrigoVar

OrigoVar is built for **one whole-genome sample with no matched normal and a low tumor fraction**, on standard short-read WGS (about 35×; no deep or targeted sequencing needed). Typical cases:

* blood or bone-marrow samples with a low leukemic fraction,
* samples taken during or after treatment,
* early-detection and other studies where a matched normal was never collected.

The lowest tumor fraction we tested is 10%, and lower depths were not tested. At high tumor fraction, clonal somatic variants reach the heterozygous VAF range and look germline, and a panel of normals alone is the better filter. This happens from 40% tumor on SEQC2, where copy-number gains raise somatic VAFs, and only at 90% on the spike-ins, where mutations were placed at half the tumor fraction.

## Main results

All numbers come from the paper and from [`results/tables`](results/tables). Accuracy is always measured on truth genomes that the models never saw.

**At low tumor fraction (10–30%)**

| What was measured | OrigoVar | Panel of normals (98 controls) |
|---|---|---|
| Private germline variants recovered (in no database and no control) | **72–85%** | 0% (impossible by design) |
| True somatic variants lost when used as a germline filter (SEQC2 10% / 20% / spike-ins 30%) | **0.5% / 2.3% / 0%** | 6.6% / 5.9% / 4.1% |
| Mutect2 tumor-only somatic precision after filtering (SEQC2 10% tumor) | **0.16 → 0.58** | 0.16 → 0.41 |
| Mutect2 tumor-only somatic F1 after filtering (SEQC2 10% / spike-ins 30%) | **0.17 → 0.28 / 0.06 → 0.35** | 0.17 → 0.25 / 0.06 → 0.20 |

When a matched normal is available, paired Mutect2 tumor/normal calling remains the reference (precision 0.99 or higher); OrigoVar is for samples without one.

**Overall**

| What was measured | Result |
|---|---|
| Germline F1 on SEQC2 mixtures / spike-in genomes | **0.92–0.98 / 0.99** |
| Tumor fraction, estimated vs true (SEQC2) | **r = 0.98**, median absolute error 0.05 |
| Private germline F1 vs the label model it learned from | higher on every truth genome (+0.005 to +0.07) |
| Agreement with weak labels on held-out patients | macro-F1 0.92 — this is *agreement*, not accuracy |
| CH-range variants (VAF < 0.1) at 35× | below the detection limit |

<details>
<summary><b>Read these results carefully</b></summary>

* **Agreement is not accuracy.** Every learner trained on OrigoVar's weak labels agreed well with them. Gradient boosting agreed best (0.996) but was not more accurate. Simple learners trained on the same weak labels reached accuracy close to the full model: the framework (weak labels, features, sample context) drives performance. See Supplementary Table S4 of the paper.
* **OrigoVar is a germline filter, not a standalone somatic caller.** Without a normal, mapping artifacts and the remaining private germline variants look somatic; single-sample somatic precision was 0.10 or lower.
* **Conformal coverage** held on spike-in genomes (germline 0.94, target 0.90) but not on SEQC2 (0.49–0.89).

</details>

<p align="center">
  <img src="results/figures/Fig4_low_tumor_fraction.png" alt="Four bar charts at 10 and 20 percent tumor on SEQC2 and 30 percent on spike-in genomes: OrigoVar recovers most private germline variants, loses few true somatic variants, and raises Mutect2 tumor-only precision and F1" width="860"><br>
  <sub><b>OrigoVar at low tumor fraction.</b> A: private germline variants recovered. B: true somatic variants lost by each germline filter. C, D: Mutect2 tumor-only precision and F1 after filtering; paired tumor/normal (hatched) is the reference.</sub>
</p>

## How it works

```mermaid
flowchart LR
  A["Blood WGS<br/>one sample, no normal"] --> B["FreeBayes 1.3.6<br/>Manta 1.6"]
  C["98 unrelated controls<br/>background only"] --> VB
  B --> VA["View A<br/>allele evidence"]
  B --> VB["View B<br/>reads + controls"]
  B --> CX["Context<br/>tumor fraction"]
  VA --> LF["13 labelling functions<br/>vote or abstain"]
  CX --> LF
  LF --> LM["Label model (EM)<br/>weak labels, no truth"]
  LM --> EM["End model<br/>TabM-style ensemble"]
  VA & VB & CX --> EM
  EM --> CP["Conformal sets<br/>α = 0.1"]
  CP --> O1["germline"] & O2["somatic"] & O3["CH-like"] & O4["artifact"] & O5["unresolved"]
  style O1 fill:#2F5DA8,color:#fff,stroke:#2F5DA8
  style O2 fill:#C4462E,color:#fff,stroke:#C4462E
  style O3 fill:#86418F,color:#fff,stroke:#86418F
  style O4 fill:#178A6C,color:#fff,stroke:#178A6C
  style O5 fill:#B8810F,color:#fff,stroke:#B8810F
```

1. **Evidence.** FreeBayes calls SNVs and indels; Manta calls structural variants. *View A* holds allele-level evidence (VAF, depth, quality, gnomAD, ClinVar, gene sets, distance to structural variants). *View B* holds read-level evidence and background from unrelated controls, and none of the inputs of the rules.
2. **Sample context.** The tumor fraction is estimated from allelic imbalance at heterozygous sites (beta-binomial model, easy regions). It is reported only when at least 20 Mb of the genome is imbalanced; otherwise likelihoods are averaged over 0.2–0.9.
3. **Weak supervision.** Thirteen labelling functions vote for a class or abstain. A data-programming label model, fitted by EM **without truth labels**, learns how reliable each rule is and gives a probabilistic weak label.
4. **End model.** A TabM-style ensemble MLP: two hidden layers of 256 units (ReLU, dropout 0.15), eight members that share the weights and have their own scaling vectors. Trained with generalized cross-entropy (q = 0.7) plus masked-feature reconstruction, then temperature scaling. Written in NumPy, so **no GPU** is needed.
5. **Uncertainty.** Split conformal prediction (α = 0.1) separates resolved calls from the unresolved layer.
6. **Validation.** Public SEQC2 tumor/normal mixtures and somatic mutations spiked into held-out control genomes (BAMSurgeon). Comparators: Mutect2 tumor-only and tumor/normal, the earlier rule set, a population filter and a cohort panel of normals.

**Training data.** Only case genomes are used for training; no control and no truth genome. Variants with a weak-label probability of at least 0.6 are sampled up to 30,000 per class per patient. Evaluation uses patient-level splits.

## Quick start (no data needed)

The synthetic test simulates a small cohort, controls, spiked genomes and SEQC2-like mixtures, and runs **every** analysis step: features, tumor fraction, labelling functions, label model, all model variants, cross-validation, conformal calibration, benchmark, cohort summaries, figures and report. It takes about 6 minutes on 4 cores.

```bash
git clone https://github.com/FPalizban/OrigoVar && cd OrigoVar
conda env create -f envs/origovar.yaml && conda activate origovar
python tests/make_synthetic.py --out /tmp/origovar_test --repo .
TEST_CORES=4 python tests/run_chain.py /tmp/origovar_test/config/config.yaml   # ends with "CHAIN OK"
```

With Docker:

```bash
docker build -t origovar -f docker/Dockerfile .
docker run --rm origovar bash -c "python tests/make_synthetic.py --out /tmp/t --repo . && python tests/run_chain.py /tmp/t/config/config.yaml"
```

## Run on your own data

Requirements: Linux, conda (Miniforge), GRCh38 BAM/CRAM files, and a SLURM cluster for whole genomes (any Snakemake executor works). Everything is written inside one project folder that you choose.

```bash
cp config/config.example.yaml config/config.yaml   # set paths: CRAMs, reference, resources
export ORIGOVAR_PROJECT=/path/to/project            # environments, caches and results go here
bash run.sh setup        # conda environments (once)
bash run.sh resources    # gnomAD AF, panel of normals, GIAB difficult regions (once)
bash run.sh sheets       # finds and checks the CRAMs, picks the held-out spike-in controls
bash run.sh check        # pre-flight checks and dry run
bash run.sh go           # whole analysis in the background, with a supervisor that checks each stage
bash run.sh status       # progress and stage checks
```

Every job uses at most 20 cores and 200 GB (section `slurm` of `config.yaml`). Finished steps are kept, so `bash run.sh go` can be run again after any interruption.

### Outputs

For every genome, OrigoVar writes a prediction table (Parquet) with one row per alternate allele:

| Column | Meaning |
|---|---|
| `chr`, `pos`, `ref`, `alt` | the variant |
| `p_germline`, `p_somatic`, `p_CH_like`, `p_artifact` | calibrated class probabilities (mean of the 8 ensemble members) |
| `pred` | most likely origin |
| `member_spread` | disagreement between ensemble members |
| `weak_label`, `weak_confidence` | the label-model weak label, for comparison |
| `set`, `set_size` | conformal set (`germline`, `somatic`, `artifact`, `germline\|somatic` or `none`); `set_size` ≠ 1 marks the unresolved layer |

The tumor-fraction context of each genome is written to the sample-context table (`tumor_fraction`, `tumor_fraction_method`).
The run also writes the benchmark tables, the cohort summaries, the figures and a plain-text report (`slurm_logs/final_check.txt`).

## The public SEQC2 benchmark

[`benchmark/seqc2/build_seqc2_mixtures.sh`](benchmark/seqc2/build_seqc2_mixtures.sh) rebuilds the SEQC2 truth set from public data only. It downloads the SEQC2 v1.2 truth and the WGS reads of HCC1395 (SRR7890824) and HCC1395BL (SRR7890827), aligns them, and mixes tumor reads into normal reads at 10, 20, 40, 60 and 80%, downsampled to 35×.

```bash
bash benchmark/seqc2/build_seqc2_mixtures.sh /path/to/seqc2_out /path/to/GRCh38_no_alt.fa 16
```

It needs about 1.5 TB at peak. Then point the `seqc2` section of `config.yaml` at the output folder.

## Reproduce the paper tables, figures and page

```bash
python scripts/check_paper_numbers.py        # every number quoted in the paper vs results/tables -> "ALL 52 CHECKS PASSED"
```

From a finished run (all steps are light and read finished outputs only):

```bash
python scripts/collect_results.py config/config.yaml                                     # results bundle of the run
python scripts/export_public_results.py <results_bundle> .                               # aggregate tables -> results/tables
bash scripts/private_germline.sh                                                         # germline accuracy by rarity (small SLURM job)
python scripts/private_germline_tables.py slurm_logs/PRIVATE_GERMLINE_REPORT.txt results/tables
python scripts/build_site_data.py <results_bundle> .                                     # -> docs/data/origovar_data.js
python paper/make_figures.py <results_bundle> results/figures                            # Fig. 2-4 and Supplementary Fig. S1-S2
python scripts/check_paper_numbers.py                                                    # the paper's numbers again
```

The paper's results bundle contains cohort data and is not public; every number shown in the paper and on the page is in [`results/tables`](results/tables), and the check above runs on every push.

## Repository layout

| Path | Contents |
|---|---|
| [`origovar/`](origovar) | Python package: features, tumor fraction, labelling functions, label model, end model, conformal, benchmark, figures |
| [`workflow/Snakefile`](workflow/Snakefile) | the whole pipeline |
| [`run.sh`](run.sh) | one entry point: setup, resources, sheets, check, go, status, test |
| [`scripts/`](scripts) | callers, BAMSurgeon wrapper, Mutect2, stage checks, supervisor, germline accuracy by rarity (`private_germline.py`), export of public results |
| [`config/`](config) | example configuration and curated gene sets |
| [`benchmark/seqc2/`](benchmark/seqc2) | public SEQC2 truth-set builder |
| [`tests/`](tests) | synthetic end-to-end test |
| [`results/`](results) | aggregate tables and figures of the paper |
| [`paper/`](paper) | scripts for the paper figures |
| [`docs/`](docs) | interactive page (GitHub Pages) |
| [`envs/`](envs), [`docker/`](docker), [`profiles/`](profiles) | conda environments, container, SLURM profile |

## Funding

This work was supported by the Institutional Development Funds from the Children's Hospital of Philadelphia to the Center for Applied Genomics, and the Children's Hospital of Philadelphia Endowed Chair in Genomic Research to Hakon Hakonarson.

## Contact

Questions and issues: please open a [GitHub issue](https://github.com/FPalizban/OrigoVar/issues).
