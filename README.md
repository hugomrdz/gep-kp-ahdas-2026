# GEP Generation Hyper-Heuristic for the 0/1 Knapsack Problem

We provide the complete reproducibility artifact for *A Preliminary Study on Gene Expression Programming as a Generation Hyper-Heuristic for Solving the 0/1 Knapsack Problem*, accepted at AHDAS 2026. The repository implements Cândida Ferreira's Gene Expression Programming from scratch, evolves item-priority expressions for four families of 0/1 knapsack instances, evaluates them against an exact dynamic-programming oracle, and reproduces the paper's tables, statistical tests, supplementary experiments, and publication figures. The principal experiment comprises 30 deterministic runs, 15,150 fitted models, and a balanced 300-instance holdout with 75 instances from each of DEF, MAXP, MAXPW, and MINW.

## Repository layout

```text
.
├── build_generalization_notebook.py  # Builds the executable study notebook
├── instances/                        # 500 source instances, n=100 and C=64
├── results/                          # Immutable campaign CSVs and summary tables
├── analysis/                         # Split, table, statistical, and phenotype code
│   └── results/                      # Derived analysis tables
├── experiments/                      # Supplementary experimental configurations
│   └── results/                      # Retained models and summaries
└── figures/                          # Shared style, plotting code, and final figures
    └── figs/                         # PDF, PNG, and SVG outputs
```

The experiment does not use a third-party GEP package. `analysis/phenotype_analysis.py` contains the independently reconstructed decoder and greedy packer used to cross-check all 30,000 stored Class and Global selections.

## Environment

We used Python 3.14.3. To recreate the pinned environment:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Instances and balanced split

We use the 500 `n=100`, `C=64` files distributed with Plata-González et al. (2019). Training files are indexed `000`--`024`, and the balanced test set uses files `025`--`099` in each family. Content hashing identifies 25 Train-matching Test files in each of MAXP, MAXPW, and MINW, for 75 duplicate files in total; the balancing rule also excludes DEF files `000`--`024`. The retained split therefore has 100 training files and 300 content-unique test files, with 75 test files per family. `analysis/results/instance_split.csv` lists every retained file.

The instance source is described in:

> Plata-González, L. F., Amaya, I., Ortiz-Bayliss, J. C., Conant-Pablos, S. E., Terashima-Marín, H., and Coello Coello, C. A. (2019). Evolutionary-based tailoring of synthetic instances for the knapsack problem. *Soft Computing*, 23, 12711--12728.

## Main 30-run campaign

For run `r` in `1,...,30`, the base seed is

```text
b_r = 20,260,731 + r - 1
```

The per-model offsets are:

- Specialist model `j`: `1009(j + 1)`;
- Class model `k`: `200,000 + 1009k`, with `k = 0,1,2,3` for DEF, MAXP, MAXPW, and MINW;
- Global model: `400,000`.

To build and execute the complete campaign:

```bash
python build_generalization_notebook.py
python -m jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace gep_generalization_study.ipynb \
  --ExecutePreprocessor.timeout=0
```

The generated notebook has `RUN_EXPERIMENTS = True`. It writes the four raw campaign files under `results/` and checks model counts, oracle bounds, packing feasibility, run coverage, and saved Global histories.

## Rebuild tables and statistical results

Run these commands from the repository root:

```bash
python analysis/split_check.py
python analysis/build_result_tables.py
python analysis/statistical_tests.py
python analysis/statistical_analysis.py
python analysis/build_summary_tables.py
python analysis/phenotype_analysis.py
```

The expected headline means are Class GEP `99.82%`, Global GEP `98.83%`, the class-label rule `99.86%`, and universal MAXPW `93.34%`. The corresponding exact-solution rates are `82.63%`, `61.61%`, `82.67%`, and `22.00%`. The paired Class-minus-Global difference is `1.00` percentage point with a 95% run-level interval of `[0.88, 1.11]`. The omnibus statistics are Friedman `chi-square(3) = 491.56` and Iman-Davenport `F(3,897) = 359.85`; the whole-set Class-minus-Global Wilcoxon statistic is `W = 1376` with Holm-adjusted `p = 2.95e-28`. The within-family Wilcoxon statistics are DEF `W = 198`, MAXP `W = 43`, MAXPW `W = 81`, and MINW `W = 21`.

## Rebuild figures

Every plotting program imports `figures/figstyle.py`. Run the legibility-specific Figure 5/6 program last so those two files retain their 10-point source annotations:

```bash
python figures/make_effectiveness_figures.py
python figures/make_interpretability_figures.py
python figures/make_convergence_figures.py
python figures/make_figures_5_6.py
```

The final vector and raster outputs are written under `figures/figs/`.

## Supplementary experiments

The five scripts preserve population 72, tournament size 4, three elites, 70% one-point recombination, mutation probability `2/17` per locus, the original fitness function, training files, decoder, oracle, and seed formulas. Set `GEP_EXPERIMENT_RESULTS` to an empty output directory to execute a configuration without replacing the supplied results:

```bash
GEP_EXPERIMENT_RESULTS=tmp/context python experiments/ablation_context_terminals.py
GEP_EXPERIMENT_RESULTS=tmp/budgets python experiments/budget_100_200.py
GEP_EXPERIMENT_RESULTS=tmp/leave_one_out python experiments/leave_one_family_out.py
GEP_EXPERIMENT_RESULTS=tmp/unary_minus python experiments/unary_minus.py
GEP_EXPERIMENT_RESULTS=tmp/fitness python experiments/fitness_sensitivity.py
```

On an Apple M2 Pro, the observed command times were approximately 98 seconds for context-terminal ablation, 22 minutes for the 100/200-generation budgets, 5 minutes for leave-one-family-out, 113 seconds for unary minus, and 11 minutes for fitness-weight sensitivity. `experiments/results/` contains the retained expressions, per-run measurements, exact rates, paired intervals, and behavioural signatures. The optional legacy `C=128` inventory is included only as a recorded compatibility check; its 50 source instances are not part of the paper and are intentionally omitted.

## Citation

```bibtex
@inproceedings{moreno-rodriguez2026gepknapsack,
  author    = {Hugo A. Moreno-Rodriguez and José Carlos Ortiz-Bayliss},
  title     = {A Preliminary Study on Gene Expression Programming as a Generation Hyper-Heuristic for Solving the 0/1 Knapsack Problem},
  booktitle = {AHDAS 2026, MICAI 2026 Workshops},
  publisher = {Springer},
  series    = {Lecture Notes in Computer Science / Lecture Notes in Artificial Intelligence},
  year      = {2026}
}
```

## Licence

We release the code and accompanying materials under the MIT License. See `LICENSE`.
