# Final experimental design and reproducibility protocol

## AHDAS 2026 GEP generation hyper-heuristic for the 0/1 knapsack problem

This document records the final camera-ready experimental protocol for *A Preliminary Study on Gene Expression Programming as a Generation Hyper-Heuristic for Solving the 0/1 Knapsack Problem*. It incorporates the final data-balancing decision, the 30-run stochastic design, the normalized `MINW` directory name, generation-by-generation Global expression tracking, the corrected statistical protocol, the independent decoder check, and the additional robustness experiments completed after the examiners' recommendations.

The public artifact is <https://github.com/hugomrdz/gep-kp-ahdas-2026>. We implement Cândida Ferreira's Gene Expression Programming (GEP) directly; no third-party GEP package is used. The canonical executable source is [`build_generalization_notebook.py`](build_generalization_notebook.py), which generates `gep_generalization_study.ipynb`. The supplied campaign CSVs are the frozen reference results for the paper.

This protocol separates three kinds of evidence:

1. **Primary generalization evidence:** Class GEP and Global GEP on the same 300 unseen, content-unique, balanced holdout instances.
2. **Deterministic reference evidence:** the class-label rule and the universal MAXPW rule on those same 300 instances.
3. **Diagnostic or supplementary evidence:** Specialist GEP is fitted to the instance on which it is scored and is therefore not a holdout estimate; the five camera-ready experiments change one stated design component at a time.

### Contents

- [Canonical sources and precedence](#1-canonical-sources-and-precedence)
- [Research question and comparison structure](#2-research-question-and-comparison-structure)
- [Optimization problem and exact oracle](#3-optimization-problem-and-exact-oracle)
- [Instances, provenance, and final holdout](#4-instances-provenance-and-final-holdout)
- [From GEP chromosome to a feasible packing](#5-from-gep-chromosome-to-a-feasible-packing)
- [Evolutionary configuration](#6-evolutionary-configuration)
- [Seeds and stochastic pairing](#7-seeds-and-stochastic-pairing)
- [Training regimes, evaluation scopes, and campaign volume](#8-training-regimes-evaluation-scopes-and-campaign-volume)
- [End-to-end execution walkthrough](#9-end-to-end-execution-walkthrough)
- [Execution-integrity contract](#10-execution-integrity-contract)
- [Metrics and statistical protocol](#11-metrics-and-statistical-protocol)
- [Final primary results](#12-final-primary-results-replication-targets)
- [Final camera-ready changes](#13-final-changes-incorporated-for-the-camera-ready-study)
- [Supplementary experiments](#14-examiner-motivated-supplementary-experiments)
- [Replication acceptance checklist](#15-minimal-replication-acceptance-checklist)
- [Scope and interpretation limits](#16-scope-and-interpretation-limits)

## 1. Canonical sources and precedence

If two derived documents disagree, use the sources below in this order.

| Purpose | Canonical artifact |
|---|---|
| GEP representation, decoder, fitness, operators, seeds, regimes, and raw-output construction | [`build_generalization_notebook.py`](build_generalization_notebook.py) |
| Source instance layout and format | [`instances/FORMAT.md`](instances/FORMAT.md) and `instances/{Train,Test}/{DEF,MAXP,MAXPW,MINW}/*.kp` |
| Exact retained split | [`analysis/results/instance_split.csv`](analysis/results/instance_split.csv) |
| Frozen models, evaluations, histories, and baselines | [`results/`](results/) |
| Headline metrics and validation flags | [`analysis/results/result_metrics.json`](analysis/results/result_metrics.json) |
| Wilcoxon, Friedman, Iman--Davenport, and McNemar results | [`analysis/statistical_tests.py`](analysis/statistical_tests.py), [`analysis/statistical_analysis.py`](analysis/statistical_analysis.py), and [`analysis/results/`](analysis/results/) |
| Independently reconstructed decoder and packer | [`analysis/phenotype_analysis.py`](analysis/phenotype_analysis.py) |
| Camera-ready experimental variants | [`experiments/common.py`](experiments/common.py), the five scripts in [`experiments/`](experiments/), and [`experiments/results/`](experiments/results/) |
| Publication figures | [`figures/`](figures/) |
| Software versions | [`.python-version`](.python-version) and [`requirements.txt`](requirements.txt) |

The ordinary SymPy simplification stored for a model is a display aid. The executable semantics are always the protected GEP expression, so the `gene`, `orf`, and `expression` columns take precedence over `ordinary_simplification` if protected division matters.

## 2. Research question and comparison structure

The study asks whether GEP can evolve an interpretable item-priority formula that acts as a generation hyper-heuristic for 0/1 knapsack instances, and how much is gained by giving the deployment procedure the instance-family label.

The primary comparison is paired by run and by holdout instance:

- **Class GEP:** four formulas per run, one trained on each family and applied only to unseen instances bearing that family label;
- **Global GEP:** one label-free formula per run, trained on all four families and applied unchanged to every unseen instance;
- **class-label rule:** a deterministic oracle-of-labels baseline that applies DEF, MAXP, MAXPW, or MINW according to the supplied family label;
- **universal MAXPW:** a deterministic, label-free profit-density baseline applied to all instances.

The **Specialist** regime fits one formula to one instance. It answers whether the fixed representation and search procedure can fit individual instances, but it does not estimate generalization and is never mixed into the primary holdout tests.

## 3. Optimization problem and exact oracle

For an instance with items $i=1,\ldots,n$, profit $p_i$, weight $w_i$, capacity $C_{KP}$, and binary decision $x_i$, the objective is

$$
\max \sum_{i=1}^{n} p_i x_i
\quad\text{subject to}\quad
\sum_{i=1}^{n} w_i x_i \le C_{KP},
\qquad x_i\in\{0,1\}.
$$

The oracle is the dynamic program in [`solve_exact_dp`](build_generalization_notebook.py#L518-L538). It uses an $(n+1)\times(C_{KP}+1)$ integer table, so its time and memory complexities are $O(nC_{KP})$. Backtracking reconstructs one optimal selection. The oracle is used to normalize fitness and validate solutions; the optimum is not exposed as a terminal to GEP.

For model $g$ and instance $j$,

$$
Q_j(g)=\frac{\operatorname{profit}_j(g)}{\operatorname{optimum}_j},
\qquad
\operatorname{quality}_{j}(g)=100Q_j(g)\%,
$$

and

$$
\operatorname{gap}_{j}(g)=100\left(1-Q_j(g)\right)
=100\frac{\operatorname{optimum}_j-\operatorname{profit}_j(g)}{\operatorname{optimum}_j}\%.
$$

A solution is exact only when its integer profit equals the DP optimum. Every saved packing must satisfy packed weight $\le C_{KP}$ and profit $\le$ the DP optimum.

## 4. Instances, provenance, and final holdout

### 4.1 Provenance and file format

We use the 500 files distributed with Plata-González et al. (2019), rather than regenerating them locally:

> L. F. Plata-González, I. Amaya, J. C. Ortiz-Bayliss, S. E. Conant-Pablos, H. Terashima-Marín, and C. A. Coello Coello, “Evolutionary-based tailoring of synthetic instances for the knapsack problem,” *Soft Computing*, vol. 23, pp. 12711--12728, 2019.

Because the instances were not regenerated, there is no local generator seed or stopping criterion to reproduce. The exact `.kp` files committed in this artifact are the replication inputs.

The directory layout is:

```text
instances/
├── Train/
│   ├── DEF/    25 files
│   ├── MAXP/   25 files
│   ├── MAXPW/  25 files
│   └── MINW/   25 files
└── Test/
    ├── DEF/    100 files
    ├── MAXP/   100 files
    ├── MAXPW/  100 files
    └── MINW/   100 files
```

Train and Test deliberately use the same spelling, `MINW`. The loader rejects any family directory other than `DEF`, `MAXP`, `MAXPW`, or `MINW` ([loader validation](build_generalization_notebook.py#L252-L292)).

Each file contains no column-name row. Its first row is `number_of_items, capacity`, followed by exactly that many `weight, profit` rows. All 500 files have $n=100$ items and $C_{KP}=64$; all capacities, weights, and profits are positive integers. Some profits are printed with decimal notation, but the strict loader requires their numeric values to be integral.

### 4.2 Defensive content check

The parsed-content fingerprint is

```python
sha256(concatenate([capacity], weights, profits).astype(int64).tobytes())
```

([implementation](build_generalization_notebook.py#L246-L249)). This ignores inconsequential newline and decimal-format differences. It found the following Train-matching files among the 400 files supplied under Test:

| Family | Supplied Test files | Parsed-content matches to Train |
|---|---:|---:|
| DEF | 100 | 0 |
| MAXP | 100 | 25 |
| MAXPW | 100 | 25 |
| MINW | 100 | 25 |
| **Total** | **400** | **75** |

This check prevents leakage; it is not a research factor or a proposed duplicate-detection contribution.

### 4.3 Final advisor-balanced split

The final rule is deterministic ([implementation and assertions](build_generalization_notebook.py#L308-L359)):

1. Use the 25 files indexed `000`--`024` in each Train family for fitness.
2. Remove from primary evaluation every Test file whose parsed content matches a Train file. These are the 25 files indexed `000`--`024` in MAXP, MAXPW, and MINW.
3. DEF has no Train-content match. To give every family the same evaluation weight, omit the first 25 DEF Test files after sorting their zero-padded names, also indices `000`--`024`.
4. Retain indices `025`--`099` in every family: 75 per family and 300 total.

| Family | Train indices | Supplied Test | Hash exclusion | Balance-only exclusion | Primary holdout indices | Holdout count |
|---|---|---:|---:|---:|---|---:|
| DEF | `000`--`024` | 100 | 0 | 25 | `025`--`099` | 75 |
| MAXP | `000`--`024` | 100 | 25 | 0 | `025`--`099` | 75 |
| MAXPW | `000`--`024` | 100 | 25 | 0 | `025`--`099` | 75 |
| MINW | `000`--`024` | 100 | 25 | 0 | `025`--`099` | 75 |
| **Total** | **100 files** | **400** | **75** | **25** | — | **300** |

The exact selected files are compactly defined by

```text
Train:   instances/Train/F/GA-F_EASY_100_iii.kp, iii = 000,...,024
Holdout: instances/Test/F/GA-F_EASY_100_iii.kp,  iii = 025,...,099
F in {DEF, MAXP, MAXPW, MINW}
```

and are listed individually in [`analysis/results/instance_split.csv`](analysis/results/instance_split.csv). That manifest has 400 rows: 100 selected Train files and 300 selected Test files. On this selected split there are zero shared filenames, zero cross-split byte-identical pairs, zero cross-split parsed-content-identical pairs, and zero $n$ or capacity exceptions. Reproduce these checks with `python analysis/split_check.py`.

The raw campaign still records all 400 supplied Test files and labels them `test-overlap`, `balance-excluded`, or `balanced-holdout`. All primary comparisons filter strictly to `scope == "balanced-holdout"`; deterministic baselines filter to `primary_holdout == True`.

### 4.4 Correlation context

The correlation terminal uses the Pearson correlation of the 100 raw weight and profit values within an instance. The source collection has the following mean correlations; “Test” here means all 100 supplied Test files per family, before the balanced-holdout filter.

| Family | Train mean $\rho(w,p)$ | Supplied-Test mean $\rho(w,p)$ |
|---|---:|---:|
| DEF | -0.026950 | -0.031474 |
| MAXP | -0.006591 | -0.024591 |
| MAXPW | +0.085993 | +0.083281 |
| MINW | -0.117839 | -0.122932 |

The file-level values and full summaries are [`analysis/results/rho_per_instance.csv`](analysis/results/rho_per_instance.csv) and [`analysis/results/rho_summary.csv`](analysis/results/rho_summary.csv).

## 5. From GEP chromosome to a feasible packing

### 5.1 Karva representation

Each individual is one fixed-length Karva string. Its expression tree is read breadth-first: the first symbol is the root, function nodes create child slots according to their arity, and decoding stops as soon as all open slots are filled ([decoder](build_generalization_notebook.py#L725-L749)). The number of consumed symbols is the open reading frame (ORF); the remaining valid symbols are non-coding.

The head length is $h=8$. With maximum function arity $a_{\max}=2$, Ferreira's closure rule gives

$$
t=h(a_{\max}-1)+1=8(2-1)+1=9,
$$

so every chromosome has $h+t=17$ loci. Head loci may contain functions or terminals; tail loci contain terminals only. This guarantees a syntactically complete expression without repair.

### 5.2 Function and terminal sets

The function set is

$$
\mathcal{F}=\{+,-,\times,\operatorname{pdiv}\},
$$

with arity two for every function. Protected division is exactly

$$
\operatorname{pdiv}(a,b)=
\begin{cases}
a/b, & |b|>10^{-12},\\
1, & |b|\le 10^{-12}.
\end{cases}
$$

The literal threshold and initialized return value are in [`protected_divide`](build_generalization_notebook.py#L664-L673).

The genotype terminal set is `P W O C A B 1 0`. In the manuscript, the genotype symbol `C` is displayed as $\hat{\rho}$ to avoid confusion with knapsack capacity; `A` and `B` are one-character aliases displayed as $\bar P$ (`MP` in stored text) and $\bar W$ (`MW`).

| Genotype | Display | Value for item $i$ in one instance | Varies by item? |
|---|---|---|---|
| `P` | $P_i$ | $p_i/\max_j p_j$ | Yes |
| `W` | $W_i$ | $w_i/\max_j w_j$ | Yes |
| `O` | $O_i$ | $1-i/(n-1)$ for zero-based row $i$ | Yes |
| `C` | $\hat\rho$ | $(\rho(w,p)+1)/2$ | No |
| `A` | $\bar P$ / `MP` | mean of the normalized profits | No |
| `B` | $\bar W$ / `MW` | mean of the normalized weights | No |
| `1` | $1$ | vector of ones | No |
| `0` | $0$ | vector of zeros | No |

The environment is constructed in [`make_environment`](build_generalization_notebook.py#L783-L798). No family label, exact optimum, capacity, or previously selected item is a terminal.

### 5.3 Score sanitation, ordering, and greedy decoder

The expression produces one priority score per item. A scalar is broadcast to all $n$ items if necessary. GEP scores are sanitized in this exact order:

```python
scores = np.clip(
    np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9),
    -1e9,
    1e9,
)
```

([source](build_generalization_notebook.py#L813-L820)). Thus sentinel substitution occurs before clipping. The shared packer then has a second defensive call, `np.nan_to_num(scores, nan=-1e12, posinf=1e12, neginf=-1e12)` ([source](build_generalization_notebook.py#L541-L553)); it is inert for scores already sanitized by the GEP path.

Items are ordered by `np.lexsort((item_ids, -scores))`: descending score is primary and ascending original zero-based row index is the explicit tie-break. The decoder scans that order once and packs an item if its weight fits the remaining capacity. It never removes a previously packed item. This construction is deterministic for a fixed expression and instance and always produces a feasible solution.

### 5.4 Deterministic packing rules

All deterministic rules use the identical greedy packer and tie-break:

| Method | Score | Resulting primary order |
|---|---|---|
| DEF | `-np.arange(n)` | original file order |
| MAXP | raw profit | descending profit |
| MAXPW | raw profit / raw weight | descending profit density |
| MINW | negative raw weight | ascending weight |

The **class-label rule** chooses the row whose method name equals the instance family. **Universal MAXPW** applies MAXPW to every family and is the strongest of the four label-free universal deterministic rules on the 300-instance holdout.

For reference, the universal-rule mean qualities are DEF 44.8637%, MAXP 57.8138%, MAXPW 93.3438%, and MINW 72.7254%. These values are computed from the same 300 rows per method in `gep_generalization_baselines.csv`; they are not separate stochastic executions.

## 6. Evolutionary configuration

### 6.1 Fixed parameters

| Parameter | Final value | Units or exact interpretation | Canonical code |
|---|---:|---|---|
| Independent runs | 30 | complete repeats | [`N_RUNS`](build_generalization_notebook.py#L151-L156) |
| Base seed of run 1 | 20,260,731 | integer RNG seed | same source |
| Head length | 8 | loci | [`HEAD_LENGTH`](build_generalization_notebook.py#L698-L701) |
| Maximum arity | 2 | children | same source |
| Tail length | 9 | loci, $8(2-1)+1$ | same source |
| Chromosome length | 17 | loci | same source |
| Population | 72 | chromosomes per generation | [`EvolutionConfig`](build_generalization_notebook.py#L862-L875) |
| Generation cap | 25 | generation indices 0 through 25 are evaluated | same source |
| Tournament size | 4 | indices sampled with replacement | [`tournament_select`](build_generalization_notebook.py#L943-L950) |
| Elites | 3 | unchanged chromosomes copied first | [`evolve_formula`](build_generalization_notebook.py#L1008-L1023) |
| Recombination | one-point | exchange suffixes after one internal cut | [`one_point_recombine`](build_generalization_notebook.py#L912-L922) |
| Recombination probability | 0.70 | per selected parent pair | [`EvolutionConfig`](build_generalization_notebook.py#L869-L872) |
| Cut point | integer 1 through 16 | both children remain 17 loci | [`one_point_recombine`](build_generalization_notebook.py#L917-L920) |
| Mutation probability | $2/17=0.1176470588$ | independently per locus | [`EvolutionConfig`](build_generalization_notebook.py#L871-L872) |
| Expected mutations | 2 | changed loci per chromosome in expectation; a replacement differs from the current symbol | $17(2/17)$ |
| Mutation alphabet | head: functions + terminals; tail: terminals | replacement excludes the current symbol | [`mutate_gene`](build_generalization_notebook.py#L898-L909) |
| Fitness lower-tail weight | 0.05 | dimensionless | [`evolve_formula`](build_generalization_notebook.py#L964-L974) |
| Parsimony weight | $10^{-5}$ | fitness units per expressed locus | same source |
| Quantile | 0.10 | NumPy `quantile`, default `method='linear'` | same source |
| Fitness-cache key | `gene[:orf_length(gene)]` | expressed Karva prefix | [`phenotype_key`](build_generalization_notebook.py#L744-L749) |
| Early stopping | `np.allclose(best_quality, 1.0)` | NumPy default tolerances, across every training case | [`evolve_formula`](build_generalization_notebook.py#L1003-L1006) |
| Population fitness ordering | `np.argsort(-fitness)` | no additional chromosome tie-break is specified | [`evolve_formula`](build_generalization_notebook.py#L976-L981) |

The initial population is sampled uniformly by locus from the valid head and tail alphabets with `np.random.default_rng(seed)`. Tournament contestants are sampled with replacement using random integer indices. If crossover is not selected, both parents proceed directly to mutation. Children are appended until the population returns to 72; the second child is omitted when only one slot remains. No transposition, inversion, gene recombination, or other GEP operator is used.

### 6.2 Fitness

For training-case set $S$, the cached fitness is

$$
f(g)=\overline{Q}_S(g)
+0.05Q_{0.10,S}(g)
-10^{-5}|\operatorname{ORF}(g)|.
$$

Quality is a ratio in $[0,1]$ inside evolution, not a percentage. The first term rewards mean quality; the second weights lower-tail performance; the final term prefers a shorter expressed program when quality is sufficiently close. There is no other fitness term or normalization. Early stopping inspects the vector of training qualities, not the scalar fitness.

### 6.3 One generation, in executable order

For each model, the engine performs the following sequence:

1. Initialize 72 valid genes from the seeded RNG.
2. Decode each gene to its ORF; reuse a cached evaluation when the ORF prefix has already appeared.
3. Evaluate the greedy packing on every training case, divide each profit by its DP optimum, and calculate fitness.
4. Sort by descending fitness; retain the first gene as current best and copy the first three genes as elites.
5. Record best fitness, best mean and tenth-percentile quality, median population fitness, number of unique ORF phenotypes, and best ORF. For Global models, also record the current best gene, protected expression, and ordinary simplification.
6. Stop when `np.allclose(best_quality, 1.0)` or after evaluating generation 25.
7. Otherwise, fill the next population through size-four tournament selection, 70% one-point recombination, and independent point mutation at $2/17$ per locus.

Because the loop includes generation zero, a model that reaches the cap has 26 recorded population states.

## 7. Seeds and stochastic pairing

For run $r\in\{1,\ldots,30\}$,

$$
b_r=20{,}260{,}731+r-1,
$$

so the base-seed range is 20,260,731 through 20,260,760. The model seed is:

| Regime | Index definition | Seed formula |
|---|---|---|
| Specialist | $j=0,\ldots,499$ after sorting all instances by `(split, class, filename)` | $b_r+1009(j+1)$ |
| Class | $k=0,1,2,3$ for DEF, MAXP, MAXPW, MINW | $b_r+200{,}000+1009k$ |
| Global | one model per run | $b_r+400{,}000$ |

These formulas are implemented in [`run_all_experiments`](build_generalization_notebook.py#L1184-L1228). The shared run number pairs Class and Global outcomes for run-level comparisons without sharing a population or a learned model. For example, exact reproduction of Global run 7 uses

$$
20{,}260{,}731+(7-1)+400{,}000=20{,}660{,}737.
$$

## 8. Training regimes, evaluation scopes, and campaign volume

| Regime | Models per run | Fitness cases per model | Raw evaluation cases per model | Primary role |
|---|---:|---:|---:|---|
| Specialist | 500 | 1 specific Train or Test instance | that same instance | in-sample fitting diagnostic |
| Class | 4 | 25 Train instances from one family | those 25 Train + all 100 supplied Test instances of that family | family-aware generalization |
| Global | 1 | all 100 Train instances | all 100 Train + all 400 supplied Test instances | label-free generalization |

The complete campaign contains

$$
30(500+4+1)=15{,}150\ \text{models}.
$$

Each run creates 500 Specialist evaluation rows, $4\times125=500$ Class rows, and 500 Global rows. Therefore,

$$
30(500+500+500)=45{,}000\ \text{model--instance evaluations}.
$$

The history file has 5,160 rows: 3,120 Class rows ($120\times26$), 780 Global rows ($30\times26$), and 1,260 rows for the selected Specialist `_000` histories, whose lengths vary with early stopping. All 120 Class and 30 Global models reached generation 25. Among the 15,000 Specialist models, 1,613 reached generation 25 and 13,387 returned earlier under the `np.allclose` condition; the Specialist median final generation is 0 and mean is 4.1236.

Global history tracking is complete at every evaluated generation: 30 runs times 26 states equals 780 rows with non-null `current_best_gene`, `current_best_expression`, and `current_best_simplification`. Across the 30 Global runs, the saved best-so-far path contains 236 distinct expression states in total, with 7.8667 per run on average (sample SD 2.1930, range 3--12). See [`figures/global_expression_state_summary.csv`](figures/global_expression_state_summary.csv).

The scope labels have precise meanings:

- `fitted`: the evaluated instance was a fitness case;
- `test-overlap`: a supplied Test file matches Train content;
- `balance-excluded`: one of the first 25 DEF Test files;
- `balanced-holdout`: an unseen retained Test file;
- `other`: any remaining non-fitted case.

Primary Class and Global results use only `balanced-holdout`. Specialist Test results use `eval_split == "Test"` and `scope == "fitted"` and must always be labeled in-sample.

## 9. End-to-end execution walkthrough

### 9.1 Obtain and identify the artifact

```bash
git clone https://github.com/hugomrdz/gep-kp-ahdas-2026.git
cd gep-kp-ahdas-2026
git rev-parse HEAD
```

Record the commit hash with any replicated results. Run the full campaign in a fresh clone or working copy because the notebook intentionally writes the four raw campaign CSVs under `results/`.

### 9.2 Recreate the software environment

The release pins Python 3.14.3 and the following libraries:

| Package | Version |
|---|---:|
| numpy | 2.5.1 |
| pandas | 3.0.5 |
| scipy | 1.18.0 |
| statsmodels | 0.14.6 |
| matplotlib | 3.11.1 |
| networkx | 3.6.1 |
| sympy | 1.14.0 |
| ipython | 9.15.0 |
| ipykernel | 7.3.0 |
| nbformat | 5.10.4 |
| nbconvert | 7.17.1 |

Create the environment from the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python --version
python -m pip freeze
```

The exact main-campaign machine and end-to-end campaign wall time were not logged. The per-model fit times in the result CSV are available and should not be treated as hardware-independent. The supplementary command times in Section 14 were measured on an Apple M2 Pro.

### 9.3 Validate the inputs before evolution

```bash
python analysis/split_check.py
```

Required outcomes are 500 loaded source files, 100 selected Train files, 300 selected Test files, 75 selected Test files per family, no selected filename overlap, no selected byte/content overlap, and no $n\ne100$ or $C_{KP}\ne64$ exception. The command also rebuilds the split manifest and correlation tables.

### 9.4 Build and execute the notebook

```bash
python build_generalization_notebook.py
python -m jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace gep_generalization_study.ipynb \
  --ExecutePreprocessor.timeout=0
```

The builder is canonical; edit it rather than editing generated notebook cells. It emits a notebook with `RUN_EXPERIMENTS = True`. After a complete campaign exists, changing that generated cell to `False` reloads the CSVs for inspection. Any change to seeds, run count, representation, operators, fitness, decoder, or training data requires a fresh campaign.

### 9.5 Raw campaign outputs

| File | Rows | Meaning |
|---|---:|---|
| [`results/gep_generalization_models.csv`](results/gep_generalization_models.csv) | 15,150 | one retained model per regime/run/model identity, including gene, ORF, expression, training metrics, generation, and fit time |
| [`results/gep_generalization_evaluations.csv`](results/gep_generalization_evaluations.csv) | 45,000 | one model--instance outcome, including scope, profit, optimum, quality, exact flag, feasibility fields, and selected item IDs |
| [`results/gep_generalization_histories.csv`](results/gep_generalization_histories.csv) | 5,160 | saved generation states; all Global states include the current expression |
| [`results/gep_generalization_baselines.csv`](results/gep_generalization_baselines.csv) | 2,000 | four deterministic methods on all 500 source instances |

`results/knapsack_results.csv` belongs to the earlier 50-instance, $C=128$ demonstration and is not an input to, or result of, the final AHDAS campaign.

### 9.6 Rebuild derived tables and tests

Run in this order:

```bash
python analysis/split_check.py
python analysis/build_result_tables.py
python analysis/statistical_tests.py
python analysis/statistical_analysis.py
python analysis/build_summary_tables.py
python analysis/phenotype_analysis.py
```

The first three rebuild the retained manifest, result metrics, timing table, per-instance and per-run tables, Holm families, Friedman/Iman--Davenport checks, and McNemar check. `statistical_analysis.py` prints the complete detailed statistical record. `build_summary_tables.py` creates the compact CSV and LaTeX result tables. `phenotype_analysis.py` independently reconstructs the Class/Global decoder and packer and must match all 30,000 stored Class/Global selections before producing phenotype summaries.

### 9.7 Rebuild final figures

```bash
python figures/make_effectiveness_figures.py
python figures/make_interpretability_figures.py
python figures/make_convergence_figures.py
python figures/make_figures_5_6.py
```

Every figure script imports [`figures/figstyle.py`](figures/figstyle.py). Run `make_figures_5_6.py` last because it writes the final legibility-adjusted Figure 5 and symbolic-trajectory Figure 6. PDF, PNG, and SVG files are written to `figures/figs/`.

## 10. Execution-integrity contract

The experiment is considered valid only when all of the following hold. Most are executable assertions in [`build_generalization_notebook.py`](build_generalization_notebook.py#L1268-L1303), [`analysis/split_check.py`](analysis/split_check.py), and the analysis scripts.

- Exactly 500 source files load: 100 Train and 400 supplied Test.
- The primary holdout contains exactly 300 files and exactly 75 per family.
- Final selected Train and holdout sets have no filename, byte, or parsed-content overlap.
- Every selected file has 100 items and capacity 64.
- There are exactly 15,150 models and 45,000 evaluation rows.
- Every regime contains every run 1--30, with 500 Specialist, four Class, and one Global model per run.
- Every Class run contributes exactly 300 primary outcomes after assembling its four 75-instance family models; every Global model contributes exactly 300.
- Every packing is feasible.
- No saved profit exceeds its DP optimum.
- Every Global history starts at generation zero, belongs to one Global model per run, and has non-null current-expression columns.
- Deterministic and stochastic primary views refer to the identical 300 `(family, filename)` keys.
- The independent decoder and packer reproduce all 30,000 stored Class/Global selections.

The supplied reference artifacts report all feasibility and oracle-bound checks as true.

## 11. Metrics and statistical protocol

### 11.1 Descriptive estimands

For each stochastic regime and run, compute mean quality over the applicable holdout instances. The reported regime mean is the arithmetic mean of the 30 run means, and the reported SD is the sample SD of those 30 run means (`ddof=1`). The evolutionary run is the unit of stochastic uncertainty; 300 instance outcomes are not 300 evolutionary replications.

The pooled exact-solution rate for a stochastic method is the fraction of all $30\times300=9{,}000$ run--instance outcomes with profit equal to the DP optimum. Deterministic baselines have one outcome per instance and receive no across-run SD.

The Class-minus-Global run difference is

$$
d_r=100\left(\overline Q_{\text{Class},r}-\overline Q_{\text{Global},r}\right)
\quad\text{percentage points}.
$$

Its descriptive 95% interval is the paired-run $t$ interval

$$
\bar d\pm t_{0.975,29}\frac{s_d}{\sqrt{30}}.
$$

No confidence interval is constructed by treating instance rows as independent evolutionary executions.

The training-to-holdout generalization gap is calculated within run as training mean quality minus primary holdout mean quality, in percentage points.

### 11.2 Instance-level tests

For Class GEP and Global GEP, the instance-level input is first reduced to one value per instance: the arithmetic mean quality across the 30 runs. Deterministic baselines already have one value per instance. The fixed 300-instance block then contains four paired values:

1. Class GEP;
2. Global GEP;
3. class-label rule;
4. universal MAXPW.

The analysis performs:

- a Friedman test across four methods blocked by instance, using average ranks for ties and rank 1 as best;
- the Iman--Davenport $F$ transformation with degrees of freedom $(3,897)$;
- all six two-sided paired Wilcoxon comparisons in one Holm correction family;
- four Class-minus-Global within-family Wilcoxon tests in a separate Holm family.

For every Wilcoxon test, exact-zero differences are removed and SciPy is called as:

```python
scipy.stats.wilcoxon(
    nonzero_differences,
    zero_method="wilcox",
    correction=False,
    alternative="two-sided",
    method="asymptotic",
)
```

The reported $W$ is $\min(R^+,R^-)$. The oriented matched-pairs rank-biserial effect is

$$
r_{rb}=\frac{R^+-R^-}{R^++R^-},
$$

where a positive value favors the first named method.

### 11.3 Exact-outcome and run-level tests

For McNemar, a stochastic method is “exact on an instance” when more than 15 of its 30 runs solve that instance exactly. The Class/Global majority-exact outcomes form a paired $2\times2$ table. The exact binomial form is used only if the discordant total is below 25; otherwise statsmodels' continuity-corrected chi-square form is used.

Separately, the 30 paired run means are tested with a two-sided paired $t$ test and a two-sided Wilcoxon signed-rank test. Cohen's $d_z$ is the mean paired difference divided by its sample SD. These run-level tests address stochastic-execution variability; the instance-level tests address paired performance over this fixed benchmark after aggregating executions.

## 12. Final primary results: replication targets

### 12.1 Overall effectiveness

All qualities are percentages of the exact DP optimum.

| Method | Evaluation scope | Mean quality (%) | SD of 30 run means | Exact rate (%) |
|---|---|---:|---:|---:|
| Class GEP | 300-instance balanced holdout | 99.8246 | 0.0321 | 82.6333 |
| Global GEP | 300-instance balanced holdout | 98.8292 | 0.3023 | 61.6111 |
| Class-label rule | same holdout, deterministic | 99.8639 | — | 82.6667 |
| Universal MAXPW | same holdout, deterministic | 93.3438 | — | 22.0000 |
| Specialist GEP | all 400 supplied Test files, fitted in-sample | 99.8899 | 0.0526 | 89.4333 |

The Specialist line is a fitting diagnostic, not a holdout result. Its 12,000 outcomes must not be used to support a generalization claim.

### 12.2 Results by family

| Family | Class mean (%) | Class SD | Class exact (%) | Global mean (%) | Global SD | Global exact (%) | Class minus Global (pp) | Class-label rule (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DEF | 99.7943 | 0.0000 | 81.3333 | 99.1527 | 0.4711 | 73.8222 | +0.6416 | 99.7943 |
| MAXP | 99.9275 | 0.0084 | 91.9556 | 99.8224 | 0.1901 | 88.2667 | +0.1051 | 99.9260 |
| MAXPW | 99.7805 | 0.1217 | 85.4222 | 99.2121 | 0.5064 | 70.6222 | +0.5684 | 99.9036 |
| MINW | 99.7962 | 0.1048 | 71.8222 | 97.1294 | 0.4348 | 13.7333 | +2.6668 | 99.8315 |

The paired Class-minus-Global run difference is 0.9955 pp (SD 0.3087, range 0.6489--2.0730), with descriptive 95% run-level interval [0.8802, 1.1107]. The mean train-minus-holdout gap is 0.0747 pp for Class GEP (SD 0.0448; interval [0.0580, 0.0915]) and 0.3809 pp for Global GEP (SD 0.1272; interval [0.3334, 0.4284]).

### 12.3 Statistical checks

The Friedman result is $\chi^2(3)=491.5623$, $p=3.2153\times10^{-106}$. Mean ranks, where 1 is best, are 1.8167 for the class-label rule, 1.8783 for Class GEP, 2.7667 for Global GEP, and 3.5383 for universal MAXPW. The Iman--Davenport result is $F(3,897)=359.8520$, $p=2.2906\times10^{-153}$.

The four separately Holm-adjusted family comparisons are:

| Comparison | $n$ | Ties | $n_{eff}$ | $W$ | Raw $p$ | Holm $p$ | $r_{rb}$ | Median Class minus Global (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DEF | 75 | 21 | 54 | 198 | 2.7553e-06 | 5.5107e-06 | +0.7333 | +0.4582 |
| MAXP | 75 | 43 | 32 | 43 | 3.5889e-05 | 3.5889e-05 | +0.8371 | 0.0000 |
| MAXPW | 75 | 24 | 51 | 81 | 4.8874e-08 | 1.4662e-07 | +0.8778 | +0.2207 |
| MINW | 75 | 0 | 75 | 21 | 1.2264e-13 | 4.9055e-13 | +0.9853 | +2.5524 |

For the whole holdout, Class-minus-Global has $W=1376$, Holm $p=2.9477\times10^{-28}$, and $r_{rb}=+0.8781$. The complete six-comparison family is recorded in [`analysis/results/wilcoxon_family_tests.csv`](analysis/results/wilcoxon_family_tests.csv).

The McNemar table, with rows Class exact/not and columns Global exact/not, is `[[168, 80], [22, 30]]`. Its discordant total is 102, so the continuity-corrected statistic is 31.8529 with $p=1.6630\times10^{-8}$. At run level, the paired $t$ statistic is 17.6626 with 29 degrees of freedom and $p=4.6284\times10^{-17}$; the paired Wilcoxon result is $W=0$, $p=1.7322\times10^{-6}$, and $d_z=3.2247$.

There is substantial saturation: 51/300 instances (17.0000%) are majority-exact for all four methods, and 179/300 (59.6667%) are majority-exact for at least three. The high number of ties is why effective Wilcoxon sample sizes are reported explicitly.

### 12.4 Logged fit time

| Regime | Models | Median fit (s/model) | Mean | Min | Max | Sum (s) |
|---|---:|---:|---:|---:|---:|---:|
| Specialist | 15,000 | 0.003453 | 0.014240 | 0.002216 | 0.141775 | 213.6002 |
| Class | 120 | 0.269926 | 0.338077 | 0.114872 | 1.221180 | 40.5692 |
| Global | 30 | 2.902272 | 2.918951 | 1.182563 | 4.571279 | 87.5685 |

The sum of logged model-fit times is 341.7380 s. The median Global/Specialist ratio is 840.4466. These are per-model `perf_counter` intervals from the original campaign; loading, DP preparation, evaluation, analysis, and notebook rendering are not included, and the complete campaign wall clock was not recorded.

## 13. Final changes incorporated for the camera-ready study

The final artifact differs from the early working design in the following material ways.

1. **Balanced, content-unique primary holdout.** The primary evaluation is exactly 300 instances, 75 per family. Known Train-content matches are excluded from MAXP, MAXPW, and MINW, and the first 25 DEF Test files are omitted solely to balance family weights. Earlier 325-instance/hash-only summaries are superseded.
2. **Normalized `MINW` directory.** Both Train and Test use `MINW`; no `MIN` alias or silent name repair remains in the loader.
3. **Thirty complete runs.** All stochastic estimates use 30 deterministic run seeds, not the preliminary three-run setting.
4. **Global symbolic trajectory.** Every Global generation stores the current best gene, executable expression, and ordinary simplification, allowing the symbolic search path to be reconstructed rather than only its final score.
5. **Correct unit of uncertainty.** The evolutionary run is the replication unit for SDs, paired intervals, and run-level inference. Instance rows are never presented as 300 stochastic replications.
6. **Complete paired statistical families.** The final protocol includes all six whole-holdout Wilcoxon comparisons and all four within-family Class-minus-Global comparisons, each with its own Holm family, plus Friedman, Iman--Davenport, McNemar, paired-run tests, effect sizes, and tie diagnostics.
7. **Independent decoder validation.** A separately reconstructed decoder and greedy packer checks all 30,000 saved Class/Global selections.
8. **Robustness experiments.** Context-terminal ablation, longer Global budgets, leave-one-family-out training, unary negation, and fitness-weight sensitivity were run with the unchanged core decoder, data, oracle, operators, and seed structure.
9. **Figure legibility.** The final plotting scripts use the common publication style and regenerate the effectiveness, interpretability, and convergence figures directly from saved data; no plotted value is hand-entered.

## 14. Examiner-motivated supplementary experiments

### 14.1 Common protocol

[`experiments/common.py`](experiments/common.py) is a standalone mirror of the main GEP engine. Every supplementary experiment keeps, unless its row below states otherwise:

- the same 100 Train and 300 balanced-holdout files;
- the same DP oracle, protected decoder, score sanitation, stable item tie-break, and feasibility assertions;
- population 72, tournament 4, three elites, 70% one-point recombination, and mutation $2/17$ per locus;
- head 8, tail 9, and chromosome length 17;
- the same baseline fitness $\overline Q+0.05Q_{0.10}-10^{-5}|\mathrm{ORF}|$;
- 30 runs and paired seed formulas;
- evaluation on the same 300 holdout instances;
- one retained expression and a SHA-256 behavioural signature per run. Two retained models are behaviourally equivalent when they select identical item sets on all 300 holdout instances.

To preserve supplied outputs, direct a fresh execution to an empty directory:

```bash
mkdir -p tmp/context tmp/budgets tmp/leave_one_out tmp/unary_minus tmp/fitness
GEP_EXPERIMENT_RESULTS=tmp/context python experiments/ablation_context_terminals.py
GEP_EXPERIMENT_RESULTS=tmp/budgets python experiments/budget_100_200.py
GEP_EXPERIMENT_RESULTS=tmp/leave_one_out python experiments/leave_one_family_out.py
GEP_EXPERIMENT_RESULTS=tmp/unary_minus python experiments/unary_minus.py
GEP_EXPERIMENT_RESULTS=tmp/fitness python experiments/fitness_sensitivity.py
```

Observed command times on an Apple M2 Pro were approximately 98 s, 22 min, 5 min, 113 s, and 11 min, respectively.

### 14.2 Context-terminal ablation

The ablation removes `C`, `A`, and `B`, leaving terminals `{P,W,O,1,0}`. It keeps head/tail lengths and uses the original Global seed $b_r+400{,}000$.

| Scope | Ablated mean (%) | SD | Exact (%) | Ablated minus baseline Global (pp) | 95% paired-run interval (pp) |
|---|---:|---:|---:|---:|---:|
| All | 98.8383 | 0.1818 | 61.8333 | +0.0092 | [-0.1089, +0.1272] |
| DEF | 99.2603 | 0.2557 | 76.0889 | +0.1075 | [-0.0713, +0.2863] |
| MAXP | 99.8677 | 0.1960 | 89.5111 | +0.0453 | [-0.0339, +0.1245] |
| MAXPW | 99.2423 | 0.3214 | 70.1778 | +0.0301 | [-0.1574, +0.2177] |
| MINW | 96.9831 | 0.2409 | 11.5556 | -0.1462 | [-0.3074, +0.0149] |

The 30 retained models contain 23 distinct ordinary simplifications and 19 behavioural classes. Exact per-run rows and expressions are in [`experiments/results/ablation_context_terminals.csv`](experiments/results/ablation_context_terminals.csv).

### 14.3 Longer Global budgets

The 30 original Global seeds are rerun with generation caps 100 and 200; the only intentional change is the cap.

| Cap | Mean holdout quality (%) | SD | Exact (%) | Baseline-25 minus variant (pp) | 95% interval (pp) | Distinct simplifications | Behavioural classes | Mean ORF | Improved in last 10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 99.0097 | 0.0889 | 64.1444 | -0.1806 | [-0.2845, -0.0767] | 30 | 25 | 10.6667 | 6/30 |
| 200 | 99.0317 | 0.0693 | 64.7222 | -0.2025 | [-0.3046, -0.1005] | 30 | 26 | 10.9333 | 1/30 |

All 30 models reached each new cap. Per-family quality, exact rates, paired intervals, retained expressions, and last-improvement generations are in `experiments/results/budget_100*` and `budget_200*`.

### 14.4 Leave-one-family-out Global training

For held-out family index $q=0,1,2,3$ in DEF, MAXP, MAXPW, MINW order, training uses the 75 Train files from the other three families. Its distinct seed offset is

$$
400{,}000+1009(q+1),
$$

giving offsets 401,009; 402,018; 403,027; and 404,036. Each retained model is still evaluated on all 300 holdout instances.

| Held-out family | Held-out mean (%) | SD | Held-out exact (%) | Mean on three seen families (%) | Behavioural classes |
|---|---:|---:|---:|---:|---:|
| DEF | 98.9628 | 0.5820 | 71.8222 | 98.7365 | 25 |
| MAXP | 99.8520 | 0.1779 | 88.9778 | 98.5283 | 27 |
| MAXPW | 99.1183 | 0.3803 | 68.1778 | 98.6280 | 23 |
| MINW | 96.8525 | 0.5575 | 11.7333 | 99.3707 | 22 |

The expressions are separated from the performance summary in [`experiments/results/leave_one_family_out_expressions.csv`](experiments/results/leave_one_family_out_expressions.csv); all aggregate values are in [`leave_one_family_out_summary.csv`](experiments/results/leave_one_family_out_summary.csv).

### 14.5 Unary negation

This variant adds unary `neg`, encoded by `~`, to the functions. Maximum arity remains two, so $t=9$ and chromosome length remains 17. The original Global seeds are reused.

| Scope | Unary-negation mean (%) | SD | Exact (%) | Baseline Global minus variant (pp) | 95% paired-run interval (pp) |
|---|---:|---:|---:|---:|---:|
| All | 97.8229 | 4.7947 | 59.1222 | +1.0063 | [-0.7999, +2.8124] |
| DEF | 98.4249 | 3.4437 | 71.5556 | +0.7278 | [-0.5554, +2.0110] |
| MAXP | 99.0710 | 4.2157 | 85.7333 | +0.7514 | [-0.8042, +2.3071] |
| MAXPW | 96.8755 | 12.0379 | 66.2667 | +2.3366 | [-2.1794, +6.8527] |
| MINW | 96.9202 | 1.3054 | 12.9333 | +0.2092 | [-0.2566, +0.6751] |

Nine of 30 executable ORFs contain `neg`. One of 30 models ranks every one of the 75 MINW holdouts exactly by ascending weight, defined as Kendall $\tau_b(\text{score},-w)=1$ on every instance. There are 29 distinct simplifications and 25 behavioural classes. See [`experiments/results/unary_minus.csv`](experiments/results/unary_minus.csv).

### 14.6 Fitness-weight sensitivity

The saved baseline $(0.05,10^{-5})$ is compared with four settings of `(tenth-percentile weight, parsimony weight)`. Each setting reruns 120 Class models and 30 Global models with the main seed formulas; all other components are unchanged.

| $(\lambda_{0.10},\lambda_{\mathrm{ORF}})$ | Regime | Mean holdout quality (%) | SD | Exact (%) |
|---|---|---:|---:|---:|
| $(0.05,10^{-5})$ baseline | Class | 99.8246 | 0.0321 | 82.6333 |
|  | Global | 98.8292 | 0.3023 | 61.6111 |
| $(0.00,10^{-5})$ | Class | 99.8246 | 0.0321 | 82.6333 |
|  | Global | 98.8395 | 0.2877 | 61.7222 |
| $(0.10,10^{-5})$ | Class | 99.8189 | 0.0306 | 82.5333 |
|  | Global | 98.8097 | 0.2846 | 61.7444 |
| $(0.05,0)$ | Class | 99.8119 | 0.0825 | 82.4667 |
|  | Global | 98.8627 | 0.2104 | 62.5000 |
| $(0.05,10^{-4})$ | Class | 99.8304 | 0.0339 | 82.7444 |
|  | Global | 98.8119 | 0.2858 | 61.7111 |

The complete 50-row summary includes every family, paired baseline-minus-variant intervals, modal expressions, ORFs, and behavioural counts in [`experiments/results/fitness_sensitivity.csv`](experiments/results/fitness_sensitivity.csv). The 750 model rows, including the 150 stored baseline models and 600 new models, are in [`fitness_sensitivity_models.csv`](experiments/results/fitness_sensitivity_models.csv).

### 14.7 Second size/capacity setting

No second tailored Train/Test collection with the four final families exists in this artifact. A legacy inventory contains 50 files with $n=100$, $C_{KP}=128$, ten files per set, no Train/Test assignment, and a `MARK` family instead of the study's four-family convention. The DP oracle reproduced all 50 stored optima, but creating a split or mapping would introduce a different design. Therefore no second-setting GEP experiment was run. See [`experiments/results/legacy_c128_inventory.json`](experiments/results/legacy_c128_inventory.json).

## 15. Minimal replication acceptance checklist

A full reproduction should record the repository commit, Python/package versions, commands, hardware, and elapsed time, then confirm all of the following:

- [ ] Split manifest: 25 Train and 75 holdout files per family; holdout indices `025`--`099`.
- [ ] Selected cross-split filename, byte, and parsed-content overlap: 0, 0, and 0.
- [ ] Raw campaign: 15,150 models, 45,000 evaluations, 5,160 history rows, and 2,000 baseline rows.
- [ ] All packings feasible and no profit above the DP oracle.
- [ ] Global expression history: 780 complete rows, generations 0--25 for every run.
- [ ] Overall means: Class 99.8246%, Global 98.8292%, class-label rule 99.8639%, universal MAXPW 93.3438%.
- [ ] Pooled exact rates: 82.6333%, 61.6111%, 82.6667%, and 22.0000%, respectively.
- [ ] Paired Class-minus-Global mean: 0.9955 pp, SD 0.3087, interval [0.8802, 1.1107].
- [ ] Friedman $\chi^2(3)=491.5623$ and Iman--Davenport $F(3,897)=359.8520$.
- [ ] Whole-holdout Class-minus-Global Wilcoxon: $W=1376$, Holm $p=2.9477\times10^{-28}$.
- [ ] Within-family Wilcoxon $W$: DEF 198, MAXP 43, MAXPW 81, MINW 21.
- [ ] McNemar table `[[168, 80], [22, 30]]` and statistic 31.8529.
- [ ] Independent decoder/packer matches all 30,000 stored Class/Global selections.
- [ ] Rebuilt figures are generated from the frozen CSVs, not manually edited values.

## 16. Scope and interpretation limits

The final estimates apply to the supplied $n=100$, $C_{KP}=64$ collection, the four named families, the fixed 100-file training set, and the balanced 300-file holdout. Thirty runs quantify stochastic search variability under the recorded seeds and 25-generation budget; they do not make the 300 instances independent evolutionary replications or establish performance on unrelated instance generators, sizes, or capacities.

Class GEP and the class-label rule require the correct family label at deployment. Global GEP and universal MAXPW are label-free. Specialist GEP sees its evaluation instance during fitting and can only support an in-sample representation/search diagnostic. The longer-budget and other supplementary experiments strengthen robustness checks but do not replace the prespecified 25-generation primary comparison.

For exact machine-readable values, use the CSV/JSON artifacts linked above rather than numbers rounded for prose or figures.
