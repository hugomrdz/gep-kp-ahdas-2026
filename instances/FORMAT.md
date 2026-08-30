# Train/test knapsack collection

## Directory layout

```text
instances/
├── Train/
│   ├── DEF/    (25 files)
│   ├── MAXP/   (25 files)
│   ├── MAXPW/  (25 files)
│   └── MINW/   (25 files)
└── Test/
    ├── DEF/    (100 files)
    ├── MAXP/   (100 files)
    ├── MAXPW/  (100 files)
    └── MINW/   (100 files)
```

Train and Test use the same four class names. The loader treats any other
directory spelling as an error.

## File schema

Each `.kp` file is headerless comma-separated data:

```text
number_of_items, capacity
weight_1, profit_1
weight_2, profit_2
...
weight_n, profit_n
```

All 500 files declare 100 items and capacity 64. Stored profits use decimal
formatting, but all weights and profits in this collection are integral.

## Integrity check and balanced evaluation set

As a defensive data-integrity check, `gep_generalization_study.ipynb` compares
parsed instance content rather than filenames. It identifies known Train/Test
overlaps:

- DEF: 0 duplicates
- MAXP: 25 duplicates
- MAXPW: 25 duplicates
- MINW: 25 duplicates

This hash check is not a research contribution or experimental factor. It is
used only to prevent the known overlaps from entering the primary evaluation.
Following the project advisor's balancing rule, the notebook also omits the
first 25 DEF Test files in filename order (`_000` through `_024`). It therefore
distinguishes:

- **provided test:** all 400 files, retained for transparent reporting;
- **known overlap:** 25 each in MAXP, MAXPW, and MINW;
- **advisor balance exclusion:** the first 25 DEF files;
- **balanced holdout:** 75 files per class, 300 total, used for research
  comparisons.

Never use the overlap or advisor-excluded files in the primary holdout score.
