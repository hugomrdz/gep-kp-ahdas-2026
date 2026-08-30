"""Build the train/test GEP generalization study notebook."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "gep_generalization_study.ipynb"

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python (GEP crash course)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.14",
        "mimetype": "text/x-python",
        "codemirror_mode": {"name": "ipython", "version": 3},
        "pygments_lexer": "ipython3",
        "nbconvert_exporter": "python",
        "file_extension": ".py",
    },
}

cells = []


def md(source: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(source.strip()))


def code(source: str) -> None:
    cells.append(nbf.v4.new_code_cell(source.strip()))


md(
    r"""
# GEP knapsack generalization study

# 1. Experimental Design

## 1.1 Goal and research questions

This notebook establishes a reproducible baseline for **Gene Expression
Programming (GEP)** on a 0/1-knapsack collection with explicit training and
test folders. It extends the earlier demonstration without using a GEP library.

The evolved phenotype is still an item-priority formula:

\[
s_i=f(P_i,W_i,O_i,C,\overline P,\overline W,1,0),
\]

where the formula scores item \(i\), items are stably sorted from largest to
smallest score, and a deterministic decoder packs each item whenever it fits.
The experiment asks three questions:

1. **Specialization:** how well can GEP fit a rule to one particular instance?
2. **Class generalization:** can one rule learned from a heuristic class transfer
   to unseen instances of the same class?
3. **Global generalization:** can one rule learned across all four classes
   transfer to the balanced holdout?

These questions deliberately separate *fitting power* from *generalization*.
"One formula per instance" is an in-instance specialist and is not an honest
test-set predictor; it is reported as an optimistically biased
**fitting-capacity diagnostic**.
"""
)

md(
    r"""
## 1.2 Three required regimes

| Regime | Models per repeat | Fitness cases used to evolve one model | Evaluation | Interpretation |
|---|---:|---|---|---|
| **Specialist / one per instance** | 500 | One instance | The same instance | In-sample fitting reference; no generalization claim |
| **Class / one per class** | 4 | 25 training instances from one class | Same-class train and test files | Class-conditional generalization |
| **Global / one for all classes** | 1 | All 100 training instances | All train and test files | One reusable cross-class rule |

Every regime is repeated with **30 independent random seeds**. This yields
15,150 fitted GEP models: \((500+4+1)\times30\).

### Why repeat stochastic evolution?

Mutation, recombination, initialization, and tournament selection make an
evolutionary algorithm stochastic. Thirty independent runs provide a much more
stable estimate of run-to-run variation and support run-level paired inference.
We therefore report:

- every run separately;
- mean, sample standard deviation, range, and a 95% \(t\)-interval over runs;
- paired class-versus-global differences using common run numbers;
- distributions across held-out instances.

The **evolutionary run** is the replication unit. Reusing one formula on many
instances does not turn those instance outcomes into independent algorithm
runs, and 30 runs do not guarantee that an observed effect is meaningful.
"""
)

md(
    r"""
## 1.3 Balanced evaluation set and data-integrity guard

The supplied Test directory has 100 files per class. A defensive parsed-content
check found that 25 Test files in each of MAXP, MAXPW, and MINW repeat Train
content. That check is a data-integrity safeguard, **not a research variable or
contribution**.

Following the project advisor's recommendation, the primary evaluation set is
balanced as follows:

- exclude the known 25 Train overlaps from MAXP, MAXPW, and MINW;
- exclude the first 25 DEF Test files in deterministic filename order
  (`_000` through `_024`);
- retain **75 Test instances per class, 300 total**.

All 400 supplied Test files remain in the raw evaluation output for
reproducibility, but research comparisons use only this balanced holdout.

The specialist regime intentionally optimizes each evaluation instance itself,
so its test score remains labeled **fitted**, never holdout.
"""
)

code(
    r"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable
import csv
import hashlib

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import networkx as nx
import numpy as np
import pandas as pd
import sympy as sp
from IPython.display import Markdown, display

# These are the main experimental controls. Change N_RUNS only when the full
# stochastic experiment will be regenerated; the first three legacy seeds stay
# unchanged so earlier executions remain reproducible.
N_RUNS = 30
BASE_SEED = 20260731
BASE_SEEDS = tuple(BASE_SEED + offset for offset in range(N_RUNS))
DATA_ROOT = Path("instances")
RESULTS_ROOT = Path("results")
RESULTS_ROOT.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.figsize": (10, 5),
        "figure.dpi": 120,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

CLASS_ORDER = ("DEF", "MAXP", "MAXPW", "MINW")
CLASS_COLORS = {
    "DEF": "#4C78A8",
    "MAXP": "#54A24B",
    "MAXPW": "#E45756",
    "MINW": "#B279A2",
}

print(f"Independent runs: {N_RUNS}")
print("Independent seeds:", BASE_SEEDS)
print("Data root:", DATA_ROOT.resolve())
print("Results root:", RESULTS_ROOT.resolve())
"""
)

md(
    r"""
## 1.4 File schema and strict loader

Every `.kp` file uses:

```text
number_of_items, capacity
weight_1, profit_1
weight_2, profit_2
...
weight_n, profit_n
```

Both Train and Test now use the same `MINW` class name. The loader requires the
four exact directory names, validates every row, and creates a content
fingerprint used only as a defensive overlap check.
"""
)

code(
    r"""
@dataclass
class KnapsackInstance:
    split: str
    class_name: str
    name: str
    path: Path
    capacity: int
    weights: np.ndarray
    profits: np.ndarray
    fingerprint: str
    duplicates_train: bool = False
    excluded_for_balance: bool = False

    @property
    def n_items(self) -> int:
        return len(self.weights)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.split, self.class_name, self.name)

    @property
    def in_primary_holdout(self) -> bool:
        return (
            self.split == "Test"
            and not self.duplicates_train
            and not self.excluded_for_balance
        )


def parse_integer(value: str, path: Path, line: int, field_name: str) -> int:
    number = float(value.strip())
    if not number.is_integer():
        raise ValueError(f"{path}:{line}: {field_name} is not integral: {value!r}")
    return int(number)


def instance_fingerprint(capacity: int, weights: np.ndarray, profits: np.ndarray) -> str:
    # Parsed-content hashing ignores inconsequential newline/decimal formatting.
    payload = np.concatenate(([capacity], weights, profits)).astype(np.int64).tobytes()
    return hashlib.sha256(payload).hexdigest()


def load_instance(path: Path) -> KnapsackInstance:
    rows = list(csv.reader(path.open(newline="", encoding="utf-8")))
    if not rows or len(rows[0]) != 2:
        raise ValueError(f"{path}: expected a two-field header")

    n_items = parse_integer(rows[0][0], path, 1, "number_of_items")
    capacity = parse_integer(rows[0][1], path, 1, "capacity")
    if len(rows) != n_items + 1:
        raise ValueError(
            f"{path}: declares {n_items} items but contains {len(rows) - 1}"
        )

    weights, profits = [], []
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != 2:
            raise ValueError(f"{path}:{line_number}: expected weight, profit")
        weights.append(parse_integer(row[0], path, line_number, "weight"))
        profits.append(parse_integer(row[1], path, line_number, "profit"))

    weight_array = np.asarray(weights, dtype=int)
    profit_array = np.asarray(profits, dtype=int)
    if capacity <= 0 or np.any(weight_array <= 0) or np.any(profit_array <= 0):
        raise ValueError(f"{path}: expected positive capacity, weights, and profits")

    split = path.parts[-3].title()
    class_name = path.parent.name
    if class_name not in CLASS_ORDER:
        raise ValueError(
            f"{path}: class directory must be one of {CLASS_ORDER}; "
            f"found {class_name!r}"
        )
    return KnapsackInstance(
        split=split,
        class_name=class_name,
        name=path.stem,
        path=path,
        capacity=capacity,
        weights=weight_array,
        profits=profit_array,
        fingerprint=instance_fingerprint(capacity, weight_array, profit_array),
    )


paths = sorted(DATA_ROOT.glob("*/*/*.kp"))
instances = [load_instance(path) for path in paths]
train_fingerprints = {
    instance.fingerprint for instance in instances if instance.split == "Train"
}
for instance in instances:
    instance.duplicates_train = (
        instance.split == "Test" and instance.fingerprint in train_fingerprints
    )

train_instances = [instance for instance in instances if instance.split == "Train"]
test_instances = [instance for instance in instances if instance.split == "Test"]

# The advisor-specified balancing rule is deterministic: omit the first 25 DEF
# Test files after sorting their zero-padded filenames.
def_test_order = sorted(
    (instance for instance in test_instances if instance.class_name == "DEF"),
    key=lambda instance: instance.name,
)
BALANCE_EXCLUDED_DEF_NAMES = frozenset(
    instance.name for instance in def_test_order[:25]
)
for instance in test_instances:
    instance.excluded_for_balance = (
        instance.class_name == "DEF"
        and instance.name in BALANCE_EXCLUDED_DEF_NAMES
    )

holdout_instances = [
    instance for instance in test_instances if instance.in_primary_holdout
]

assert len(instances) == 500
assert len(train_instances) == 100
assert len(test_instances) == 400
assert len(BALANCE_EXCLUDED_DEF_NAMES) == 25
assert sorted(BALANCE_EXCLUDED_DEF_NAMES) == [
    f"GA-DEF_EASY_100_{index:03d}" for index in range(25)
]
assert {
    class_name: sum(
        instance.duplicates_train
        for instance in test_instances
        if instance.class_name == class_name
    )
    for class_name in CLASS_ORDER
} == {"DEF": 0, "MAXP": 25, "MAXPW": 25, "MINW": 25}
assert {
    class_name: sum(
        instance.excluded_for_balance
        for instance in test_instances
        if instance.class_name == class_name
    )
    for class_name in CLASS_ORDER
} == {"DEF": 25, "MAXP": 0, "MAXPW": 0, "MINW": 0}
assert {
    class_name: sum(
        instance.in_primary_holdout
        for instance in test_instances
        if instance.class_name == class_name
    )
    for class_name in CLASS_ORDER
} == {class_name: 75 for class_name in CLASS_ORDER}
assert len(holdout_instances) == 300
print("Validated 500 files and a balanced holdout: 75 per class, 300 total.")
"""
)

code(
    r"""
inventory = pd.DataFrame(
    [
        {
            "split": instance.split,
            "class": instance.class_name,
            "instance": instance.name,
            "items": instance.n_items,
            "capacity": instance.capacity,
            "duplicate of train": instance.duplicates_train,
            "advisor balance exclusion": instance.excluded_for_balance,
            "primary holdout": instance.in_primary_holdout,
            "weight mean": instance.weights.mean(),
            "profit mean": instance.profits.mean(),
            "correlation": np.corrcoef(instance.weights, instance.profits)[0, 1],
        }
        for instance in instances
    ]
)

validation_table = (
    inventory.groupby(["split", "class"], sort=False)
    .agg(
        files=("instance", "count"),
        items=("items", "first"),
        capacity=("capacity", "first"),
        train_duplicates=("duplicate of train", "sum"),
        balance_exclusions=("advisor balance exclusion", "sum"),
        primary_holdout=("primary holdout", "sum"),
        mean_correlation=("correlation", "mean"),
    )
    .reindex(pd.MultiIndex.from_product(
        [["Train", "Test"], CLASS_ORDER], names=["split", "class"]
    ))
)
display(validation_table.round(3))
"""
)

code(
    r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

counts = inventory.groupby(["split", "class"]).size().unstack(0).reindex(CLASS_ORDER)
counts.plot.bar(ax=axes[0], color=["#4C78A8", "#F2A541"], width=0.75)
axes[0].set(title="Files supplied by split and class", xlabel="class", ylabel="instances")
axes[0].tick_params(axis="x", rotation=0)

duplicate_counts = (
    inventory[inventory["split"] == "Test"]
    .groupby("class")["duplicate of train"]
    .sum()
    .reindex(CLASS_ORDER)
)
balance_counts = (
    inventory[inventory["split"] == "Test"]
    .groupby("class")["advisor balance exclusion"]
    .sum()
    .reindex(CLASS_ORDER)
)
bars = axes[1].bar(
    CLASS_ORDER,
    [75] * len(CLASS_ORDER),
    label="balanced holdout",
    color="#54A24B",
)
axes[1].bar(
    CLASS_ORDER,
    duplicate_counts,
    bottom=[75] * len(CLASS_ORDER),
    label="known train overlap",
    color="#E45756",
)
axes[1].bar(
    CLASS_ORDER,
    balance_counts,
    bottom=75 + duplicate_counts.to_numpy(),
    label="advisor DEF exclusion",
    color="#F2A541",
)
for bar in bars:
    axes[1].text(
        bar.get_x() + bar.get_width()/2,
        37.5,
        "75 retained",
        ha="center",
        va="center",
        fontsize=8,
        color="white",
    )
axes[1].set(title="Balanced primary evaluation set", xlabel="class", ylabel="test instances", ylim=(0, 108))
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 1.5 Optimization target, exact oracle, and baselines

For instance \(j\), GEP maximizes the fraction of the exact optimum:

\[
Q_j(g)=\frac{\text{profit obtained by gene }g}
{\text{optimal profit from dynamic programming}}.
\]

The exact value is used only to normalize fitness and validation results. The
evolved formula receives no optimal item markers.

Capacity is only 64, so a conventional \(O(nC)\) dynamic program cheaply gives
the oracle for all 500 files. Four deterministic baselines verify the field
order and contextualize GEP:

- **DEF:** original row order;
- **MAXP:** descending profit;
- **MAXPW:** descending profit/weight;
- **MINW:** ascending weight.
"""
)

code(
    r"""
@dataclass
class PackingSolution:
    selected: np.ndarray
    total_weight: int
    total_profit: int
    method: str

    @property
    def item_count(self) -> int:
        return int(self.selected.sum())

    @property
    def selected_ids(self) -> list[int]:
        return (np.flatnonzero(self.selected) + 1).tolist()


def solution_from_mask(
    instance: KnapsackInstance,
    selected: np.ndarray,
    method: str,
) -> PackingSolution:
    selected = np.asarray(selected, dtype=bool)
    total_weight = int(instance.weights[selected].sum())
    total_profit = int(instance.profits[selected].sum())
    if total_weight > instance.capacity:
        raise AssertionError(f"{method} is infeasible for {instance.name}")
    return PackingSolution(selected, total_weight, total_profit, method)


def solve_exact_dp(instance: KnapsackInstance) -> PackingSolution:
    n, capacity = instance.n_items, instance.capacity
    dp = np.zeros((n + 1, capacity + 1), dtype=int)
    for item in range(1, n + 1):
        weight = int(instance.weights[item - 1])
        profit = int(instance.profits[item - 1])
        dp[item] = dp[item - 1]
        if weight <= capacity:
            candidate = dp[item - 1, : capacity + 1 - weight] + profit
            dp[item, weight:] = np.maximum(dp[item, weight:], candidate)

    remaining = int(np.argmax(dp[n]))
    selected = np.zeros(n, dtype=bool)
    for item in range(n, 0, -1):
        if dp[item, remaining] != dp[item - 1, remaining]:
            selected[item - 1] = True
            remaining -= int(instance.weights[item - 1])

    solution = solution_from_mask(instance, selected, "Exact DP")
    assert solution.total_profit == int(dp[n].max())
    return solution


def pack_by_scores(
    instance: KnapsackInstance,
    scores: np.ndarray,
    method: str,
) -> PackingSolution:
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (instance.n_items,):
        scores = np.broadcast_to(scores, (instance.n_items,)).copy()
    scores = np.nan_to_num(scores, nan=-1e12, posinf=1e12, neginf=-1e12)

    item_ids = np.arange(instance.n_items)
    # lexsort makes score primary and original row position the stable tie-break.
    order = np.lexsort((item_ids, -scores))
    selected = np.zeros(instance.n_items, dtype=bool)
    remaining = instance.capacity
    for item in order:
        weight = int(instance.weights[item])
        if weight <= remaining:
            selected[item] = True
            remaining -= weight
    return solution_from_mask(instance, selected, method)


def named_score_vectors(instance: KnapsackInstance) -> dict[str, np.ndarray]:
    return {
        "DEF": -np.arange(instance.n_items, dtype=float),
        "MAXP": instance.profits.astype(float),
        "MAXPW": instance.profits / instance.weights,
        "MINW": -instance.weights.astype(float),
    }


exact_solutions = {instance.key: solve_exact_dp(instance) for instance in instances}
baseline_rows = []
for instance in instances:
    optimum = exact_solutions[instance.key].total_profit
    for method, scores in named_score_vectors(instance).items():
        solution = pack_by_scores(instance, scores, method)
        baseline_rows.append(
            {
                "split": instance.split,
                "class": instance.class_name,
                "instance": instance.name,
                "duplicates_train": instance.duplicates_train,
                "excluded_for_balance": instance.excluded_for_balance,
                "primary_holdout": instance.in_primary_holdout,
                "method": method,
                "profit": solution.total_profit,
                "optimum": optimum,
                "quality": solution.total_profit / optimum,
                "exact": solution.total_profit == optimum,
            }
        )

baseline_results = pd.DataFrame(baseline_rows)
"""
)

code(
    r"""
baseline_holdout = baseline_results[
    baseline_results["primary_holdout"]
]
baseline_matrix = (
    baseline_holdout.groupby(["class", "method"])["quality"]
    .mean()
    .mul(100)
    .unstack()
    .reindex(index=CLASS_ORDER, columns=CLASS_ORDER)
)

fig, ax = plt.subplots(figsize=(8, 4.5))
image = ax.imshow(baseline_matrix, cmap="YlGn", vmin=25, vmax=100, aspect="auto")
for row in range(4):
    for column in range(4):
        value = baseline_matrix.iloc[row, column]
        text_color = "white" if value >= 78 else "#222222"
        ax.text(column, row, f"{value:.1f}%", ha="center", va="center", color=text_color)
ax.set_xticks(range(4), baseline_matrix.columns)
ax.set_yticks(range(4), baseline_matrix.index)
ax.set(xlabel="packing heuristic", ylabel="test class", title="Named baselines on the balanced 300-instance holdout")
fig.colorbar(image, ax=ax, label="mean % of exact optimum")
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 1.6 GEP genotype, terminals, and phenotype

The core representation is unchanged from the earlier notebooks:

- fixed-length Karva genotype;
- variable-size expression-tree phenotype;
- head positions accept functions or terminals;
- tail positions accept terminals only;
- point mutation and one-point recombination preserve syntactic validity.

We retain arithmetic functions \(F=\{+,-,\times,\operatorname{pdiv}\}\) and
add three instance-context terminals to the earlier item terminals:

| Terminal | Meaning | Range/role |
|---|---|---|
| `P` | item profit / maximum instance profit | item-specific |
| `W` | item weight / maximum instance weight | item-specific |
| `O` | original-order priority | 1 for first row, 0 for last |
| `C` | rescaled profit-weight correlation | instance context in [0,1] |
| `MP` | mean normalized profit | instance context |
| `MW` | mean normalized weight | instance context |
| `1`, `0` | numeric constants | building blocks |

Context terminals are constant across items within one instance, but nonlinear
expressions can use them to alter how `P`, `W`, and `O` are ranked in different
instance distributions. The decoder still sees no class label. Because the
chromosome is a fixed-width character string, `MP` and `MW` are encoded by the
single-character genotype aliases `A` and `B`; all phenotype formulas translate
them back to `MP` and `MW`.
"""
)

code(
    r"""
EPSILON = 1e-12


def protected_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_array, b_array = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )
    result = np.ones_like(a_array, dtype=float)
    np.divide(a_array, b_array, out=result, where=np.abs(b_array) > EPSILON)
    return result


@dataclass(frozen=True)
class Primitive:
    symbol: str
    arity: int
    function: Callable[..., np.ndarray]


PRIMITIVES = {
    "+": Primitive("+", 2, np.add),
    "-": Primitive("-", 2, np.subtract),
    "*": Primitive("*", 2, np.multiply),
    "/": Primitive("/", 2, protected_divide),
}
FUNCTIONS = tuple(PRIMITIVES)
# A chromosome is a fixed-width string, so every genotype token must occupy one
# character.  A and B are the encoded forms of the two mean-value terminals;
# formulas and tables translate them back to the readable labels MP and MW.
TERMINALS = ("P", "W", "O", "C", "A", "B", "1", "0")
DISPLAY_SYMBOL = {"A": "MP", "B": "MW"}
ARITY = {symbol: primitive.arity for symbol, primitive in PRIMITIVES.items()}
ARITY.update({terminal: 0 for terminal in TERMINALS})

HEAD_LENGTH = 8
MAX_ARITY = max(primitive.arity for primitive in PRIMITIVES.values())
TAIL_LENGTH = HEAD_LENGTH * (MAX_ARITY - 1) + 1
GENE_LENGTH = HEAD_LENGTH + TAIL_LENGTH

display(pd.Series({
    "functions": ", ".join(FUNCTIONS),
    "terminals": ", ".join(DISPLAY_SYMBOL.get(symbol, symbol) for symbol in TERMINALS),
    "head length": HEAD_LENGTH,
    "tail length": TAIL_LENGTH,
    "gene length": GENE_LENGTH,
}, name="value").to_frame())
"""
)

code(
    r"""
@dataclass
class Node:
    symbol: str
    children: list["Node"] = field(default_factory=list)

    @property
    def arity(self) -> int:
        return ARITY[self.symbol]


def decode_gene(gene: str) -> tuple[Node, int]:
    if not gene:
        raise ValueError("Gene cannot be empty")
    root = Node(gene[0])
    awaiting: deque[Node] = deque([root] if root.arity else [])
    next_index = 1
    while awaiting:
        parent = awaiting.popleft()
        for _ in range(parent.arity):
            if next_index >= len(gene):
                raise ValueError("Gene ended before its expression tree closed")
            child = Node(gene[next_index])
            next_index += 1
            parent.children.append(child)
            if child.arity:
                awaiting.append(child)
    return root, next_index


def orf_length(gene: str) -> int:
    return decode_gene(gene)[1]


def phenotype_key(gene: str) -> str:
    return gene[:orf_length(gene)]


def to_infix(node: Node) -> str:
    if node.arity == 0:
        return DISPLAY_SYMBOL.get(node.symbol, node.symbol)
    left, right = (to_infix(child) for child in node.children)
    if node.symbol == "/":
        return f"pdiv({left}, {right})"
    return f"({left} {node.symbol} {right})"


def to_ordinary_sympy(node: Node) -> sp.Expr:
    if node.arity == 0:
        if node.symbol in {"0", "1"}:
            return sp.Integer(node.symbol)
        return sp.Symbol(DISPLAY_SYMBOL.get(node.symbol, node.symbol))
    left, right = (to_ordinary_sympy(child) for child in node.children)
    return {
        "+": left + right,
        "-": left - right,
        "*": left * right,
        "/": left / right,
    }[node.symbol]


def simplified_formula(node: Node) -> str:
    # Display aid only: executable evaluation always uses protected division.
    return str(sp.simplify(to_ordinary_sympy(node)))
"""
)

code(
    r"""
def make_environment(instance: KnapsackInstance) -> dict[str, np.ndarray]:
    n = instance.n_items
    normalized_profit = instance.profits / instance.profits.max()
    normalized_weight = instance.weights / instance.weights.max()
    correlation = float(np.corrcoef(instance.weights, instance.profits)[0, 1])
    context = np.full(n, (correlation + 1) / 2, dtype=float)
    return {
        "P": normalized_profit,
        "W": normalized_weight,
        "O": 1 - np.arange(n, dtype=float) / max(n - 1, 1),
        "C": context,
        "A": np.full(n, normalized_profit.mean()),
        "B": np.full(n, normalized_weight.mean()),
        "1": np.ones(n, dtype=float),
        "0": np.zeros(n, dtype=float),
    }


ENVIRONMENTS = {instance.key: make_environment(instance) for instance in instances}


def evaluate_tree(node: Node, environment: dict[str, np.ndarray]) -> np.ndarray:
    if node.arity == 0:
        return environment[node.symbol]
    arguments = [evaluate_tree(child, environment) for child in node.children]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = PRIMITIVES[node.symbol].function(*arguments)
    return np.asarray(values, dtype=float)


def pack_tree(instance: KnapsackInstance, tree: Node, method: str) -> PackingSolution:
    scores = evaluate_tree(tree, ENVIRONMENTS[instance.key])
    scores = np.clip(
        np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9),
        -1e9,
        1e9,
    )
    return pack_by_scores(instance, scores, method)


def pack_gene(instance: KnapsackInstance, gene: str) -> PackingSolution:
    return pack_tree(instance, decode_gene(gene)[0], f"GEP {gene}")
"""
)

md(
    r"""
## 1.7 Fixed search budget and fitness

All models receive the same evolutionary hyperparameters:

- population 72;
- at most 25 generations;
- tournament size 4;
- three elites;
- 70% one-point recombination;
- expected two point mutations per chromosome.

The same population/generation budget makes genetic search depth comparable,
but computational work still scales with the number of fitness cases. A global
candidate is evaluated on 100 instances; a specialist candidate on one. We
therefore record model counts and wall time and do **not** claim equal total
compute among regimes.

For training group \(S\), fitness is

\[
\operatorname{fitness}(g)
=\overline Q(g)+0.05\,Q_{0.10}(g)-10^{-5}|\operatorname{ORF}(g)|,
\]

where \(Q_{0.10}\) is the tenth percentile. The first term rewards average
quality, the second discourages a poor lower tail, and the very small last term
breaks quality ties in favor of shorter expressed programs.
"""
)

code(
    r"""
@dataclass(frozen=True)
class EvolutionConfig:
    # Centralized, modifiable search-budget and genetic-operator parameters.
    population_size: int = 72
    generations: int = 25
    tournament_size: int = 4
    elite_count: int = 3
    # One-point recombination is attempted for each selected parent pair.
    crossover_rate: float = 0.70
    # Expected mutations per chromosome = GENE_LENGTH * mutation_rate = 2.
    mutation_rate: float = 2 / GENE_LENGTH


CONFIG = EvolutionConfig()


def random_gene(rng: np.random.Generator) -> str:
    head = "".join(rng.choice(FUNCTIONS + TERMINALS, size=HEAD_LENGTH))
    tail = "".join(rng.choice(TERMINALS, size=TAIL_LENGTH))
    return head + tail


def is_valid_gene(gene: str) -> bool:
    if len(gene) != GENE_LENGTH:
        return False
    if any(symbol not in FUNCTIONS + TERMINALS for symbol in gene[:HEAD_LENGTH]):
        return False
    if any(symbol not in TERMINALS for symbol in gene[HEAD_LENGTH:]):
        return False
    try:
        decode_gene(gene)
    except ValueError:
        return False
    return True


def mutate_gene(gene: str, rng: np.random.Generator) -> str:
    # Point mutation preserves the distinct head and tail alphabets.
    symbols = list(gene)
    for position, old_symbol in enumerate(symbols):
        if rng.random() >= CONFIG.mutation_rate:
            continue
        alphabet = FUNCTIONS + TERMINALS if position < HEAD_LENGTH else TERMINALS
        alternatives = tuple(symbol for symbol in alphabet if symbol != old_symbol)
        symbols[position] = str(rng.choice(alternatives))
    mutant = "".join(symbols)
    assert is_valid_gene(mutant)
    return mutant


def one_point_recombine(
    parent_a: str,
    parent_b: str,
    rng: np.random.Generator,
) -> tuple[str, str]:
    # Exchange suffixes after one internal cut; fixed length preserves validity.
    cut = int(rng.integers(1, GENE_LENGTH))
    child_a = parent_a[:cut] + parent_b[cut:]
    child_b = parent_b[:cut] + parent_a[cut:]
    assert is_valid_gene(child_a) and is_valid_gene(child_b)
    return child_a, child_b


validation_rng = np.random.default_rng(BASE_SEEDS[0])
assert all(is_valid_gene(random_gene(validation_rng)) for _ in range(2_000))
print("Structural test passed for 2,000 random genes.")
"""
)

code(
    r"""
def quality_vector(gene: str, fitness_cases: list[KnapsackInstance]) -> np.ndarray:
    tree, _ = decode_gene(gene)
    values = []
    for instance in fitness_cases:
        profit = pack_tree(instance, tree, gene).total_profit
        optimum = exact_solutions[instance.key].total_profit
        values.append(profit / optimum)
    return np.asarray(values, dtype=float)


def tournament_select(
    population: list[str],
    fitness: np.ndarray,
    rng: np.random.Generator,
) -> str:
    # Choose the fittest of CONFIG.tournament_size sampled chromosomes.
    contenders = rng.integers(0, len(population), size=CONFIG.tournament_size)
    return population[int(contenders[np.argmax(fitness[contenders])])]


def evolve_formula(
    fitness_cases: list[KnapsackInstance],
    seed: int,
    track_expression_history: bool = False,
) -> tuple[str, pd.DataFrame]:
    # Return both the final gene and its generation-level validation history.
    rng = np.random.default_rng(seed)
    population = [random_gene(rng) for _ in range(CONFIG.population_size)]
    cache: dict[str, tuple[float, np.ndarray]] = {}
    history_rows = []

    def evaluate(gene: str) -> tuple[float, np.ndarray]:
        key = phenotype_key(gene)
        if key not in cache:
            qualities = quality_vector(gene, fitness_cases)
            fitness = (
                float(qualities.mean())
                + 0.05 * float(np.quantile(qualities, 0.10))
                - 1e-5 * len(key)
            )
            cache[key] = (fitness, qualities)
        return cache[key]

    for generation in range(CONFIG.generations + 1):
        evaluated = [evaluate(gene) for gene in population]
        fitness = np.asarray([entry[0] for entry in evaluated])
        order = np.argsort(-fitness)
        best_index = int(order[0])
        best_gene = population[best_index]
        best_quality = evaluated[best_index][1]
        history_row = {
            "generation": generation,
            "best_fitness": float(fitness[best_index]),
            "mean_quality": float(best_quality.mean()),
            "q10_quality": float(np.quantile(best_quality, 0.10)),
            "median_population_fitness": float(np.median(fitness)),
            "unique_phenotypes": len({phenotype_key(gene) for gene in population}),
            "best_orf": orf_length(best_gene),
        }
        if track_expression_history:
            # Elitism carries the best chromosome forward, so this current-best
            # expression is also the best-so-far formula for the global run.
            current_tree, _ = decode_gene(best_gene)
            history_row.update(
                {
                    "current_best_gene": best_gene,
                    "current_best_expression": to_infix(current_tree),
                    "current_best_simplification": simplified_formula(current_tree),
                }
            )
        history_rows.append(history_row)

        if np.allclose(best_quality, 1.0) or generation == CONFIG.generations:
            return best_gene, pd.DataFrame(history_rows)

        next_population = [
            population[int(index)] for index in order[:CONFIG.elite_count]
        ]
        while len(next_population) < CONFIG.population_size:
            parent_a = tournament_select(population, fitness, rng)
            parent_b = tournament_select(population, fitness, rng)
            children = (
                one_point_recombine(parent_a, parent_b, rng)
                if rng.random() < CONFIG.crossover_rate
                else (parent_a, parent_b)
            )
            for child in children:
                next_population.append(mutate_gene(child, rng))
                if len(next_population) == CONFIG.population_size:
                    break
        population = next_population

    raise RuntimeError("Evolution loop exited unexpectedly")
"""
)

md(
    r"""
## 1.8 Analysis plan and estimands

The primary score is mean \(100Q\), interpreted as **percentage of exact
optimum recovered**. Supporting measures are:

- exact-solution rate;
- mean and worst optimality gap \(100(1-Q)\);
- expressed program length;
- train-to-holdout generalization gap;
- elapsed fitting time.

Primary comparisons:

1. class GEP versus global GEP on the same 300 balanced holdout instances;
2. both generalizing regimes versus MAXPW and the class-label heuristic;
3. specialist fitted performance as a visibly separated in-sample reference.

All headline class comparisons are equally weighted because every class
contributes exactly 75 holdout instances.
"""
)

md(
    r"""
# 2. Experimentation

The experimental target is **30 complete, independent evolutionary runs** for
each regime. Run number—not an individual knapsack instance—is the unit of
stochastic replication. The common run numbers also preserve pairing between
the class and global comparisons.

## 2.1 Reproducible experiment runner

The next cell is the only expensive cell. It fits all **15,150 models** and
writes 45,000 model-instance evaluations plus model, history, and baseline
tables under `results/`.

Set `RUN_EXPERIMENTS = False` only after a complete 30-run result set has been
saved. Changing `N_RUNS`, the seeds, or a genetic-operator setting requires a
fresh execution.
"""
)

code(
    r"""
# Expensive switch: True regenerates every stochastic model and raw CSV.
RUN_EXPERIMENTS = True

MODEL_PATH = RESULTS_ROOT / "gep_generalization_models.csv"
EVALUATION_PATH = RESULTS_ROOT / "gep_generalization_evaluations.csv"
HISTORY_PATH = RESULTS_ROOT / "gep_generalization_histories.csv"
BASELINE_PATH = RESULTS_ROOT / "gep_generalization_baselines.csv"


def grouped(split: str, class_name: str | None = None) -> list[KnapsackInstance]:
    return [
        instance for instance in instances
        if instance.split == split
        and (class_name is None or instance.class_name == class_name)
    ]


def evaluation_scope(
    instance: KnapsackInstance,
    fitted_keys: set[tuple[str, str, str]],
) -> str:
    if instance.key in fitted_keys:
        return "fitted"
    if instance.split == "Test" and instance.duplicates_train:
        return "test-overlap"
    if instance.split == "Test" and instance.excluded_for_balance:
        return "balance-excluded"
    if instance.split == "Test":
        return "balanced-holdout"
    return "other"


def run_all_experiments():
    model_rows, evaluation_rows, history_rows = [], [], []

    def fit_and_record(
        regime: str,
        run: int,
        seed: int,
        model_id: str,
        fitness_cases: list[KnapsackInstance],
        evaluation_cases: list[KnapsackInstance],
        store_history: bool,
        track_expression_history: bool = False,
    ) -> None:
        started = perf_counter()
        gene, history = evolve_formula(
            fitness_cases,
            seed,
            track_expression_history=track_expression_history,
        )
        elapsed = perf_counter() - started
        tree, active = decode_gene(gene)
        training_quality = quality_vector(gene, fitness_cases)
        fitted_keys = {instance.key for instance in fitness_cases}

        model_rows.append(
            {
                "regime": regime,
                "run": run,
                "seed": seed,
                "model_id": model_id,
                "training_instances": len(fitness_cases),
                "training_split": "+".join(sorted({i.split for i in fitness_cases})),
                "training_class": "+".join(sorted({i.class_name for i in fitness_cases})),
                "gene": gene,
                "orf": active,
                "expression": to_infix(tree),
                "ordinary_simplification": simplified_formula(tree),
                "generations": int(history["generation"].iloc[-1]),
                "training_mean_quality": float(training_quality.mean()),
                "training_q10_quality": float(np.quantile(training_quality, 0.10)),
                "training_exact_rate": float(np.isclose(training_quality, 1).mean()),
                "elapsed_seconds": elapsed,
            }
        )

        if store_history:
            annotated = history.assign(regime=regime, run=run, model_id=model_id)
            history_rows.extend(annotated.to_dict("records"))

        for instance in evaluation_cases:
            solution = pack_tree(instance, tree, f"{regime}:{model_id}")
            optimum = exact_solutions[instance.key].total_profit
            scope = evaluation_scope(instance, fitted_keys)
            evaluation_rows.append(
                {
                    "regime": regime,
                    "run": run,
                    "seed": seed,
                    "model_id": model_id,
                    "eval_split": instance.split,
                    "class": instance.class_name,
                    "instance": instance.name,
                    "scope": scope,
                    "duplicates_train": instance.duplicates_train,
                    "excluded_for_balance": instance.excluded_for_balance,
                    "profit": solution.total_profit,
                    "optimum": optimum,
                    "quality": solution.total_profit / optimum,
                    "gap_pct": 100 * (optimum - solution.total_profit) / optimum,
                    "exact": solution.total_profit == optimum,
                    "packed_weight": solution.total_weight,
                    "capacity": instance.capacity,
                    "selected_items": " ".join(map(str, solution.selected_ids)),
                }
            )

    # Regime 1: one independently fitted formula for every supplied instance.
    specialist_cases = sorted(instances, key=lambda x: x.key)
    for run, base_seed in enumerate(BASE_SEEDS, start=1):
        for model_number, instance in enumerate(specialist_cases):
            model_id = f"specialist:{instance.split}:{instance.class_name}:{instance.name}"
            fit_and_record(
                regime="Specialist",
                run=run,
                seed=base_seed + 1009 * (model_number + 1),
                model_id=model_id,
                fitness_cases=[instance],
                evaluation_cases=[instance],
                store_history=instance.name.endswith("_000"),
            )
        print(f"Specialist regime: completed run {run}/{N_RUNS}")

    # Regime 2: four class-level formulas per independent run.
    for run, base_seed in enumerate(BASE_SEEDS, start=1):
        for class_number, class_name in enumerate(CLASS_ORDER):
            train_group = grouped("Train", class_name)
            eval_group = train_group + grouped("Test", class_name)
            fit_and_record(
                regime="Class",
                run=run,
                seed=base_seed + 200_000 + class_number * 1009,
                model_id=f"class:{class_name}:run{run}",
                fitness_cases=train_group,
                evaluation_cases=eval_group,
                store_history=True,
            )
        print(f"Class regime: completed run {run}/{N_RUNS}")

    # Regime 3: one formula trained across every class per independent run.
    for run, base_seed in enumerate(BASE_SEEDS, start=1):
        fit_and_record(
            regime="Global",
            run=run,
            seed=base_seed + 400_000,
            model_id=f"global:run{run}",
            fitness_cases=train_instances,
            evaluation_cases=train_instances + test_instances,
            store_history=True,
            # Save the best gene and readable expression at every generation.
            track_expression_history=True,
        )
        print(f"Global regime: completed run {run}/{N_RUNS}")

    return (
        pd.DataFrame(model_rows),
        pd.DataFrame(evaluation_rows),
        pd.DataFrame(history_rows),
    )


if RUN_EXPERIMENTS:
    models, evaluations, histories = run_all_experiments()
    models.to_csv(MODEL_PATH, index=False)
    evaluations.to_csv(EVALUATION_PATH, index=False)
    histories.to_csv(HISTORY_PATH, index=False)
    baseline_results.to_csv(BASELINE_PATH, index=False)
else:
    models = pd.read_csv(MODEL_PATH)
    evaluations = pd.read_csv(EVALUATION_PATH)
    histories = pd.read_csv(HISTORY_PATH)
    baseline_results = pd.read_csv(BASELINE_PATH)

print(f"Models: {len(models):,}")
print(f"Model-instance evaluations: {len(evaluations):,}")
print(f"Stored convergence rows: {len(histories):,}")
"""
)

md(
    r"""
## 2.2 Execution-integrity checks

Assertions are part of the experiment, not decoration. They verify the model
count implied by the design, 30 complete repeats, feasibility of every
packing, global expression tracking, and the expected evaluation scopes.
"""
)

code(
    r"""
EXPECTED_RUNS = set(range(1, N_RUNS + 1))
EXPECTED_MODELS = N_RUNS * (len(instances) + len(CLASS_ORDER) + 1)
EXPECTED_EVALUATIONS = N_RUNS * 1_500

assert len(models) == EXPECTED_MODELS == 15_150
assert set(models["run"]) == EXPECTED_RUNS
expected_regime_counts = {
    **{("Specialist", run): 500 for run in EXPECTED_RUNS},
    **{("Class", run): 4 for run in EXPECTED_RUNS},
    **{("Global", run): 1 for run in EXPECTED_RUNS},
}
assert models.groupby(["regime", "run"]).size().to_dict() == expected_regime_counts
assert (evaluations["packed_weight"] <= evaluations["capacity"]).all()
assert (evaluations["profit"] <= evaluations["optimum"]).all()
assert len(evaluations) == EXPECTED_EVALUATIONS == 45_000

global_history = histories[histories["regime"] == "Global"].copy()
assert set(global_history["run"]) == EXPECTED_RUNS
assert global_history.groupby("run")["model_id"].nunique().eq(1).all()
assert global_history[
    ["current_best_gene", "current_best_expression", "current_best_simplification"]
].notna().all().all()
assert global_history.groupby("run")["generation"].min().eq(0).all()

model_inventory = (
    models.groupby(["regime", "run"])
    .agg(
        models=("model_id", "count"),
        mean_training_cases=("training_instances", "mean"),
        mean_generations=("generations", "mean"),
        mean_orf=("orf", "mean"),
        elapsed_seconds=("elapsed_seconds", "sum"),
    )
)
display(model_inventory.round(3))
print("All feasibility, count, and oracle-bound checks passed.")
"""
)

md(
    r"""
## 2.3 What one experimental record means

The following samples make the output schema concrete:

- a **model row** records one evolved gene and its training context;
- an **evaluation row** records that model's packing on one instance;
- `scope` distinguishes fitted, overlapping-test, advisor-excluded, and
  balanced-holdout results;
- item IDs are one-based source-file row positions.
"""
)

code(
    r"""
display(models.head(3))
display(evaluations.head(3))
"""
)

md(
    r"""
# 3. Results

## 3.1 Constructing comparable result views

Two result views prevent accidental apples-to-oranges comparisons:

1. specialist GEP on the 400 test instances it directly fitted;
2. class/global GEP on the balanced 300-instance holdout, 75 per class.
"""
)

code(
    r"""
specialist_test = evaluations[
    (evaluations["regime"] == "Specialist")
    & (evaluations["eval_split"] == "Test")
    & (evaluations["scope"] == "fitted")
].copy()

generalization_holdout = evaluations[
    evaluations["regime"].isin(["Class", "Global"])
    & (evaluations["scope"] == "balanced-holdout")
].copy()

provided_test = evaluations[
    evaluations["regime"].isin(["Class", "Global"])
    & (evaluations["eval_split"] == "Test")
].copy()

assert len(specialist_test) == N_RUNS * 400
assert len(generalization_holdout) == N_RUNS * 2 * 300
assert len(provided_test) == N_RUNS * 2 * 400
assert generalization_holdout.groupby("class")["instance"].nunique().to_dict() == {
    class_name: 75 for class_name in CLASS_ORDER
}
"""
)

code(
    r"""
def run_metrics(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    return (
        frame.groupby(["regime", "run"])
        .agg(
            instances=("instance", "count"),
            mean_quality=("quality", "mean"),
            median_quality=("quality", "median"),
            worst_quality=("quality", "min"),
            exact_rate=("exact", "mean"),
            mean_gap_pct=("gap_pct", "mean"),
        )
        .reset_index()
        .assign(evaluation=label)
    )


run_level = pd.concat(
    [
        run_metrics(specialist_test, "fitted test (not holdout)"),
        run_metrics(generalization_holdout, "300 balanced holdout"),
    ],
    ignore_index=True,
)
display(run_level.assign(
    mean_quality=lambda d: 100*d.mean_quality,
    median_quality=lambda d: 100*d.median_quality,
    worst_quality=lambda d: 100*d.worst_quality,
    exact_rate=lambda d: 100*d.exact_rate,
).round(3))
"""
)

md(
    r"""
## 3.2 Overall baseline effectiveness

Error bars below are one sample standard deviation across the 30 independent
evolutionary repeats. The specialist bar is hatched because it fits the test
instance itself. The class and global bars are honest holdout estimates.

Two deterministic references are included:

- **class-label baseline:** use DEF/MAXP/MAXPW/MINW according to folder label;
- **universal MAXPW:** use profit density for every class.
"""
)

code(
    r"""
primary_runs = run_level[
    ((run_level["regime"] == "Specialist") & (run_level["evaluation"] == "fitted test (not holdout)"))
    | (run_level["regime"].isin(["Class", "Global"]) & (run_level["evaluation"] == "300 balanced holdout"))
]

gep_overall = (
    primary_runs.groupby("regime")["mean_quality"]
    .agg(["mean", "std", "min", "max"])
    .mul(100)
)

holdout_baselines = baseline_results[
    baseline_results["primary_holdout"]
].copy()
class_label_quality = holdout_baselines[
    holdout_baselines["method"] == holdout_baselines["class"]
]["quality"].mean()
maxpw_quality = holdout_baselines[
    holdout_baselines["method"] == "MAXPW"
]["quality"].mean()

plot_rows = [
    ("Specialist\n(fitted)", gep_overall.loc["Specialist", "mean"], gep_overall.loc["Specialist", "std"], "#F2A541"),
    ("Class GEP\n(unseen)", gep_overall.loc["Class", "mean"], gep_overall.loc["Class", "std"], "#4C78A8"),
    ("Global GEP\n(unseen)", gep_overall.loc["Global", "mean"], gep_overall.loc["Global", "std"], "#B279A2"),
    ("Class-label\nbaseline", 100*class_label_quality, 0, "#54A24B"),
    ("MAXPW\nbaseline", 100*maxpw_quality, 0, "#E45756"),
]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(
    [row[0] for row in plot_rows],
    [row[1] for row in plot_rows],
    yerr=[row[2] for row in plot_rows],
    color=[row[3] for row in plot_rows],
    capsize=5,
)
bars[0].set_hatch("//")
for bar, row in zip(bars, plot_rows):
    ax.text(bar.get_x()+bar.get_width()/2, row[1]+0.15, f"{row[1]:.2f}%", ha="center", fontsize=9)
ax.set(ylabel="mean % of exact optimum", title="GEP effectiveness baseline", ylim=(90, 101.2))
ax.text(0.01, 0.02, "Hatched specialist score is fitted, not out-of-sample.", transform=ax.transAxes, fontsize=9)
plt.tight_layout()
plt.show()

display(gep_overall.round(4))
"""
)

md(
    r"""
## 3.3 Results by class

The class breakdown answers whether a global formula sacrifices specialized
behavior. Every cell averages 30 runs on the same 75 instances per class.
"""
)

code(
    r"""
class_run_scores = (
    generalization_holdout.groupby(["regime", "run", "class"])["quality"]
    .mean()
    .mul(100)
    .reset_index()
)
class_summary = (
    class_run_scores.groupby(["regime", "class"])["quality"]
    .agg(["mean", "std", "min", "max"])
    .reset_index()
)

class_label_by_class = (
    holdout_baselines[holdout_baselines["method"] == holdout_baselines["class"]]
    .groupby("class")["quality"].mean().mul(100).reindex(CLASS_ORDER)
)

heatmap = class_summary.pivot(index="regime", columns="class", values="mean").reindex(
    index=["Class", "Global"], columns=CLASS_ORDER
)
heatmap.loc["Class-label baseline"] = class_label_by_class

fig, ax = plt.subplots(figsize=(9, 3.8))
image = ax.imshow(heatmap, cmap="YlGn", vmin=85, vmax=100, aspect="auto")
for row in range(heatmap.shape[0]):
    for column in range(heatmap.shape[1]):
        value = heatmap.iloc[row, column]
        text_color = "white" if value >= 97.5 else "#222222"
        ax.text(column, row, f"{value:.2f}%", ha="center", va="center", color=text_color)
ax.set_xticks(range(4), heatmap.columns)
ax.set_yticks(range(3), heatmap.index)
ax.set(title="Balanced-holdout quality by class", xlabel="instance class")
fig.colorbar(image, ax=ax, label="mean % of exact optimum")
plt.tight_layout()
plt.show()

display(class_summary.round(4))
"""
)

md(
    r"""
## 3.4 Train-to-test generalization gap

For class and global models, a positive gap means training performance exceeds
balanced-holdout performance. A small gap with a low score indicates underfitting; a
large gap indicates overfitting. Both score and gap must be read together.
"""
)

code(
    r"""
generalizing = evaluations[evaluations["regime"].isin(["Class", "Global"])]
train_scores = (
    generalizing[generalizing["scope"] == "fitted"]
    .groupby(["regime", "run"])["quality"].mean()
)
holdout_scores = (
    generalizing[generalizing["scope"] == "balanced-holdout"]
    .groupby(["regime", "run"])["quality"].mean()
)
gap_runs = (
    pd.concat({"train": train_scores, "unseen": holdout_scores}, axis=1)
    .reset_index()
)
gap_runs["generalization_gap_pp"] = 100 * (gap_runs["train"] - gap_runs["unseen"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for regime, color in [("Class", "#4C78A8"), ("Global", "#B279A2")]:
    subset = gap_runs[gap_runs["regime"] == regime]
    for _, row in subset.iterrows():
        axes[0].plot(["train", "unseen"], 100*row[["train", "unseen"]], marker="o", color=color, alpha=0.7)
    axes[1].bar(
        [f"{regime}\nrun {run}" for run in subset["run"]],
        subset["generalization_gap_pp"],
        color=color,
        alpha=0.8,
    )
axes[0].set(ylabel="mean % of exact optimum", title="Train versus balanced holdout")
axes[1].axhline(0, color="#333333", linewidth=1)
axes[1].set(ylabel="train − unseen (percentage points)", title="Generalization gap")
axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()

display(gap_runs.assign(train=100*gap_runs.train, unseen=100*gap_runs.unseen).round(4))
"""
)

md(
    r"""
## 3.5 Run-level variability and paired inference

With 30 independent run-level observations, the 95% interval uses
\(t_{0.975,29}=2.045\):

\[
\bar x \pm 2.045\frac{s}{\sqrt{30}}.
\]

The paired class-minus-global interval uses the same 30 run numbers. Excluding
zero at the 5% level is evidence about this configured experiment, not a claim
that the effect generalizes to every GEP design or knapsack distribution.
"""
)

code(
    r"""
# Two-sided 95% Student-t critical value for 30 runs (df = 29).
T_CRITICAL_95_DF29 = 2.04523


def run_level_interval(values: pd.Series) -> pd.Series:
    values = values.astype(float)
    assert len(values) == N_RUNS
    mean = values.mean()
    std = values.std(ddof=1)
    half_width = T_CRITICAL_95_DF29 * std / np.sqrt(N_RUNS)
    return pd.Series({
        "mean_pct": 100*mean,
        "std_pct": 100*std,
        "ci95_low_pct": max(0.0, 100*(mean-half_width)),
        "ci95_high_pct": min(100.0, 100*(mean+half_width)),
        "min_pct": 100*values.min(),
        "max_pct": 100*values.max(),
    })


interval_input = primary_runs.groupby(["regime", "run"])["mean_quality"].first().reset_index()
intervals = interval_input.groupby("regime")["mean_quality"].apply(run_level_interval).unstack()
display(intervals.round(4))

paired = (
    primary_runs[primary_runs["regime"].isin(["Class", "Global"])]
    .pivot(index="run", columns="regime", values="mean_quality")
)
paired["Class minus Global (pp)"] = 100*(paired["Class"] - paired["Global"])
display(paired.round(4))

diff = paired["Class minus Global (pp)"]
assert len(diff) == N_RUNS
diff_half_width = T_CRITICAL_95_DF29 * diff.std(ddof=1) / np.sqrt(N_RUNS)
diff_low = diff.mean() - diff_half_width
diff_high = diff.mean() + diff_half_width
print(
    f"Paired class − global difference: {diff.mean():.4f} pp "
    f"(95% run-level t interval {diff_low:.4f} to {diff_high:.4f}). "
    f"Interval excludes zero: {diff_low > 0 or diff_high < 0}."
)
"""
)

md(
    r"""
## 3.6 Formula stability and interpretability

The table lists every class/global formula, rather than selecting the best seed
after observing test performance. Algebraic simplification treats protected
division as ordinary division for readability; the raw expression is the
executable definition.
"""
)

code(
    r"""
interpretable_models = models[models["regime"].isin(["Class", "Global"])][
    [
        "regime", "run", "training_class", "gene", "orf", "expression",
        "ordinary_simplification", "training_mean_quality", "generations",
    ]
].copy()
interpretable_models["training_mean_quality"] *= 100
display(interpretable_models.round(3))

formula_stability = (
    models[models["regime"].isin(["Class", "Global"])]
    .groupby(["regime", "training_class"])
    .agg(
        unique_phenotypes=("expression", "nunique"),
        mean_orf=("orf", "mean"),
        min_orf=("orf", "min"),
        max_orf=("orf", "max"),
    )
)
display(formula_stability.round(2))
"""
)

code(
    r"""
def plot_gene(gene: str, ax: plt.Axes, title: str) -> None:
    active_end = orf_length(gene)
    for position, symbol in enumerate(gene):
        active = position < active_end
        in_head = position < HEAD_LENGTH
        color = "#4C78A8" if in_head else "#F2A541"
        ax.add_patch(Rectangle(
            (position, 0), 0.92, 1,
            facecolor=color, edgecolor="white",
            alpha=1 if active else 0.18,
        ))
        ax.text(
            position+0.46, 0.55, DISPLAY_SYMBOL.get(symbol, symbol),
            ha="center", va="center", fontsize=9, fontweight="bold",
            color="white" if active else "#444444",
        )
    ax.axvline(HEAD_LENGTH-0.04, linestyle="--", color="#333333", linewidth=1)
    ax.set(xlim=(-0.1, GENE_LENGTH+0.05), ylim=(-0.15, 1.28), title=title)
    ax.axis("off")


run_one_models = models[
    (models["run"] == 1) & models["regime"].isin(["Class", "Global"])
].sort_values(["regime", "training_class"])

fig, axes = plt.subplots(len(run_one_models), 1, figsize=(14, 9))
for (_, row), ax in zip(run_one_models.iterrows(), axes):
    label = row["training_class"] if row["regime"] == "Class" else "ALL CLASSES"
    plot_gene(row["gene"], ax, f"{row['regime']} / {label}: ORF {row['orf']}/{GENE_LENGTH}")
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 3.7 Convergence and global-formula evolution

Thin lines show individual searches; the heavy line and band show the mean and
interquartile range. Specialist histories remain limited to representative
`_000` instances. For every global run, the history CSV additionally stores the
current-best gene, readable expression, and ordinary simplification at every
generation, making formula changes traceable rather than reconstructing only
the final model.
"""
)

code(
    r"""
general_history = histories[histories["regime"].isin(["Class", "Global"])].copy()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for regime, ax in zip(["Class", "Global"], axes):
    subset = general_history[general_history["regime"] == regime]
    for (run, model_id), curve in subset.groupby(["run", "model_id"]):
        ax.plot(
            curve["generation"],
            100*curve["mean_quality"],
            color="#4C78A8" if regime == "Class" else "#B279A2",
            alpha=0.10,
            linewidth=0.8,
        )
    generation_summary = subset.groupby("generation")["mean_quality"].agg(
        mean="mean",
        q25=lambda values: values.quantile(0.25),
        q75=lambda values: values.quantile(0.75),
    )
    color = "#4C78A8" if regime == "Class" else "#B279A2"
    ax.fill_between(
        generation_summary.index,
        100*generation_summary["q25"],
        100*generation_summary["q75"],
        color=color,
        alpha=0.20,
        label="interquartile range",
    )
    ax.plot(
        generation_summary.index,
        100*generation_summary["mean"],
        color=color,
        linewidth=2.5,
        label="mean trajectory",
    )
    ax.set(title=f"{regime} models", xlabel="generation", xlim=(0, CONFIG.generations), ylim=(40, 100.5))
axes[0].set_ylabel("training mean % of optimum")
for ax in axes:
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("GEP convergence under the fixed search budget", fontweight="bold")
plt.tight_layout()
plt.show()

# A change row marks the first generation or a new current-best expression.
global_expression_history = global_history.sort_values(["run", "generation"]).copy()
global_expression_history["expression_changed"] = global_expression_history[
    "current_best_expression"
].ne(global_expression_history.groupby("run")["current_best_expression"].shift())
global_formula_changes = global_expression_history[
    global_expression_history["expression_changed"]
].copy()

change_counts = global_expression_history.groupby("run").agg(
    final_generation=("generation", "max"),
    expression_states=("expression_changed", "sum"),
    final_expression=("current_best_expression", "last"),
)
display(change_counts)

# Modify this display selector to inspect another global evolutionary run.
TRAJECTORY_RUN_TO_DISPLAY = 1
display(
    global_formula_changes[
        global_formula_changes["run"] == TRAJECTORY_RUN_TO_DISPLAY
    ][
        [
            "run", "generation", "best_fitness", "mean_quality", "best_orf",
            "current_best_gene", "current_best_expression",
            "current_best_simplification",
        ]
    ].reset_index(drop=True)
)
"""
)

md(
    r"""
## 3.8 Distribution of instance-level outcomes

The left panel shows how often each regime reaches the exact optimum. The right
panel focuses only on failures and uses a logarithmic scale so both small and
rare large gaps remain visible. These run-instance outcomes are not all
independent because one class/global formula is reused across many instances;
run-level summaries remain the unit for stochastic uncertainty.
"""
)

code(
    r"""
distribution_frames = {
    "Specialist\n(fitted)": specialist_test,
    "Class GEP\n(balanced)": generalization_holdout[generalization_holdout["regime"] == "Class"],
    "Global GEP\n(balanced)": generalization_holdout[generalization_holdout["regime"] == "Global"],
}
distribution_colors = ["#F2A541", "#4C78A8", "#B279A2"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
exact_rates = [100*frame["exact"].mean() for frame in distribution_frames.values()]
bars = axes[0].bar(distribution_frames.keys(), exact_rates, color=distribution_colors)
for bar, rate in zip(bars, exact_rates):
    axes[0].text(bar.get_x()+bar.get_width()/2, rate+1, f"{rate:.1f}%", ha="center")
axes[0].set(
    ylabel="exact-solution rate (%)",
    title="How often the exact optimum is reached",
    ylim=(0, 105),
)

failure_gaps = [frame.loc[~frame["exact"], "gap_pct"] for frame in distribution_frames.values()]
box = axes[1].boxplot(
    failure_gaps,
    tick_labels=list(distribution_frames),
    patch_artist=True,
    showfliers=True,
    flierprops={"marker": "o", "markersize": 3, "alpha": 0.45},
)
for patch, color in zip(box["boxes"], distribution_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
axes[1].set_yscale("log")
axes[1].set(
    ylabel="optimality gap among non-exact outcomes (%) — log scale",
    title="How large the failures are",
    ylim=(0.05, 100),
)
fig.suptitle("Instance-level outcome distributions", fontweight="bold")
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 3.9 Representative balanced-holdout packings

For each class, the first retained holdout instance is solved by run 1 of the
class formula and run 1 of the global formula. Filled circles are class-GEP
choices; rings identify global-GEP choices. Their overlap shows whether the two
levels learned similar item preferences.
"""
)

code(
    r"""
def gene_for(regime: str, run: int, class_name: str | None = None) -> str:
    subset = models[(models["regime"] == regime) & (models["run"] == run)]
    if class_name is not None:
        subset = subset[subset["training_class"] == class_name]
    return str(subset.iloc[0]["gene"])


fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
global_gene = gene_for("Global", 1)
for class_name, ax in zip(CLASS_ORDER, axes):
    instance = next(i for i in holdout_instances if i.class_name == class_name)
    class_gene = gene_for("Class", 1, class_name)
    class_solution = pack_gene(instance, class_gene)
    global_solution = pack_gene(instance, global_gene)

    ax.scatter(instance.weights, instance.profits, marker="x", color="#BBBBBB", alpha=0.35, s=24)
    ax.scatter(
        instance.weights[class_solution.selected],
        instance.profits[class_solution.selected],
        color=CLASS_COLORS[class_name], s=52, label="class GEP",
    )
    ax.scatter(
        instance.weights[global_solution.selected],
        instance.profits[global_solution.selected],
        facecolors="none", edgecolors="#222222", s=85, linewidths=1.4, label="global GEP",
    )
    optimum = exact_solutions[instance.key].total_profit
    ax.set_title(
        f"{class_name}\nclass {class_solution.total_profit}/{optimum}; "
        f"global {global_solution.total_profit}/{optimum}"
    )
    ax.set_xlabel("weight")
axes[0].set_ylabel("profit")
axes[-1].legend(fontsize=8, loc="lower right")
fig.suptitle("Representative balanced-holdout decisions", fontweight="bold", y=1.04)
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 3.10 Automatically generated findings

This narrative is computed from the result tables so that it remains aligned
with the executed seeds and configuration.
"""
)

code(
    r"""
specialist_score = gep_overall.loc["Specialist", "mean"]
class_score = gep_overall.loc["Class", "mean"]
global_score = gep_overall.loc["Global", "mean"]
class_exact = 100*generalization_holdout[generalization_holdout["regime"] == "Class"]["exact"].mean()
global_exact = 100*generalization_holdout[generalization_holdout["regime"] == "Global"]["exact"].mean()
paired_mean = paired["Class minus Global (pp)"].mean()
class_vs_label = class_score - 100*class_label_quality
global_vs_maxpw = global_score - 100*maxpw_quality
specialist_worst = 100*specialist_test["quality"].min()

display(Markdown(f'''
### Main findings

1. **Specialist capacity.** One formula fitted directly to each test instance
   recovers **{specialist_score:.3f}%** of exact profit on average. This is an
   optimistically biased fitting reference, not a generalization result. Its
   worst run-instance outcome was **{specialist_worst:.3f}%**, showing that a
   finite stochastic search can still fail even when it sees the target instance.
2. **Class-level generalization.** Four class formulas recover
   **{class_score:.3f}%** on the 300 balanced instances, with an exact-solution
   rate of **{class_exact:.2f}%** across run-instance evaluations.
3. **Global generalization.** One cross-class formula recovers
   **{global_score:.3f}%**, with an exact rate of **{global_exact:.2f}%**.
4. **Granularity trade-off.** The paired class-minus-global difference is
   **{paired_mean:.4f} percentage points** on average across 30 independent
   runs. Its 95% run-level interval is **[{diff_low:.4f}, {diff_high:.4f}]**.
5. **Reference rules.** The class-label baseline reaches
   **{100*class_label_quality:.3f}%**; class GEP is
   **{class_vs_label:+.4f} percentage points** relative to it. Universal MAXPW
   reaches **{100*maxpw_quality:.3f}%**, while global GEP improves on that
   class-agnostic rule by **{global_vs_maxpw:+.4f} percentage points** on the
   same balanced holdout.

The experiment is a baseline, not a universal claim of superiority. Tuning on
a validation subset and evaluating new untouched instance families are the
most important next steps.
'''))
"""
)

md(
    r"""
## 3.11 Reproducibility artifacts

The executed experiment writes:

- `results/gep_generalization_models.csv` — all 15,150 genes and fit metadata;
- `results/gep_generalization_evaluations.csv` — all 45,000 model-instance outcomes and selections;
- `results/gep_generalization_histories.csv` — stored convergence traces,
  including the current global expression at every recorded generation;
- `results/gep_generalization_baselines.csv` — deterministic baseline outcomes.

Together with the notebook seed/configuration, these tables allow every plot
and summary to be reconstructed without executing again evolution.
"""
)

md(
    r"""
## References

1. C. Ferreira (2001), **“Gene Expression Programming: A New Adaptive
   Algorithm for Solving Problems.”**
   [Complex Systems PDF](https://www.complex-systems.com/pdf/13-2-1.pdf) ·
   [arXiv record](https://arxiv.org/abs/cs/0102027)
2. C. Ferreira (2001), **“Gene Expression Programming in Problem Solving.”**
   [Tutorial PDF](https://www.gene-expression-programming.com/webpapers/GEPtutorial.pdf)
3. L. F. Plata-González *et al.* (2019), **“Evolutionary-based tailoring of
   synthetic instances for the Knapsack problem.”**
   [Soft Computing article](https://link.springer.com/article/10.1007/s00500-019-03822-w)
4. X. Sánchez-Díaz *et al.* (2021), **“A Feature-Independent
   Hyper-Heuristic Approach for Solving the Knapsack Problem.”**
   [Applied Sciences article](https://www.mdpi.com/2076-3417/11/21/10209)
5. V. Beiranvand, W. Hare, and Y. Lucet (2017), **“Best practices for
   comparing optimization algorithms.”**
   [arXiv record](https://arxiv.org/abs/1709.08242)
6. A. E. Eiben and S. K. Smit (2017), **“On the influence of the number of
   algorithms, problems, and independent runs in the comparison of
   evolutionary algorithms.”**
   [DOI](https://doi.org/10.1016/j.asoc.2017.01.011)

The first two references define GEP's genotype/phenotype representation. The
next two motivate the knapsack families and low-level rules. The final two
support explicit budgets, independent repeats, complete reporting, and using
run-level rather than instance-level replication for stochastic inference.
"""
)

nb["cells"] = cells
nb["nbformat"] = 4
nb["nbformat_minor"] = 5
nbf.write(nb, OUTPUT)
print(f"Wrote {OUTPUT} with {len(cells)} cells")
