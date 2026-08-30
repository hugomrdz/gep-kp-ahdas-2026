"""Faithful, standalone GEP engine for the optional camera-ready repeats.

This module mirrors ``build_generalization_notebook.py``.  It never writes to
``results/`` or source-instance directories.  All qualities are ratios inside
evolution and percentages only at the reporting boundary.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import csv
import hashlib
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
import sympy as sp


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INSTANCES_ROOT = ROOT / "instances"
FAMILIES = ("DEF", "MAXP", "MAXPW", "MINW")
BASE_SEED = 20_260_731
N_RUNS = 30
HEAD_LENGTH = 8
EPSILON = 1e-12


@dataclass
class Instance:
    split: str
    family: str
    name: str
    path: Path
    capacity: int
    weights: np.ndarray
    profits: np.ndarray
    fingerprint: str
    duplicates_train: bool = False
    excluded_for_balance: bool = False

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.split, self.family, self.name)

    @property
    def n_items(self) -> int:
        return int(self.weights.size)


def _integer(value: str, path: Path, line: int, field_name: str) -> int:
    number = float(value.strip())
    if not number.is_integer():
        raise ValueError(f"{path}:{line}: {field_name} is not integral: {value!r}")
    return int(number)


def _fingerprint(capacity: int, weights: np.ndarray, profits: np.ndarray) -> str:
    payload = np.concatenate(([capacity], weights, profits)).astype(np.int64).tobytes()
    return hashlib.sha256(payload).hexdigest()


def load_instance(path: Path) -> Instance:
    rows = list(csv.reader(path.open(newline="", encoding="utf-8")))
    if not rows or len(rows[0]) != 2:
        raise ValueError(f"{path}: expected a two-field header")
    n_items = _integer(rows[0][0], path, 1, "number_of_items")
    capacity = _integer(rows[0][1], path, 1, "capacity")
    if len(rows) != n_items + 1:
        raise ValueError(f"{path}: declares {n_items} items but has {len(rows)-1}")
    weights: list[int] = []
    profits: list[int] = []
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != 2:
            raise ValueError(f"{path}:{line_number}: expected weight, profit")
        weights.append(_integer(row[0], path, line_number, "weight"))
        profits.append(_integer(row[1], path, line_number, "profit"))
    weight_array = np.asarray(weights, dtype=int)
    profit_array = np.asarray(profits, dtype=int)
    split = path.parts[-3].title()
    family = path.parent.name
    if split not in {"Train", "Test"} or family not in FAMILIES:
        raise ValueError(f"Unexpected instance path: {path}")
    return Instance(
        split,
        family,
        path.stem,
        path,
        capacity,
        weight_array,
        profit_array,
        _fingerprint(capacity, weight_array, profit_array),
    )


@dataclass
class Data:
    instances: list[Instance]
    train: list[Instance]
    test: list[Instance]
    holdout: list[Instance]
    optimum: dict[tuple[str, str, str], int]


def exact_profit(instance: Instance) -> int:
    dp = np.zeros((instance.n_items + 1, instance.capacity + 1), dtype=int)
    for item in range(1, instance.n_items + 1):
        weight = int(instance.weights[item - 1])
        profit = int(instance.profits[item - 1])
        dp[item] = dp[item - 1]
        if weight <= instance.capacity:
            candidate = dp[item - 1, : instance.capacity + 1 - weight] + profit
            dp[item, weight:] = np.maximum(dp[item, weight:], candidate)
    return int(dp[-1].max())


def load_data() -> Data:
    instances = [load_instance(path) for path in sorted(INSTANCES_ROOT.glob("*/*/*.kp"))]
    assert len(instances) == 500
    train = [instance for instance in instances if instance.split == "Train"]
    test = [instance for instance in instances if instance.split == "Test"]
    train_hashes = {instance.fingerprint for instance in train}
    for instance in test:
        instance.duplicates_train = instance.fingerprint in train_hashes
    first_def = {
        instance.name
        for instance in sorted(
            (instance for instance in test if instance.family == "DEF"),
            key=lambda instance: instance.name,
        )[:25]
    }
    for instance in test:
        instance.excluded_for_balance = (
            instance.family == "DEF" and instance.name in first_def
        )
    holdout = [
        instance
        for instance in test
        if not instance.duplicates_train and not instance.excluded_for_balance
    ]
    assert len(train) == 100 and len(test) == 400 and len(holdout) == 300
    assert {family: sum(x.family == family for x in holdout) for family in FAMILIES} == {
        family: 75 for family in FAMILIES
    }
    optimum = {instance.key: exact_profit(instance) for instance in instances}
    baseline = pd.read_csv(RESULTS / "gep_generalization_baselines.csv")
    stored = baseline.groupby(["split", "class", "instance"])["optimum"].first()
    for instance in instances:
        assert optimum[instance.key] == int(
            stored.loc[(instance.split, instance.family, instance.name)]
        )
    return Data(instances, train, test, holdout, optimum)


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


def negation(a: np.ndarray) -> np.ndarray:
    return -np.asarray(a, dtype=float)


BASE_PRIMITIVES = {
    "+": Primitive("+", 2, np.add),
    "-": Primitive("-", 2, np.subtract),
    "*": Primitive("*", 2, np.multiply),
    "/": Primitive("/", 2, protected_divide),
}


@dataclass
class Node:
    symbol: str
    children: list["Node"] = field(default_factory=list)


@dataclass(frozen=True)
class SearchSpec:
    terminals: tuple[str, ...] = ("P", "W", "O", "C", "A", "B", "1", "0")
    include_neg: bool = False
    generations: int = 25
    q10_weight: float = 0.05
    parsimony_weight: float = 1e-5
    population_size: int = 72
    tournament_size: int = 4
    elite_count: int = 3
    crossover_rate: float = 0.70

    @property
    def primitives(self) -> dict[str, Primitive]:
        values = dict(BASE_PRIMITIVES)
        if self.include_neg:
            values["~"] = Primitive("~", 1, negation)
        return values

    @property
    def functions(self) -> tuple[str, ...]:
        return tuple(self.primitives)

    @property
    def max_arity(self) -> int:
        return max(primitive.arity for primitive in self.primitives.values())

    @property
    def tail_length(self) -> int:
        return HEAD_LENGTH * (self.max_arity - 1) + 1

    @property
    def gene_length(self) -> int:
        return HEAD_LENGTH + self.tail_length

    @property
    def mutation_rate(self) -> float:
        return 2 / self.gene_length

    @property
    def arity(self) -> dict[str, int]:
        result = {symbol: primitive.arity for symbol, primitive in self.primitives.items()}
        result.update({terminal: 0 for terminal in self.terminals})
        return result


def decode_gene(gene: str, spec: SearchSpec) -> tuple[Node, int]:
    arity = spec.arity
    root = Node(gene[0])
    awaiting: deque[Node] = deque([root] if arity[root.symbol] else [])
    next_index = 1
    while awaiting:
        parent = awaiting.popleft()
        for _ in range(arity[parent.symbol]):
            child = Node(gene[next_index])
            next_index += 1
            parent.children.append(child)
            if arity[child.symbol]:
                awaiting.append(child)
    return root, next_index


def phenotype_key(gene: str, spec: SearchSpec) -> str:
    return gene[: decode_gene(gene, spec)[1]]


DISPLAY = {"A": "MP", "B": "MW"}


def to_infix(node: Node, spec: SearchSpec) -> str:
    arity = spec.arity[node.symbol]
    if arity == 0:
        return DISPLAY.get(node.symbol, node.symbol)
    if arity == 1:
        return f"neg({to_infix(node.children[0], spec)})"
    left, right = (to_infix(child, spec) for child in node.children)
    if node.symbol == "/":
        return f"pdiv({left}, {right})"
    return f"({left} {node.symbol} {right})"


def ordinary(node: Node, spec: SearchSpec) -> sp.Expr:
    arity = spec.arity[node.symbol]
    if arity == 0:
        if node.symbol in {"0", "1"}:
            return sp.Integer(node.symbol)
        return sp.Symbol(DISPLAY.get(node.symbol, node.symbol))
    if arity == 1:
        return -ordinary(node.children[0], spec)
    left, right = (ordinary(child, spec) for child in node.children)
    return {
        "+": left + right,
        "-": left - right,
        "*": left * right,
        "/": left / right,
    }[node.symbol]


def simplification(node: Node, spec: SearchSpec) -> str:
    return str(sp.simplify(ordinary(node, spec)))


def make_environment(instance: Instance) -> dict[str, np.ndarray]:
    n = instance.n_items
    p = instance.profits / instance.profits.max()
    w = instance.weights / instance.weights.max()
    correlation = float(np.corrcoef(instance.weights, instance.profits)[0, 1])
    return {
        "P": p,
        "W": w,
        "O": 1 - np.arange(n, dtype=float) / max(n - 1, 1),
        "C": np.full(n, (correlation + 1) / 2, dtype=float),
        "A": np.full(n, p.mean()),
        "B": np.full(n, w.mean()),
        "1": np.ones(n, dtype=float),
        "0": np.zeros(n, dtype=float),
    }


def evaluate_tree(
    node: Node,
    environment: dict[str, np.ndarray],
    spec: SearchSpec,
) -> np.ndarray:
    if spec.arity[node.symbol] == 0:
        return environment[node.symbol]
    arguments = [evaluate_tree(child, environment, spec) for child in node.children]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        value = spec.primitives[node.symbol].function(*arguments)
    return np.asarray(value, dtype=float)


def pack(
    instance: Instance,
    tree: Node,
    spec: SearchSpec,
    environments: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> tuple[int, int, tuple[int, ...]]:
    scores = evaluate_tree(tree, environments[instance.key], spec)
    if scores.shape != (instance.n_items,):
        scores = np.broadcast_to(scores, (instance.n_items,)).copy()
    scores = np.clip(
        np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9), -1e9, 1e9
    )
    scores = np.nan_to_num(scores, nan=-1e12, posinf=1e12, neginf=-1e12)
    item_ids = np.arange(instance.n_items)
    order = np.lexsort((item_ids, -scores))
    selected = np.zeros(instance.n_items, dtype=bool)
    remaining = instance.capacity
    for item in order:
        weight = int(instance.weights[item])
        if weight <= remaining:
            selected[item] = True
            remaining -= weight
    total_weight = int(instance.weights[selected].sum())
    total_profit = int(instance.profits[selected].sum())
    assert total_weight <= instance.capacity
    return total_profit, total_weight, tuple((np.flatnonzero(selected) + 1).tolist())


def random_gene(rng: np.random.Generator, spec: SearchSpec) -> str:
    head = "".join(rng.choice(spec.functions + spec.terminals, size=HEAD_LENGTH))
    tail = "".join(rng.choice(spec.terminals, size=spec.tail_length))
    return head + tail


def mutate_gene(gene: str, rng: np.random.Generator, spec: SearchSpec) -> str:
    symbols = list(gene)
    for position, old in enumerate(symbols):
        if rng.random() >= spec.mutation_rate:
            continue
        alphabet = spec.functions + spec.terminals if position < HEAD_LENGTH else spec.terminals
        choices = tuple(symbol for symbol in alphabet if symbol != old)
        symbols[position] = str(rng.choice(choices))
    return "".join(symbols)


def recombine(a: str, b: str, rng: np.random.Generator, spec: SearchSpec) -> tuple[str, str]:
    cut = int(rng.integers(1, spec.gene_length))
    return a[:cut] + b[cut:], b[:cut] + a[cut:]


def quality_vector(
    gene: str,
    cases: list[Instance],
    data: Data,
    spec: SearchSpec,
    environments: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> np.ndarray:
    tree, _ = decode_gene(gene, spec)
    return np.asarray(
        [
            pack(instance, tree, spec, environments)[0] / data.optimum[instance.key]
            for instance in cases
        ],
        dtype=float,
    )


def evolve(
    cases: list[Instance],
    seed: int,
    data: Data,
    spec: SearchSpec,
    environments: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> tuple[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    population = [random_gene(rng, spec) for _ in range(spec.population_size)]
    cache: dict[str, tuple[float, np.ndarray]] = {}
    history: list[dict[str, object]] = []

    def evaluate(gene: str) -> tuple[float, np.ndarray]:
        key = phenotype_key(gene, spec)
        if key not in cache:
            qualities = quality_vector(gene, cases, data, spec, environments)
            fitness = (
                float(qualities.mean())
                + spec.q10_weight * float(np.quantile(qualities, 0.10))
                - spec.parsimony_weight * len(key)
            )
            cache[key] = (fitness, qualities)
        return cache[key]

    for generation in range(spec.generations + 1):
        evaluated = [evaluate(gene) for gene in population]
        fitness = np.asarray([entry[0] for entry in evaluated])
        order = np.argsort(-fitness)
        best_index = int(order[0])
        best_gene = population[best_index]
        best_quality = evaluated[best_index][1]
        tree, active = decode_gene(best_gene, spec)
        history.append(
            {
                "generation": generation,
                "best_fitness": float(fitness[best_index]),
                "mean_quality": float(best_quality.mean()),
                "gene": best_gene,
                "orf": active,
                "expression": to_infix(tree, spec),
                "simplification": simplification(tree, spec),
            }
        )
        if np.allclose(best_quality, 1.0) or generation == spec.generations:
            return best_gene, pd.DataFrame(history)
        next_population = [population[int(index)] for index in order[: spec.elite_count]]
        while len(next_population) < spec.population_size:
            contenders_a = rng.integers(0, len(population), size=spec.tournament_size)
            contenders_b = rng.integers(0, len(population), size=spec.tournament_size)
            parent_a = population[int(contenders_a[np.argmax(fitness[contenders_a])])]
            parent_b = population[int(contenders_b[np.argmax(fitness[contenders_b])])]
            children = (
                recombine(parent_a, parent_b, rng, spec)
                if rng.random() < spec.crossover_rate
                else (parent_a, parent_b)
            )
            for child in children:
                next_population.append(mutate_gene(child, rng, spec))
                if len(next_population) == spec.population_size:
                    break
        population = next_population
    raise RuntimeError("Evolution loop exited unexpectedly")


def evaluate_retained(
    gene: str,
    data: Data,
    spec: SearchSpec,
    environments: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> tuple[dict[str, object], str]:
    tree, active = decode_gene(gene, spec)
    family_quality: dict[str, list[float]] = {family: [] for family in FAMILIES}
    family_exact: dict[str, list[bool]] = {family: [] for family in FAMILIES}
    signature_parts: list[str] = []
    for instance in data.holdout:
        profit, weight, selected = pack(instance, tree, spec, environments)
        optimum = data.optimum[instance.key]
        assert weight <= instance.capacity and profit <= optimum
        family_quality[instance.family].append(profit / optimum)
        family_exact[instance.family].append(profit == optimum)
        signature_parts.append(
            f"{instance.family}:{instance.name}:" + ",".join(map(str, selected))
        )
    result: dict[str, object] = {
        "gene": gene,
        "orf": active,
        "expression": to_infix(tree, spec),
        "ordinary_simplification": simplification(tree, spec),
        "test_mean_quality_pct": 100
        * float(np.mean([value for values in family_quality.values() for value in values])),
        "test_exact_rate_pct": 100
        * float(np.mean([value for values in family_exact.values() for value in values])),
    }
    for family in FAMILIES:
        result[f"{family}_quality_pct"] = 100 * float(np.mean(family_quality[family]))
        result[f"{family}_exact_rate_pct"] = 100 * float(np.mean(family_exact[family]))
    signature = hashlib.sha256("|".join(signature_parts).encode()).hexdigest()
    return result, signature


def baseline_global_run_means() -> pd.DataFrame:
    evaluations = pd.read_csv(RESULTS / "gep_generalization_evaluations.csv")
    rows = evaluations[
        evaluations["regime"].eq("Global")
        & evaluations["scope"].eq("balanced-holdout")
    ]
    overall = rows.groupby("run")["quality"].mean().mul(100).rename("overall")
    family = rows.groupby(["run", "class"])["quality"].mean().mul(100).unstack()
    return pd.concat([overall, family], axis=1)


def paired_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return {"mean": mean, "sd": sd, "ci95_low": mean - half, "ci95_high": mean + half}
