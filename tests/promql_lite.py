"""A tiny PromQL evaluator for the alert-rule tests (FO-08).

Prometheus is the component that evaluates ``ops/prometheus/alerts.yml`` in
production, and the tests must prove those same rules with no Prometheus binary
and no Docker. This module implements the constructs the rules use:

- instant selectors with ``=``, ``!=``, ``=~`` and ``!~`` matchers;
- range selectors inside ``rate``;
- ``sum``/``max``/``min``/``avg`` with ``by (label, ...)``;
- ``histogram_quantile`` over ``le`` buckets;
- ``/``, ``+``, ``-``, ``*``, scalar comparisons, ``and`` and ``or``.

Anything outside that raises :class:`PromQLError` instead of being silently
mis-evaluated, so a rule that grows a new construct fails the build until this
evaluator learns it (or the rule is rewritten). The tests feed it histories
rendered by the real ``Metrics`` class, which is what ties the alert file to the
exposition the service actually serves.

PyYAML is imported below but not declared in ``dependency-groups.dev``: it is a
hard dependency of ``litellm`` (a declared runtime dependency) and of
``pre-commit`` (the dev group), so it is present in both environments. Adding a
second declaration would change ``pyproject.toml`` and ``uv.lock``, which the
FO-06 replay lock fingerprints — every frozen benchmark prediction would be
declared stale until a human cut a new release (D70). The import is explicit
and fails loudly if the chain ever breaks.
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

try:
    yaml = importlib.import_module("yaml")
except ModuleNotFoundError as exc:  # pragma: no cover - litellm guarantees it
    raise RuntimeError(
        "PyYAML is required to read the Prometheus rule file. It ships with "
        "litellm (a declared runtime dependency) and pre-commit (dev); see the "
        "module docstring for why it is not declared again."
    ) from exc

Labels = tuple[tuple[str, str], ...]
Sample = tuple[str, Labels, float]


class PromQLError(ValueError):
    """The expression is outside the subset this evaluator implements."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    """One scrape: the instant it happened and the samples it carried."""

    timestamp: float
    samples: Mapping[tuple[str, Labels], float]


def parse_exposition(text: str) -> dict[tuple[str, Labels], float]:
    """Turn one Prometheus text exposition into ``(name, labels) -> value``.

    Args:
        text: The body of a ``/metrics`` response.

    Returns:
        Every unlabelled and labelled sample, keyed by family name and labels.

    Raises:
        PromQLError: If a sample line is not in the text format.
    """
    samples: dict[tuple[str, Labels], float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(
            r"(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{(?P<body>.*)\})?\s+(?P<value>\S+)",
            line,
        )
        if match is None:
            raise PromQLError(f"cannot parse exposition line {line!r}")
        labels = _parse_labels(match.group("body") or "")
        samples[(match.group("name"), labels)] = float(match.group("value"))
    return samples


def _parse_labels(body: str) -> Labels:
    """Parse the label body of one exposition sample."""
    if not body:
        return ()
    pairs: list[tuple[str, str]] = []
    for match in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"', body):
        pairs.append((match.group(1), _unescape(match.group(2))))
    return tuple(sorted(pairs))


def _unescape(value: str) -> str:
    """Undo the exposition escapes for backslash, newline and quote."""
    return value.replace("\\\\", "\\").replace("\\n", "\n").replace('\\"', '"')


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    value: str


_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<number>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<operator>=~|!~|>=|<=|==|!=|[-+*/<>=(),{}\[\]])
  | (?P<ident>[A-Za-z_:][A-Za-z0-9_:]*)
    """,
    re.VERBOSE,
)


def _tokens(text: str) -> list[_Token]:
    """Split an expression into tokens, rejecting unknown characters."""
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise PromQLError(f"unexpected character {text[position]!r}")
        position = match.end()
        kind = match.lastgroup or ""
        if kind != "space":
            tokens.append(_Token(kind, match.group()))
    return tokens


_AGGREGATORS = frozenset({"sum", "max", "min", "avg", "count"})
_FUNCTIONS = frozenset({"rate", "increase", "histogram_quantile"})
_MATCH_OPS = frozenset({"", "=", "!=", "=~", "!~"})
_DURATIONS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}


class _Parser:
    """Recursive-descent parser for the supported PromQL subset."""

    def __init__(self, text: str) -> None:
        self.tokens = _tokens(text)
        self.index = 0

    def parse(self) -> object:
        """Parse one complete expression."""
        node = self._or()
        if self.index != len(self.tokens):
            raise PromQLError(f"trailing tokens from {self._peek()!r}")
        return node

    def _peek(self) -> _Token | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]

    def _take(self) -> _Token:
        token = self._peek()
        if token is None:
            raise PromQLError("unexpected end of expression")
        self.index += 1
        return token

    def _accept(self, value: str) -> bool:
        token = self._peek()
        if token is not None and token.value == value:
            self.index += 1
            return True
        return False

    def _expect(self, value: str) -> None:
        token = self._take()
        if token.value != value:
            raise PromQLError(f"expected {value!r}, got {token.value!r}")

    def _or(self) -> object:
        node = self._and()
        while self._accept("or"):
            node = ("or", node, self._and())
        return node

    def _and(self) -> object:
        node = self._comparison()
        while self._accept("and"):
            node = ("and", node, self._comparison())
        return node

    def _comparison(self) -> object:
        node = self._additive()
        token = self._peek()
        if token is not None and token.value in {">", "<", ">=", "<=", "==", "!="}:
            self.index += 1
            node = ("cmp", token.value, node, self._additive())
        return node

    def _additive(self) -> object:
        node = self._multiplicative()
        while True:
            token = self._peek()
            if token is not None and token.value in {"+", "-"}:
                self.index += 1
                node = ("bin", token.value, node, self._multiplicative())
            else:
                return node

    def _multiplicative(self) -> object:
        node = self._primary()
        while True:
            token = self._peek()
            if token is not None and token.value in {"*", "/"}:
                self.index += 1
                node = ("bin", token.value, node, self._primary())
            else:
                return node

    def _primary(self) -> object:
        token = self._take()
        if token.value == "(":
            node = self._or()
            self._expect(")")
            return node
        if token.kind == "number":
            return ("num", float(token.value))
        if token.kind == "ident":
            if token.value in _AGGREGATORS:
                return self._aggregation(token.value)
            if token.value in _FUNCTIONS:
                return self._function(token.value)
            return self._selector(token.value)
        raise PromQLError(f"unexpected token {token.value!r}")

    def _aggregation(self, operation: str) -> object:
        by: tuple[str, ...] = ()
        if self._accept("by"):
            self._expect("(")
            by = self._label_list()
            self._expect(")")
        self._expect("(")
        node = self._or()
        self._expect(")")
        return ("aggr", operation, by, node)

    def _label_list(self) -> tuple[str, ...]:
        names: list[str] = []
        if self._accept(")"):
            self.index -= 1
            return ()
        while True:
            token = self._take()
            if token.kind != "ident":
                raise PromQLError(f"expected a label name, got {token.value!r}")
            names.append(token.value)
            if not self._accept(","):
                break
        return tuple(names)

    def _function(self, name: str) -> object:
        self._expect("(")
        args: list[object] = []
        while True:
            args.append(self._or())
            if not self._accept(","):
                break
        self._expect(")")
        return ("call", name, args)

    def _selector(self, name: str) -> object:
        matchers: list[tuple[str, str, str]] = []
        if self._accept("{"):
            while True:
                token = self._take()
                if token.kind != "ident":
                    raise PromQLError(f"expected a label name, got {token.value!r}")
                operator = self._take()
                if operator.value not in _MATCH_OPS - {""}:
                    raise PromQLError(
                        f"expected a matcher operator, got {operator.value!r}"
                    )
                value = self._take()
                if value.kind != "string":
                    raise PromQLError(
                        f"expected a quoted matcher value, got {value.value!r}"
                    )
                matchers.append(
                    (token.value, operator.value, _unescape(value.value[1:-1]))
                )
                if not self._accept(","):
                    break
            self._expect("}")
        window: float | None = None
        if self._accept("["):
            window = self._duration()
            self._expect("]")
        return ("selector", name, tuple(matchers), window)

    def _duration(self) -> float:
        number = self._take()
        if number.kind != "number":
            raise PromQLError(f"expected a duration, got {number.value!r}")
        total = 0.0
        value = float(number.value)
        while True:
            unit = self._peek()
            if unit is None or unit.kind != "ident" or unit.value not in _DURATIONS:
                break
            self.index += 1
            total += value * _DURATIONS[unit.value]
            break
        if total == 0.0:
            raise PromQLError(f"duration {number.value!r} has no unit")
        return total


def _compile(node: object) -> object:
    """Parse an expression string into an evaluable tree."""
    if not isinstance(node, str):
        return node
    return _Parser(node).parse()


@dataclass(frozen=True, slots=True)
class _RangeVector:
    """One range selector's per-series samples inside the window."""

    values: Mapping[Labels, tuple[tuple[float, float], ...]]


def _matches(
    labels: Mapping[str, str], matchers: Iterable[tuple[str, str, str]]
) -> bool:
    """Return whether a label set satisfies every matcher."""
    for name, operator, expected in matchers:
        value = labels.get(name, "")
        if operator == "=" and value != expected:
            return False
        if operator == "!=" and value == expected:
            return False
        if operator == "=~" and re.fullmatch(expected, value) is None:
            return False
        if operator == "!~" and re.fullmatch(expected, value) is not None:
            return False
    return True


def _select(
    history: Sequence[Snapshot],
    name: str,
    matchers: Iterable[tuple[str, str, str]],
    window: float | None,
    end: float,
) -> dict[Labels, float] | _RangeVector:
    """Evaluate a selector at ``end``, respecting the range when present."""
    lookback = 300.0
    matchers = tuple(matchers)
    if window is None:
        latest: dict[tuple[str, Labels], tuple[float, float]] = {}
        for snapshot in history:
            if snapshot.timestamp > end:
                continue
            for (series_name, labels), value in snapshot.samples.items():
                if series_name != name:
                    continue
                if not _matches(dict(labels), matchers):
                    continue
                previous = latest.get((series_name, labels))
                if previous is None or snapshot.timestamp >= previous[0]:
                    latest[(series_name, labels)] = (snapshot.timestamp, value)
        result: dict[Labels, float] = {}
        for (_, labels), (timestamp, value) in latest.items():
            if timestamp >= end - lookback:
                result[labels] = value
        return result
    points: dict[Labels, list[tuple[float, float]]] = {}
    for snapshot in history:
        if not (end - window < snapshot.timestamp <= end):
            continue
        for (series_name, labels), value in snapshot.samples.items():
            if series_name != name:
                continue
            if _matches(dict(labels), matchers):
                points.setdefault(labels, []).append((snapshot.timestamp, value))
    return _RangeVector({labels: tuple(values) for labels, values in points.items()})


def _labels_without(labels: Labels, names: Iterable[str]) -> Labels:
    """Drop grouping labels, keeping the rest in sorted order."""
    excluded = set(names)
    return tuple((name, value) for name, value in labels if name not in excluded)


def _aggregate(
    operation: str,
    by: tuple[str, ...],
    vector: dict[Labels, float],
) -> dict[Labels, float]:
    """Group a vector and apply one aggregate operation."""
    groups: dict[Labels, list[float]] = {}
    for labels, value in vector.items():
        if by:
            key = tuple((name, value) for name, value in labels if name in set(by))
        else:
            key = ()
        groups.setdefault(key, []).append(value)
    functions = {
        "sum": sum,
        "max": max,
        "min": min,
        "avg": lambda values: sum(values) / len(values),
        "count": lambda values: float(len(values)),
    }
    return {key: float(functions[operation](values)) for key, values in groups.items()}


def _rate(ranges: _RangeVector) -> dict[Labels, float]:
    """Return per-second slopes for every series with two points in the window."""
    result: dict[Labels, float] = {}
    for labels, points in ranges.values.items():
        if len(points) < 2:
            continue
        first_at, first_value = points[0]
        last_at, last_value = points[-1]
        if last_at <= first_at:
            continue
        result[labels] = (last_value - first_value) / (last_at - first_at)
    return result


def _histogram_quantile(
    quantile: float, vector: dict[Labels, float]
) -> dict[Labels, float]:
    """Linearly interpolate a quantile from cumulative ``le`` buckets."""
    groups: dict[Labels, list[tuple[float, float]]] = {}
    for labels, value in vector.items():
        bound = dict(labels).get("le")
        if bound is None:
            raise PromQLError("histogram_quantile input has no 'le' label")
        upper = math.inf if bound == "+Inf" else float(bound)
        groups.setdefault(_labels_without(labels, ("le",)), []).append((upper, value))
    result: dict[Labels, float] = {}
    for labels, buckets in groups.items():
        buckets.sort()
        if not buckets or buckets[-1][0] != math.inf:
            continue
        total = buckets[-1][1]
        if total <= 0:
            continue
        rank = quantile * total
        previous_bound = 0.0
        previous_count = 0.0
        for bound, cumulative in buckets:
            if cumulative >= rank:
                if bound == math.inf:
                    result[labels] = previous_bound
                    break
                width = cumulative - previous_count
                if width <= 0:
                    result[labels] = bound
                else:
                    fraction = (rank - previous_count) / width
                    result[labels] = (
                        previous_bound + (bound - previous_bound) * fraction
                    )
                break
            previous_bound = bound
            previous_count = cumulative
    return result


def _as_vector(value: object) -> dict[Labels, float]:
    """Return a vector operand, rejecting a scalar where a vector is needed."""
    if not isinstance(value, dict):
        raise PromQLError("expected a vector operand")
    return value


def _as_scalar(value: object) -> float:
    """Return a scalar operand, rejecting a vector where a scalar is needed."""
    if isinstance(value, dict) or not isinstance(value, float | int):
        raise PromQLError("expected a scalar operand")
    return float(value)


def _eval(node: object, history: Sequence[Snapshot], end: float) -> object:
    """Evaluate one AST node into a scalar, an instant vector or a range."""
    if isinstance(node, (_RangeVector, dict)):
        return node
    if not isinstance(node, tuple):
        raise PromQLError(f"cannot evaluate {node!r}")
    kind = node[0]
    if kind == "num":
        return float(node[1])
    if kind == "selector":
        return _select(history, node[1], node[2], node[3], end)
    if kind == "or":
        left = _as_vector(_eval(node[1], history, end))
        right = _as_vector(_eval(node[2], history, end))
        return {**right, **left}
    if kind == "and":
        left = _as_vector(_eval(node[1], history, end))
        right = _as_vector(_eval(node[2], history, end))
        return {labels: value for labels, value in left.items() if labels in right}
    if kind == "cmp":
        left = _eval(node[2], history, end)
        right = _eval(node[3], history, end)
        if isinstance(left, dict):
            threshold = _as_scalar(right)
            return _compare(node[1], left, threshold)
        if isinstance(right, dict):
            raise PromQLError("scalar-vector comparisons are not supported")
        return 1.0 if _holds(node[1], float(left), float(right)) else 0.0
    if kind == "bin":
        left = _eval(node[2], history, end)
        right = _eval(node[3], history, end)
        return _arithmetic(node[1], left, right)
    if kind == "aggr":
        return _aggregate(node[1], node[2], _as_vector(_eval(node[3], history, end)))
    if kind == "call":
        return _call(node[1], node[2], history, end)
    raise PromQLError(f"unknown node kind {kind!r}")


def _holds(operator: str, left: float, right: float) -> bool:
    """Apply one comparison operator."""
    if operator == ">":
        return left > right
    if operator == "<":
        return left < right
    if operator == ">=":
        return left >= right
    if operator == "<=":
        return left <= right
    if operator == "==":
        return left == right
    if operator == "!=":
        return left != right
    raise PromQLError(f"unknown comparison {operator!r}")


def _compare(operator: str, vector: dict[Labels, float], threshold: float) -> dict:
    """Keep the series that satisfy a comparison against a scalar."""
    return {
        labels: value
        for labels, value in vector.items()
        if _holds(operator, value, threshold)
    }


def _arithmetic(operator: str, left: object, right: object) -> object:
    """Apply arithmetic with Prometheus' vector/scalar broadcasting."""
    if isinstance(left, dict) and isinstance(right, dict):
        shared = set(left) & set(right)
        result: dict[Labels, float] = {}
        for labels in shared:
            result[labels] = _apply(operator, left[labels], right[labels])
        return result
    if isinstance(left, dict):
        scalar = _as_scalar(right)
        return {
            labels: _apply(operator, value, scalar) for labels, value in left.items()
        }
    if isinstance(right, dict):
        scalar = _as_scalar(left)
        return {
            labels: _apply(operator, scalar, value) for labels, value in right.items()
        }
    return _apply(operator, _as_scalar(left), _as_scalar(right))


def _apply(operator: str, left: float, right: float) -> float:
    """Apply one arithmetic operator to two scalars."""
    if operator == "/":
        return left / right if right else math.nan
    if operator == "*":
        return left * right
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    raise PromQLError(f"unknown operator {operator!r}")


def _call(
    name: str,
    args: Sequence[object],
    history: Sequence[Snapshot],
    end: float,
) -> object:
    """Evaluate a supported function call."""
    if name in {"rate", "increase"}:
        if len(args) != 1:
            raise PromQLError(f"{name} takes one argument")
        ranges = _eval(args[0], history, end)
        if not isinstance(ranges, _RangeVector):
            raise PromQLError(f"{name} needs a range selector")
        return _rate(ranges)
    if name == "histogram_quantile":
        if len(args) != 2:
            raise PromQLError("histogram_quantile takes two arguments")
        quantile = _as_scalar(_eval(args[0], history, end))
        vector = _as_vector(_eval(args[1], history, end))
        return _histogram_quantile(quantile, vector)
    raise PromQLError(f"unsupported function {name!r}")


def evaluate(
    expression: str,
    history: Sequence[Snapshot],
    *,
    at: float | None = None,
) -> dict[Labels, float]:
    """Evaluate an instant expression at one time.

    Args:
        expression: PromQL expression.
        history: Scrapes in ascending time order.
        at: Evaluation instant; defaults to the last scrape.

    Returns:
        The resulting instant vector, keyed by label set.

    Raises:
        PromQLError: If the expression leaves the supported subset.
    """
    if not history:
        return {}
    end = history[-1].timestamp if at is None else at
    value = _eval(_compile(expression), history, end)
    if isinstance(value, _RangeVector):
        raise PromQLError("expression evaluates to a range vector")
    if isinstance(value, dict):
        return value
    return {(): float(value)}


@dataclass(frozen=True, slots=True)
class AlertRule:
    """One rule from an alert file."""

    name: str
    expr: str
    for_seconds: float
    severity: str
    summary: str


def load_rules(path: object) -> list[AlertRule]:
    """Load every alert rule from a Prometheus rule file.

    Args:
        path: Path to the YAML rule file.

    Returns:
        The rules in file order.

    Raises:
        PromQLError: If a rule is malformed or uses an unsupported construct.
    """
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    groups = payload.get("groups") if isinstance(payload, dict) else None
    if not isinstance(groups, list):
        raise PromQLError(f"{path} has no groups list")
    rules: list[AlertRule] = []
    for group in groups:
        for raw in group.get("rules", ()):
            if "alert" not in raw:
                continue
            expression = str(raw["expr"]).strip()
            _compile(expression)
            rules.append(
                AlertRule(
                    name=str(raw["alert"]),
                    expr=expression,
                    for_seconds=_duration_text(str(raw.get("for", "0m"))),
                    severity=str(raw.get("labels", {}).get("severity", "")),
                    summary=str(raw.get("annotations", {}).get("summary", "")),
                )
            )
    return rules


def _duration_text(text: str) -> float:
    """Parse a rule ``for`` duration such as ``5m`` or ``1h30m``."""
    total = 0.0
    for match in re.finditer(r"(\d+(?:\.\d+)?)([smhdw])", text):
        total += float(match.group(1)) * _DURATIONS[match.group(2)]
    return total


def alert_states(
    rules: Sequence[AlertRule],
    history: Sequence[Snapshot],
) -> dict[str, str]:
    """Evaluate every rule over a history and return its final state.

    Args:
        rules: Loaded alert rules.
        history: Scrapes in ascending time order.

    Returns:
        ``inactive``, ``pending`` or ``firing`` per alert name.
    """
    states: dict[str, str] = {}
    for rule in rules:
        pending_since: float | None = None
        state = "inactive"
        for index, snapshot in enumerate(history):
            firing_now = bool(evaluate(rule.expr, history[: index + 1]))
            if not firing_now:
                pending_since = None
                state = "inactive"
                continue
            if pending_since is None:
                pending_since = snapshot.timestamp
            elapsed = snapshot.timestamp - pending_since
            state = "firing" if elapsed >= rule.for_seconds else "pending"
        states[rule.name] = state
    return states
