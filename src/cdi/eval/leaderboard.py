"""External submissions and the public benchmark leaderboard (FR-11).

A submission is a prediction run plus one metadata file, placed at
``evals/benchmark/submissions/<slug>/``. It is validated and scored against the
verified benchmark release and its frozen calibration artifact; the leaderboard
is a deterministic rendering of the release baselines plus every scored
submission. Generation never talks to a provider or the network.

The leaderboard is published as a static site by ``.github/workflows/pages.yml``
and committed under ``evals/benchmark/leaderboard/`` so ``--check`` can prove a
submission did not leave it stale.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from cdi.conformal import ConformalError, MondrianCalibration
from cdi.eval.baseline_table import score_prediction_run
from cdi.eval.benchmark import (
    DEFAULT_RELEASE_DIR,
    BenchmarkError,
    Release,
    load_release,
)
from cdi.eval.harness import HarnessError
from cdi.eval.predictions import (
    PredictionError,
    Variant,
    load_prediction_run,
)

SUBMISSIONS_DIR = Path("evals/benchmark/submissions")
LEADERBOARD_DIR = Path("evals/benchmark/leaderboard")
SUBMISSION_METADATA = "submission.json"
LEADERBOARD_JSON = "leaderboard.json"
LEADERBOARD_MD = "leaderboard.md"
LEADERBOARD_HTML = "index.html"
REPOSITORY_URL = "https://github.com/gonzalo-cruz/clinical-doc-intelligence"

_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


class LeaderboardError(RuntimeError):
    """A submission is malformed, or the leaderboard cannot be built."""


class SubmissionMetadata(BaseModel):
    """The human-readable identity of one external submission.

    ``extra="forbid"`` catches typos in the metadata file instead of silently
    dropping a field a submitter expected to appear on the leaderboard.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=120)
    authors: tuple[str, ...] = Field(min_length=1)
    description: str = Field(min_length=1, max_length=1000)
    contact: str | None = Field(default=None, max_length=200)
    code_url: str | None = Field(default=None, max_length=500)
    paper_url: str | None = Field(default=None, max_length=500)
    license: str | None = Field(default=None, max_length=100)

    @field_validator("authors")
    @classmethod
    def _check_authors(cls, authors: tuple[str, ...]) -> tuple[str, ...]:
        """Reject blank author names."""
        if any(not author.strip() for author in authors):
            raise ValueError("authors must not be blank")
        return authors


def _read_json(path: Path, label: str) -> Any:
    """Read JSON from ``path`` or raise a leaderboard error naming it."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LeaderboardError(f"{label} not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise LeaderboardError(f"{path} is not UTF-8 text: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LeaderboardError(f"{path} is not valid JSON: {exc}") from exc


def load_submission_metadata(submission_dir: Path) -> SubmissionMetadata:
    """Load and validate one submission's ``submission.json``.

    Args:
        submission_dir: Directory holding the metadata and prediction run.

    Returns:
        The validated metadata.

    Raises:
        LeaderboardError: If the file is missing, malformed or violates the
            schema.
    """
    path = submission_dir / SUBMISSION_METADATA
    payload = _read_json(path, "submission metadata")
    try:
        return SubmissionMetadata.model_validate(payload)
    except ValidationError as exc:
        raise LeaderboardError(
            f"{path} is not valid submission metadata: {exc}"
        ) from exc


def _score_submission_with_release(
    submission_dir: Path,
    release: Release,
) -> dict[str, Any]:
    """Score one validated submission directory against a loaded release."""
    metadata = load_submission_metadata(submission_dir)
    try:
        run = load_prediction_run(submission_dir)
    except PredictionError as exc:
        raise LeaderboardError(f"{submission_dir}: {exc}") from exc

    if run.split.value != release.manifest.split:
        raise LeaderboardError(
            f"{submission_dir} targets split {run.split.value!r}, "
            f"release expects {release.manifest.split!r}"
        )
    if set(run.variants) != {Variant.CLEAN, Variant.DEGRADED}:
        raise LeaderboardError(
            f"{submission_dir} must provide both clean and degraded variants, "
            f"got {[variant.value for variant in run.variants]}"
        )

    try:
        calibration: MondrianCalibration = release.calibration()
        scored = score_prediction_run(
            release.split_dir,
            submission_dir,
            calibration_artifact=calibration,
            alpha=release.manifest.alpha,
            resamples=release.manifest.resamples,
            seed=release.manifest.seed,
            name=metadata.name,
            adds=metadata.description,
        )
    except (
        BenchmarkError,
        ConformalError,
        HarnessError,
        PredictionError,
        ValueError,
    ) as exc:
        raise LeaderboardError(f"{submission_dir}: {exc}") from exc

    return {
        "id": submission_dir.name,
        "kind": "submission",
        "name": metadata.name,
        "authors": list(metadata.authors),
        "description": metadata.description,
        "contact": metadata.contact,
        "code_url": metadata.code_url,
        "paper_url": metadata.paper_url,
        "license": metadata.license,
        "run_id": scored["run_id"],
        "predictor": scored["predictor"],
        "review_policy": scored["review_policy"],
        "missing": dict(scored["missing"]),
        "variants": scored["variants"],
    }


def score_submission(
    submission_dir: Path,
    release_root: Path = DEFAULT_RELEASE_DIR,
) -> dict[str, Any]:
    """Validate and score one submission against a benchmark release.

    Args:
        submission_dir: Directory containing ``submission.json`` and the
            prediction-run files (``manifest.json``, ``clean/``, ``degraded/``).
        release_root: Verified benchmark release directory.

    Returns:
        The release configuration and the scored leaderboard entry.

    Raises:
        LeaderboardError: If the release or submission cannot be verified or
            scored.
    """
    try:
        release = load_release(release_root)
    except BenchmarkError as exc:
        raise LeaderboardError(f"{release_root}: {exc}") from exc
    entry = _score_submission_with_release(submission_dir, release)
    manifest = release.manifest
    return {
        "benchmark": manifest.benchmark,
        "split": manifest.split,
        "documents": manifest.documents,
        "alpha": manifest.alpha,
        "confidence": manifest.confidence,
        "resamples": manifest.resamples,
        "seed": manifest.seed,
        "entry": entry,
    }


def _baseline_entry(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one row of the published baseline table into an entry."""
    return {
        "id": f"baseline-{str(row['name']).lower()}",
        "kind": "baseline",
        "name": row["name"],
        "adds": row["adds"],
        "run_id": row.get("run_id"),
        "predictor": row["predictor"],
        "review_policy": bool(row["review_policy"]),
        "missing": dict(row["missing"]),
        "variants": row["variants"],
    }


def _rank_key(entry: Mapping[str, Any]) -> tuple[float, float, float, str]:
    """Order entries by degraded critical miss, coverage, workload, then id."""
    degraded = entry["variants"].get("degraded", {})

    def estimate(metric: str, default: float) -> float:
        cell = degraded.get(metric)
        return default if cell is None else float(cell["estimate"])

    return (
        estimate("critical_miss", math.inf),
        -estimate("coverage", -math.inf),
        estimate("review_volume", math.inf),
        str(entry["id"]),
    )


def _format_percent_ci(cell: Mapping[str, Any] | None, *, missing: str = "—") -> str:
    """Format one estimate with its 95% interval."""
    if cell is None:
        return missing
    return (
        f"{cell['estimate'] * 100:.1f}% "
        f"({cell['ci_low'] * 100:.1f}–{cell['ci_high'] * 100:.1f})"
    )


def _macro_cell(entry: Mapping[str, Any], variant: str) -> Mapping[str, Any] | None:
    """Return a variant's macro F1 cell, filling B3's reference from B2."""
    cell = entry["variants"].get(variant, {}).get("macro_f1")
    if cell is not None:
        return cell
    return None


def _missing_label(entry: Mapping[str, Any]) -> str:
    """Return clean/degraded missing-document counts for a table cell."""
    missing = entry.get("missing", {})
    return f"{missing.get('clean', 0)} / {missing.get('degraded', 0)}"


def _safe_url(url: str | None) -> str | None:
    """Allow only http(s) links from untrusted submission metadata."""
    if url is None:
        return None
    if url.startswith("http://") or url.startswith("https://"):
        return url
    return None


def render_markdown(leaderboard: Mapping[str, Any]) -> str:
    """Render the leaderboard as deterministic Markdown."""
    lines = [
        f"# Leaderboard — Benchmark {leaderboard['benchmark']} ({leaderboard['split']})",
        "",
        f"- Documents: {leaderboard['documents']} clean/degraded pairs",
        f"- Frozen policy: Mondrian CRC, alpha {leaderboard['alpha']:.2f}",
        f"- Intervals: {leaderboard['confidence'] * 100:.0f}% "
        f"document bootstrap, {leaderboard['resamples']} resamples, "
        f"seed {leaderboard['seed']}",
        "- Ranking: degraded critical miss (lower is better), then degraded"
        " field coverage (higher), then review volume (lower), then id.",
        "",
        "| Rank | Entry | Kind | Predictor | Degraded macro F1 |"
        " Degraded coverage | Degraded critical miss | Degraded review |"
        " Clean macro F1 | Missing C/D |",
        "|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in leaderboard["entries"]:
        degraded = entry["variants"]["degraded"]
        macro_missing = (
            "= B2" if entry["kind"] == "baseline" and entry["name"] == "B3" else "—"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(entry["rank"]),
                    str(entry["name"]).replace("|", "\\|"),
                    str(entry["kind"]),
                    str(entry["predictor"]).replace("|", "\\|"),
                    _format_percent_ci(
                        _macro_cell(entry, "degraded"), missing=macro_missing
                    ),
                    _format_percent_ci(degraded.get("coverage")),
                    _format_percent_ci(degraded.get("critical_miss")),
                    _format_percent_ci(degraded.get("review_volume")),
                    _format_percent_ci(
                        _macro_cell(entry, "clean"), missing=macro_missing
                    ),
                    _missing_label(entry),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Scoring contract and submission instructions:"
            " [`EVALUATOR.md`](../EVALUATOR.md). Full precision and intervals:"
            " [`leaderboard.json`](leaderboard.json).",
        ]
    )
    return "\n".join(lines) + "\n"


def _html_cell(cell: Mapping[str, Any] | None, *, missing: str = "—") -> str:
    """Render one HTML table metric cell with its interval."""
    if cell is None:
        return html.escape(missing)
    return (
        f"{cell['estimate'] * 100:.1f}%"
        f'<span class="ci">{cell["ci_low"] * 100:.1f}–{cell["ci_high"] * 100:.1f}</span>'
    )


def render_html(leaderboard: Mapping[str, Any]) -> str:
    """Render the leaderboard as a self-contained static HTML page."""
    rows: list[str] = []
    for entry in leaderboard["entries"]:
        degraded = entry["variants"]["degraded"]
        missing = (
            "= B2" if entry["kind"] == "baseline" and entry["name"] == "B3" else "—"
        )
        name = html.escape(str(entry["name"]))
        if entry["kind"] == "submission":
            details: list[str] = []
            authors = entry.get("authors") or []
            if authors:
                details.append(
                    html.escape(", ".join(str(author) for author in authors))
                )
            for key in ("code_url", "paper_url"):
                url = _safe_url(entry.get(key))
                if url is not None:
                    label = key.replace("_", " ")
                    details.append(
                        f'<a href="{html.escape(url, quote=True)}">'
                        f"{html.escape(label)}</a>"
                    )
            if details:
                name += '<span class="meta">' + " · ".join(details) + "</span>"
        elif entry.get("adds"):
            name += f'<span class="meta">{html.escape(str(entry["adds"]))}</span>'
        rows.append(
            "<tr>"
            f'<td class="rank">{entry["rank"]}</td>'
            f'<td class="name">{name}</td>'
            f"<td>{html.escape(str(entry['kind']))}</td>"
            f"<td>{html.escape(str(entry['predictor']))}</td>"
            f'<td class="num">{_html_cell(_macro_cell(entry, "degraded"), missing=missing)}</td>'
            f'<td class="num">{_html_cell(degraded.get("coverage"))}</td>'
            f'<td class="num">{_html_cell(degraded.get("critical_miss"))}</td>'
            f'<td class="num">{_html_cell(degraded.get("review_volume"))}</td>'
            f'<td class="num">{_html_cell(_macro_cell(entry, "clean"), missing=missing)}</td>'
            f'<td class="num">{html.escape(_missing_label(entry))}</td>'
            "</tr>"
        )

    repo = html.escape(REPOSITORY_URL, quote=True)
    benchmark = html.escape(str(leaderboard["benchmark"]))
    split = html.escape(str(leaderboard["split"]))
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f"  <title>CDI Benchmark {benchmark} — Leaderboard</title>\n"
        "  <style>\n"
        "    :root { color-scheme: light dark; --fg: #161616; --bg: #faf9f6;"
        " --muted: #666; --line: #d8d5ce; --accent: #b42318; }\n"
        "    @media (prefers-color-scheme: dark) { :root { --fg: #ecebe6;"
        " --bg: #151515; --muted: #a5a39c; --line: #34332f; --accent: #ff7b6b; } }\n"
        "    body { margin: 0; padding: 2rem; background: var(--bg); color: var(--fg);"
        " font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }\n"
        "    main { max-width: 1280px; margin: 0 auto; }\n"
        "    h1 { font: 700 clamp(1.6rem, 3vw, 2.4rem)/1.1 ui-serif, Georgia, serif;"
        " margin: 0 0 .4rem; }\n"
        "    p.lead { color: var(--muted); max-width: 80ch; }\n"
        "    a { color: var(--accent); }\n"
        "    .wrap { overflow-x: auto; border-top: 2px solid var(--fg);"
        " border-bottom: 1px solid var(--line); }\n"
        "    table { width: 100%; border-collapse: collapse; font-variant-numeric:"
        " tabular-nums; }\n"
        "    th, td { padding: .55rem .6rem; border-bottom: 1px solid var(--line);"
        " text-align: left; vertical-align: top; }\n"
        "    th { font-size: .72rem; text-transform: uppercase; letter-spacing: .06em;"
        " color: var(--muted); white-space: nowrap; }\n"
        "    td.num, th.num { text-align: right; white-space: nowrap; }\n"
        "    td.rank { color: var(--muted); width: 3rem; }\n"
        "    td.name { font-weight: 600; }\n"
        "    .meta { display: block; color: var(--muted); font-size: .78rem;"
        " font-weight: 400; }\n"
        "    .ci { display: block; color: var(--muted); font-size: .72rem; }\n"
        "    footer { margin-top: 1.5rem; color: var(--muted); font-size: .82rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        f"  <h1>Clinical Document Intelligence Benchmark {benchmark} — Leaderboard</h1>\n"
        f'  <p class="lead">Dev split ({split}, {leaderboard["documents"]} clean/degraded '
        f"document pairs). Submissions are scored against the frozen release and "
        f"Mondrian CRC policy at alpha {leaderboard['alpha']:.2f}; intervals are "
        f"{leaderboard['confidence'] * 100:.0f}% document-bootstrap "
        f"({leaderboard['resamples']} resamples, seed {leaderboard['seed']}). "
        "Ranking uses degraded critical miss, then coverage, then review volume. "
        "Review is modelled as a perfect reviewer.</p>\n"
        '  <div class="wrap">\n'
        "  <table>\n"
        "    <thead><tr>"
        '<th class="rank">#</th><th>Entry</th><th>Kind</th><th>Predictor</th>'
        '<th class="num">Degraded macro F1</th>'
        '<th class="num">Degraded coverage</th>'
        '<th class="num">Degraded critical miss</th>'
        '<th class="num">Degraded review</th>'
        '<th class="num">Clean macro F1</th>'
        '<th class="num">Missing C/D</th>'
        "</tr></thead>\n"
        "    <tbody>\n" + "\n".join(f"      {row}" for row in rows) + "\n    </tbody>\n"
        "  </table>\n"
        "  </div>\n"
        "  <footer>\n"
        f'    <p><a href="{repo}">Repository</a> · '
        f'<a href="{repo}/blob/main/evals/benchmark/EVALUATOR.md">Evaluator docs</a> · '
        f'<a href="{repo}/blob/main/evals/benchmark/DATASET_CARD.md">Dataset card</a> · '
        f'<a href="{repo}/blob/main/evals/benchmark/submissions/README.md">Submit a system</a></p>\n'
        "  </footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def _render_files(payload: Mapping[str, Any]) -> dict[str, str]:
    """Return the three generated leaderboard artifacts by file name."""
    return {
        LEADERBOARD_JSON: json.dumps(payload, indent=2, sort_keys=True) + "\n",
        LEADERBOARD_MD: render_markdown(payload),
        LEADERBOARD_HTML: render_html(payload),
    }


def build_leaderboard(
    release_root: Path = DEFAULT_RELEASE_DIR,
    submissions_root: Path = SUBMISSIONS_DIR,
    out_dir: Path = LEADERBOARD_DIR,
    *,
    check: bool = False,
) -> dict[str, Any]:
    """Build (or verify) the leaderboard from one release and its submissions.

    Args:
        release_root: Verified benchmark release directory.
        submissions_root: Directory whose child directories are submissions.
        out_dir: Destination for ``leaderboard.json``, ``leaderboard.md`` and
            ``index.html``.
        check: Compare against existing files instead of writing them.

    Returns:
        The leaderboard payload that was rendered.

    Raises:
        LeaderboardError: If the release is invalid, a submission fails
            validation/scoring, or ``check`` finds a missing or stale file.
    """
    try:
        release = load_release(release_root)
    except BenchmarkError as exc:
        raise LeaderboardError(f"{release_root}: {exc}") from exc
    manifest = release.manifest
    table = _read_json(release.table_path, "published benchmark table")
    if not isinstance(table, dict) or not isinstance(table.get("rows"), list):
        raise LeaderboardError(f"{release.table_path} does not hold a table")
    if table.get("documents") != manifest.documents:
        raise LeaderboardError(
            f"{release.table_path} scores {table.get('documents')} documents, "
            f"release promises {manifest.documents}"
        )

    entries = [_baseline_entry(row) for row in table["rows"]]
    if submissions_root.exists():
        if not submissions_root.is_dir():
            raise LeaderboardError(f"{submissions_root} is not a directory")
        for child in sorted(submissions_root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if not _SLUG_PATTERN.fullmatch(child.name):
                raise LeaderboardError(
                    f"{child.name!r} is not a valid submission slug "
                    "(lowercase letters, digits and hyphens)"
                )
            if not (child / SUBMISSION_METADATA).is_file():
                raise LeaderboardError(
                    f"{child} is not a submission: missing {SUBMISSION_METADATA}"
                )
            entries.append(_score_submission_with_release(child, release))

    entries.sort(key=_rank_key)
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank

    payload: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": manifest.benchmark,
        "split": manifest.split,
        "documents": manifest.documents,
        "alpha": manifest.alpha,
        "confidence": manifest.confidence,
        "resamples": manifest.resamples,
        "seed": manifest.seed,
        "entries": entries,
    }
    rendered = _render_files(payload)

    if check:
        for name, content in rendered.items():
            path = out_dir / name
            if not path.is_file():
                raise LeaderboardError(
                    f"leaderboard file is missing: {path}; "
                    "run `uv run eval leaderboard`"
                )
            if path.read_text(encoding="utf-8") != content:
                raise LeaderboardError(
                    f"leaderboard is stale: {path}; "
                    "run `uv run eval leaderboard` and commit the result"
                )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, content in rendered.items():
            (out_dir / name).write_text(content, encoding="utf-8")
    return payload
