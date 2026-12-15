"""Tests for submissions and the public leaderboard (FR-11)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cdi.eval import leaderboard
from cdi.eval.cli import build_parser, main

_ROOT = Path(__file__).resolve().parents[1]
_V01 = _ROOT / "evals" / "benchmark" / "v0.1"
_V1 = _ROOT / "evals" / "benchmark" / "v1.0"


def _make_submission(tmp_path: Path, *, name: str = "Example system") -> Path:
    """Copy the frozen v0.1 B2 run and add valid submission metadata."""
    submission = tmp_path / "submissions" / "example-system"
    shutil.copytree(_V01 / "runs" / "b2", submission)
    (submission / leaderboard.SUBMISSION_METADATA).write_text(
        json.dumps(
            {
                "name": name,
                "authors": ["Ada Example"],
                "description": "Frozen B2 predictions submitted as a test system.",
                "code_url": "https://example.org/system",
                "license": "MIT",
            }
        ),
        encoding="utf-8",
    )
    return submission


def _table_row(table: dict, name: str) -> dict:
    return next(row for row in table["rows"] if row["name"] == name)


def test_submission_scores_match_the_published_b2_b3_rows(tmp_path: Path) -> None:
    """A submission is scored exactly like B2's extraction behind B3's policy."""
    submission = _make_submission(tmp_path)
    scored = leaderboard.score_submission(submission, _V01)
    entry = scored["entry"]
    table = json.loads((_V01 / "table.json").read_text(encoding="utf-8"))
    b2 = _table_row(table, "B2")
    b3 = _table_row(table, "B3")

    assert scored["benchmark"] == "0.1"
    assert entry["id"] == "example-system"
    assert entry["kind"] == "submission"
    assert entry["review_policy"] is True
    assert entry["missing"] == b2["missing"]
    for variant in ("clean", "degraded"):
        assert entry["variants"][variant]["macro_f1"] == pytest.approx(
            b2["variants"][variant]["macro_f1"]
        )
        for metric in ("coverage", "critical_miss", "review_volume"):
            assert entry["variants"][variant][metric] == pytest.approx(
                b3["variants"][variant][metric]
            )


def test_submission_rejects_missing_metadata(tmp_path: Path) -> None:
    """A submission directory without submission.json fails loudly."""
    submission = _make_submission(tmp_path)
    (submission / leaderboard.SUBMISSION_METADATA).unlink()

    with pytest.raises(leaderboard.LeaderboardError, match="submission metadata"):
        leaderboard.score_submission(submission, _V01)


def test_submission_rejects_unknown_metadata_fields(tmp_path: Path) -> None:
    """A typo in submission.json is rejected instead of silently dropped."""
    submission = _make_submission(tmp_path)
    payload = json.loads(
        (submission / leaderboard.SUBMISSION_METADATA).read_text(encoding="utf-8")
    )
    payload["team"] = "typo"
    (submission / leaderboard.SUBMISSION_METADATA).write_text(
        json.dumps(payload), encoding="utf-8"
    )

    with pytest.raises(leaderboard.LeaderboardError, match="submission metadata"):
        leaderboard.score_submission(submission, _V01)


def test_submission_rejects_wrong_split_and_missing_variant(tmp_path: Path) -> None:
    """The run must target the release split and declare both variants."""
    submission = _make_submission(tmp_path)
    manifest_path = submission / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split"] = "calibration"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(leaderboard.LeaderboardError, match="targets split"):
        leaderboard.score_submission(submission, _V01)

    manifest["split"] = "dev"
    manifest["variants"] = ["clean"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(leaderboard.LeaderboardError, match="both clean and degraded"):
        leaderboard.score_submission(submission, _V01)


def test_submission_rejects_malformed_prediction(tmp_path: Path) -> None:
    """Bad prediction JSON stops scoring with a named error."""
    submission = _make_submission(tmp_path)
    bad = next((submission / "clean").glob("*.json"))
    bad.write_text("{not json", encoding="utf-8")

    with pytest.raises(leaderboard.LeaderboardError, match="not valid JSON"):
        leaderboard.score_submission(submission, _V01)


def test_submission_rejects_unknown_document(tmp_path: Path) -> None:
    """A prediction for a document outside the release split fails."""
    submission = _make_submission(tmp_path)
    source = next((submission / "clean").glob("*.json"))
    (submission / "clean" / "syn-unknown-doc.json").write_text(
        source.read_text(encoding="utf-8"), encoding="utf-8"
    )

    with pytest.raises(leaderboard.LeaderboardError, match="outside split"):
        leaderboard.score_submission(submission, _V01)


def test_leaderboard_builds_ranks_and_checks_deterministically(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The leaderboard includes baselines and submissions and is byte-stable."""
    submissions = tmp_path / "submissions"
    submission = _make_submission(tmp_path, name="Ada <script> & Co")
    assert submission.parent == submissions
    out = tmp_path / "leaderboard"

    payload = leaderboard.build_leaderboard(_V01, submissions, out)
    entries = payload["entries"]
    ids = [entry["id"] for entry in entries]
    # The submission is B2 behind B3's policy, so it ties B3 and sorts after it
    # by id; B2 and B1 follow below.
    assert ids == ["baseline-b3", "example-system", "baseline-b2", "baseline-b1"]
    assert [entry["rank"] for entry in entries] == [1, 2, 3, 4]

    submission_entry = entries[1]
    assert submission_entry["name"] == "Ada <script> & Co"
    assert submission_entry["authors"] == ["Ada Example"]
    assert submission_entry["code_url"] == "https://example.org/system"

    html_text = (out / leaderboard.LEADERBOARD_HTML).read_text(encoding="utf-8")
    assert "Ada &lt;script&gt; &amp; Co" in html_text
    assert "<script>" not in html_text
    assert "baseline-b3" not in html_text
    assert "Degraded critical miss" in html_text
    assert (
        (out / leaderboard.LEADERBOARD_MD)
        .read_text(encoding="utf-8")
        .startswith("# Leaderboard")
    )

    before = {
        name: (out / name).read_bytes()
        for name in (
            leaderboard.LEADERBOARD_JSON,
            leaderboard.LEADERBOARD_MD,
            leaderboard.LEADERBOARD_HTML,
        )
    }
    leaderboard.build_leaderboard(_V01, submissions, out, check=True)
    leaderboard.build_leaderboard(_V01, submissions, out)
    after = {name: (out / name).read_bytes() for name in before}
    assert before == after

    (out / leaderboard.LEADERBOARD_HTML).write_text("stale\n", encoding="utf-8")
    with pytest.raises(leaderboard.LeaderboardError, match="stale"):
        leaderboard.build_leaderboard(_V01, submissions, out, check=True)

    assert main(["submit", str(submission), "--release", str(_V01)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["entry"]["id"] == "example-system"
    assert (
        main(
            [
                "leaderboard",
                "--release",
                str(_V01),
                "--submissions",
                str(submissions),
                "--out",
                str(tmp_path / "other"),
            ]
        )
        == 0
    )


def test_leaderboard_rejects_invalid_submission_slug(tmp_path: Path) -> None:
    """Submission directory names must be lowercase slugs."""
    submissions = tmp_path / "submissions"
    bad = submissions / "Bad_Slug"
    shutil.copytree(_V01 / "runs" / "b2", bad)
    (bad / leaderboard.SUBMISSION_METADATA).write_text(
        json.dumps({"name": "Bad", "authors": ["A"], "description": "Bad slug."}),
        encoding="utf-8",
    )

    with pytest.raises(leaderboard.LeaderboardError, match="valid submission slug"):
        leaderboard.build_leaderboard(_V01, submissions, tmp_path / "out")


def test_committed_leaderboard_is_current_for_v1() -> None:
    """The committed v1.0 leaderboard matches the release and submissions tree."""
    payload = leaderboard.build_leaderboard(
        _V1,
        _ROOT / "evals" / "benchmark" / "submissions",
        _ROOT / "evals" / "benchmark" / "leaderboard",
        check=True,
    )

    assert payload["benchmark"] == "1.0"
    assert payload["documents"] == 400
    assert [entry["name"] for entry in payload["entries"]] == ["B3", "B2", "B1"]
    html_text = (
        _ROOT / "evals" / "benchmark" / "leaderboard" / "index.html"
    ).read_text(encoding="utf-8")
    assert "Clinical Document Intelligence Benchmark 1.0" in html_text
    assert "EVALUATOR.md" in html_text


def test_evaluator_docs_and_pages_workflow_are_published() -> None:
    """The evaluator guide and Pages workflow document the real commands."""
    evaluator = (_ROOT / "evals" / "benchmark" / "EVALUATOR.md").read_text(
        encoding="utf-8"
    )
    for needle in (
        "uv run benchmark",
        "uv run eval submit",
        "uv run eval leaderboard --check",
        "submission.json",
        "critical_miss",
        "Mondrian",
        "CC-BY-4.0",
    ):
        assert needle in evaluator, needle
    submissions_readme = (
        _ROOT / "evals" / "benchmark" / "submissions" / "README.md"
    ).read_text(encoding="utf-8")
    assert "eval submit" in submissions_readme
    workflow = (_ROOT / ".github" / "workflows" / "pages.yml").read_text(
        encoding="utf-8"
    )
    assert "eval leaderboard --check" in workflow
    assert "actions/deploy-pages" in workflow
    assert "enablement: true" in workflow

    template = json.loads(
        (_ROOT / "evals" / "benchmark" / "submissions" / "TEMPLATE.json").read_text(
            encoding="utf-8"
        )
    )
    assert leaderboard.SubmissionMetadata.model_validate(template).name


def test_cli_parser_exposes_submit_and_leaderboard() -> None:
    """Both commands have the documented defaults."""
    submit = build_parser().parse_args(["submit", "evals/benchmark/submissions/x"])
    assert submit.submission == Path("evals/benchmark/submissions/x")
    assert submit.release == Path("evals/benchmark/v1.0")
    assert submit.out is None

    parsed = build_parser().parse_args(["leaderboard"])
    assert parsed.submissions == Path("evals/benchmark/submissions")
    assert parsed.out == Path("evals/benchmark/leaderboard")
    assert parsed.check is False
