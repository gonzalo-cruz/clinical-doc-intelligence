"""Static contract for the CI workflow that gates and publishes (FO-06).

The workflow is the only place where "a red gate cannot publish an image" is
enforced, and a wrong ``needs`` or a mutable tag is invisible until a real push
runs it. These tests parse ``.github/workflows/ci.yml`` so the wiring is
checked on every pull request instead: a reviewer notices a weakened job graph,
and CI refuses it. PyYAML comes with MLflow, which the project depends on.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from cdi.eval.ci_gate import DEFAULT_REPO_ROOT

WORKFLOW = DEFAULT_REPO_ROOT / ".github/workflows/ci.yml"


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    """Parse the committed workflow; a syntax error fails here, not on push."""
    loaded = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def jobs(workflow: dict[str, Any]) -> dict[str, Any]:
    """The job graph."""
    return workflow["jobs"]


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Every step of one job."""
    return list(job.get("steps", []))


def _commands(job: dict[str, Any]) -> str:
    """All ``run:`` bodies of one job, concatenated for substring checks."""
    return "\n".join(str(step.get("run", "")) for step in _steps(job))


def _uses(job: dict[str, Any], action: str) -> dict[str, Any]:
    """The single step that uses a given action."""
    matches = [
        step for step in _steps(job) if str(step.get("uses", "")).startswith(action)
    ]
    assert len(matches) == 1, f"expected exactly one {action} step"
    return matches[0]


def test_the_jobs_are_wired(jobs: dict[str, Any]) -> None:
    """Lint, both gates, the chart and Terraform contracts, and the publish job."""
    assert set(jobs) == {
        "lint-and-test",
        "eval-gate",
        "eval-gate-proven-red",
        "helm-validate",
        "terraform-validate",
        "terraform-plan",
        "publish-image",
    }


def test_the_green_gate_replays_the_release_into_the_step_summary(
    jobs: dict[str, Any],
) -> None:
    """The posted metric diff is the gate's own markdown report."""
    command = _commands(jobs["eval-gate"])
    assert "eval gate" in command
    assert "--step-summary" in command
    assert "$GITHUB_STEP_SUMMARY" in command


def test_the_red_job_injects_a_regression_and_demands_exit_one(
    jobs: dict[str, Any],
) -> None:
    """A broken gate (exit 2) must not count as a proven red gate."""
    red = jobs["eval-gate-proven-red"]
    assert "eval-gate" in red["needs"]
    command = _commands(red)
    assert "--regress-drop" in command
    assert '"$status" -ne 1' in command


def test_publishing_waits_for_every_contract(jobs: dict[str, Any]) -> None:
    """The CD job can never start on a failed or unproven gate, chart or config."""
    publish = jobs["publish-image"]
    assert set(publish["needs"]) == {
        "eval-gate",
        "eval-gate-proven-red",
        "helm-validate",
        "terraform-validate",
    }


def test_the_terraform_job_formats_validates_and_plans(jobs: dict[str, Any]) -> None:
    """Terraform is checked without credentials; the real plan stays optional."""
    command = _commands(jobs["terraform-validate"])
    assert "terraform fmt -check" in command
    assert "terraform validate" in command
    assert "terraform test" in command
    assert "env" not in jobs["terraform-validate"]

    plan = jobs["terraform-plan"]
    assert "vars.TF_PLAN_ENABLED" in str(plan["if"])
    assert plan["needs"] == "terraform-validate"
    assert "terraform plan" in _commands(plan)
    assert "cdi-tf-plan-rg" in _commands(plan)


def test_the_optional_plan_skips_pull_requests_and_feeds_terraform_itself(
    jobs: dict[str, Any],
) -> None:
    """The azurerm provider needs ARM_SUBSCRIPTION_ID; fork PRs cannot read secrets."""
    plan = jobs["terraform-plan"]
    assert "pull_request" in str(plan["if"])

    step = next(s for s in _steps(plan) if "terraform plan" in str(s.get("run", "")))
    env = step["env"]
    assert env["ARM_CLIENT_ID"] == "${{ secrets.AZURE_CLIENT_ID }}"
    assert env["ARM_TENANT_ID"] == "${{ secrets.AZURE_TENANT_ID }}"
    assert env["ARM_SUBSCRIPTION_ID"] == "${{ secrets.AZURE_SUBSCRIPTION_ID }}"
    assert env["ARM_USE_OIDC"] == "true"


def test_the_helm_job_lints_and_validates_the_chart(jobs: dict[str, Any]) -> None:
    """The chart gate is executable, and it renders the optional objects."""
    command = _commands(jobs["helm-validate"])
    assert "helm lint infra/helm/cdi --strict" in command
    assert "kubeconform -strict" in command
    assert "autoscaling.enabled=true" in command
    assert "serviceMonitor.enabled=true" in command


def test_publishing_only_happens_on_main_pushes(jobs: dict[str, Any]) -> None:
    """Pull requests stop before the registry push."""
    condition = str(jobs["publish-image"]["if"])
    assert "github.event_name == 'push'" in condition
    assert "refs/heads/main" in condition


def test_the_image_tag_is_the_commit_sha_and_nothing_mutable(
    jobs: dict[str, Any],
) -> None:
    """An immutable tag is what makes a published image traceable."""
    build = _uses(jobs["publish-image"], "docker/build-push-action")
    assert build["with"]["push"] is True
    tags = str(build["with"]["tags"])
    assert "github.sha" in tags
    assert "latest" not in tags


def test_write_permission_is_scoped_to_the_publish_job(
    workflow: dict[str, Any], jobs: dict[str, Any]
) -> None:
    """Only the registry push needs packages: write; only OIDC needs id-token."""
    assert workflow["permissions"] == {"contents": "read"}
    for name, job in jobs.items():
        permissions = job.get("permissions", {})
        if name == "publish-image":
            assert permissions["packages"] == "write"
            assert permissions["contents"] == "read"
            continue
        assert "packages" not in permissions
        for scope, level in permissions.items():
            if level == "write":
                # Azure federated credentials are exchanged for a short-lived
                # token; no repository or package permission is widened.
                assert (name, scope) == ("terraform-plan", "id-token")
