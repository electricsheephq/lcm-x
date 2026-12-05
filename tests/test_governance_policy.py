import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
ISSUE_TEMPLATE_ROOT = REPO_ROOT / ".github" / "ISSUE_TEMPLATE"


def issue_form_body_shape(path: Path) -> tuple[int, list[str]]:
    text = path.read_text(encoding="utf-8")
    marker = "\nbody:\n"
    if marker not in text:
        return 0, []

    body = text.split(marker, maxsplit=1)[1]
    element_count = len(re.findall(r"(?m)^  -\s+", body))
    ids = [
        value.strip().strip("'\"")
        for value in re.findall(r"(?m)^    id:\s*(\S.*?)\s*$", body)
    ]
    return element_count, ids


def test_contributor_guide_uses_the_lcm_x_governance_path():
    guide = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    assert guide.startswith("# Contributing to LCM-X")
    assert "https://github.com/electricsheephq/lcm-x.git" in guide
    assert "accepted issue" in guide.lower()
    assert ".agents/skills/land-pr/SKILL.md" in guide
    assert ".agents/skills/triage-backlog/SKILL.md" in guide
    assert "curate user-facing release notes" in guide


def test_issue_forms_have_unique_ids_and_stay_within_the_platform_limit():
    issue_forms = list(ISSUE_TEMPLATE_ROOT.glob("*.yml"))

    assert issue_forms
    for path in issue_forms:
        element_count, ids = issue_form_body_shape(path)
        if element_count == 0:
            continue
        assert len(ids) == len(set(ids)), path
        assert element_count <= 10, path


def test_bug_form_captures_impact_regression_and_lossless_symptoms():
    bug_form = (ISSUE_TEMPLATE_ROOT / "bug_report.yml").read_text(encoding="utf-8")

    assert "id: impact_regression" in bug_form
    assert "Last known good commit (or N/A):" in bug_form
    assert "First known bad commit (or N/A):" in bug_form
    assert "Current-main reproduction or named mandatory invariant:" in bug_form
    assert "(or N/A)" in bug_form
    assert "missing, duplicated, reordered, misattributed" in bug_form
    assert "one independently reproducible problem" in bug_form


def test_pull_request_template_separates_behavior_and_release_evidence():
    template = (
        REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
    ).read_text(encoding="utf-8")

    assert "## Root cause and best-fix assessment" in template
    assert "best fix / acceptable mitigation / wrong layer" in template
    assert "## Real-behavior proof" in template
    assert "Artifact or redacted trace:" in template
    assert "Proof boundary—what this does not prove:" in template
    assert "## Release-note impact" in template
    assert "When the hint names `turn-path`" in template
    assert "`turn_path_probe_packet`" in template
    assert "accepted issue, PR head, checks, reviews, threads, and authorization" in template
    assert "immediately before any authorized GitHub write" in template


def test_review_policy_is_a_recorded_obligation_without_scores():
    paths = ["AGENTS.md", "CONTRIBUTING.md", ".github/PULL_REQUEST_TEMPLATE.md",
             ".agents/skills/land-pr/SKILL.md", ".agents/skills/review-pr/SKILL.md"]
    for path in paths:
        text = " ".join((REPO_ROOT / path).read_text(encoding="utf-8").split())
        assert "adversarial" in text
        assert "AI review exact-head" not in text
        assert "95" not in text
        assert "PASS >=" not in text
        if path != ".agents/skills/review-pr/SKILL.md":
            assert "independent review" in text
            assert "risk" in text
            assert "REVIEW_SKIPPED: <lane> — <reason>" in text


def test_triage_skill_is_bounded_and_read_only_by_default():
    skill = (
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "SKILL.md"
    ).read_text(encoding="utf-8")
    write_boundary = skill.split("## Write Boundary", maxsplit=1)[1]

    assert "TODO" not in skill
    assert "exact current `main` SHA" in skill
    assert "`P0`" in skill and "`P4`" in skill
    assert "`needs-repro`" in skill
    assert "Remain read-only by default" in skill
    assert "Never process the whole backlog" in skill
    assert "Deterministic live-state checks must guard every authorized" in skill
    assert "Approval and source pushes are outside this" in skill
    assert "Use `land-pr` only for a separately requested" in skill
    assert "## Minimum Capability" in skill
    assert "repository, current refs, issues, pull requests" in skill
    assert "corresponding GitHub" in skill
    assert "current non-author human code-owner" in skill

    authorized_write_steps = [
        "If a maintainer explicitly authorizes one of the remaining GitHub metadata mutations",
        "name the exact item and requested change",
        "re-fetch current item, repository, and authorization state",
        "apply the routine-metadata or sensitive/terminal gate above",
        "stop on any other drift or ambiguity",
        "perform only the named write",
        "read back the result",
    ]
    step_positions = [write_boundary.index(step) for step in authorized_write_steps]
    assert step_positions == sorted(step_positions)


def test_triage_invocation_never_grants_mutation_authority():
    skill = (
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert "Invoking this skill never authorizes a mutation." in skill
    assert "Approval and source pushes are outside this" in skill
    assert "neither invocation nor handoff creates" in skill
    assert "approval, source-push, or merge authority" in skill


def test_triage_preserves_active_upstream_continuations():
    skill = (
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert "source lifecycle: `active-continuation`" in skill
    assert "continuation target:" in skill
    assert "Do not silently turn it into an archive-only record" in skill
    assert "return `OWNER_GATE` and preserve the item unchanged" in skill


def test_triage_separates_routine_metadata_from_sensitive_terminal_actions():
    skill = (
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert "Routine reversible metadata means labels, assignees, and milestones." in skill
    assert "does not require a second code-owner approval solely because" in skill
    assert "Public security or data-integrity disclosure and every close or reopen" in skill
    assert "private vulnerability handling outside this public triage workflow." in skill


def test_repository_policy_states_the_automation_boundary():
    policy = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    normalized_policy = " ".join(policy.split())

    assert "## Automation Boundary" in policy
    assert "Model output alone cannot close, label, assign, push, approve, or merge." in policy
    assert "Automated repair is opt-in" in policy
    assert "AI review is recorded evidence, not enforcement." in normalized_policy
    assert "distinct adversarial review from a different model than the author" in normalized_policy
    assert "#218, #462, #466, #469, and #470 are closed history" in normalized_policy
    assert "Classification alone does not elevate routine reversible issue metadata" in policy


def test_codeowners_and_landing_policy_use_exact_head_ci_and_review_obligation():
    owners = (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    landing = (
        REPO_ROOT / ".agents" / "skills" / "land-pr" / "SKILL.md"
    ).read_text(encoding="utf-8")
    review = (
        REPO_ROOT / ".agents" / "skills" / "review-pr" / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert "* @100yenadmin" in owners
    assert "Tosko4" not in owners
    assert "AI review exact-head" not in owners
    assert "AI review exact-head" not in landing
    assert "AI review exact-head" not in review
    assert "Analyze (actions)" not in landing
    assert "non-author code owner" not in landing.lower()
    assert "review_lanes_hint" in landing
    assert "`commit_id` equals `$head`" in landing
    assert "check the head it names equals `$head`" in " ".join(landing.split())
    assert "A readiness-only invocation stays read-only." in " ".join(landing.split())
    assert "`REVIEWED_LANE_ONLY`" in review
    assert "comments(first: 100) { totalCount nodes { url body author { login __typename } } }" in landing
    assert "when a thread's `totalCount` exceeds 100, open its `url` and read every comment" in " ".join(
        landing.split()
    )
    assert "query($owner: String!, $name: String!, $number: Int!) {" in landing
    assert "needs a comment by a `User` author that records one of those dispositions" in " ".join(
        landing.split()
    )
    assert "gh pr checks <PR> --repo electricsheephq/lcm-x --required" in landing
    assert '"changed_files": "unknown", "named_risks": null, "required_review_lanes": ' in landing
    assert "--argjson n \"$expected\" 'add | length == $n'" in landing
    merge_section = landing.split("## 7. Merge Deterministically", maxsplit=1)[1]
    step_positions = [
        merge_section.index(step)
        for step in ('test "$current_head" = "$head"', "Repeat the paginated thread query",
                     "Post one merge receipt comment", "enqueuePullRequest")
    ]
    assert step_positions == sorted(step_positions)
    assert "its `state` is not `DISMISSED` or `PENDING`, and its `user.login` is not the PR author" in (
        " ".join(landing.split())
    )
    assert "lists only pointers" in landing
    assert "Never restate verdicts" in landing
    assert "expectedHeadOid:$h" in landing
    assert "gh pr merge" not in landing
    assert "The output is a review, not a receipt" in " ".join(review.split())


def test_triage_prompt_and_contributor_automation_scope_are_bounded():
    prompt = (
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "agents" / "openai.yaml"
    ).read_text(encoding="utf-8")
    guide = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    assert "issue, pull request, or duplicate cluster" in prompt
    assert "without writing to GitHub" in prompt
    assert "limited to the exact accepted issue and current gate" in guide


def test_release_manager_delegation_is_recorded_and_bounded():
    policy = " ".join((REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").split())
    skill = " ".join((
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "SKILL.md"
    ).read_text(encoding="utf-8").split())
    guide = " ".join((REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8").split())
    # The grant is pinned inside its own bullet, so a sentence elsewhere in AGENTS.md cannot stand in for it.
    rm_block = policy[policy.index("Release-manager delegation (recorded"):policy.index("- Triage delegation (recorded")]

    assert "Release-manager delegation (recorded by the code owner on 2026-10-29;" in rm_block
    assert "Each action still re-fetches live state first, leaves an evidence comment, and reads back the result." in rm_block
    for excluded in ("bypassing checks or the ruleset", "force-pushes", "deleting `main` or a published tag or release",
                     "repository settings", "private vulnerability handling", "public security disclosure"):
        assert excluded in rm_block, excluded
    assert "Other bots and contributor agents stay proposal-only." in rm_block
    assert ("The code owner delegates maintainer authority to one release-manager agent that acts through the"
            " code owner's own account and decides from data.") in rm_block
    assert ("It does not cover bypassing checks or the ruleset, force-pushes, deleting `main` or a published tag"
            " or release, repository settings, private vulnerability handling, or public security disclosure;"
            " those stay with the code owner.") in rm_block
    assert "widening this bullet stays with the code owner" in rm_block
    assert "It covers: issue and feature acceptance, priority and compatibility decisions; triage metadata and milestones; public data-integrity disclosure; issue lifecycle (close as fixed once the issue's own acceptance is met, as duplicate, or as not planned with the reason; reopen); merges through the `land-pr` barrier; rc tags; and GA cuts after the release gate passes." in rm_block
    assert "a lane from a model other than the author's that meets the `land-pr` review obligation" in rm_block
    assert ("on a PR it authored it uses the fallback reviewer (a lane from a model other than the author's that"
            " meets the `land-pr` review obligation) instead of skipping") in rm_block
    assert "For close and reopen, the release manager's decision under the code owner's recorded delegation" in skill
    assert "release-manager delegation that stands for it" in skill
    assert "public security disclosure still needs the code owner" in skill
    assert "stands for the code-owner approval for the actions listed there" in guide
    assert "other bots and contributor agents stay proposal-only" in guide


def test_triage_delegation_is_recorded_and_bounded():
    policy = " ".join((REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").split())
    skill = " ".join((
        REPO_ROOT / ".agents" / "skills" / "triage-backlog" / "SKILL.md"
    ).read_text(encoding="utf-8").split())
    closeout = " ".join((
        REPO_ROOT / ".agents" / "skills" / "release-closeout" / "SKILL.md"
    ).read_text(encoding="utf-8").split())
    guide = " ".join((REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8").split())
    # Each delegation is pinned inside its own bullet, so a sentence in one cannot stand in for the other.
    rm_block = policy[policy.index("Release-manager delegation (recorded"):policy.index("- Triage delegation (recorded")]
    triage = policy[policy.index("- Triage delegation (recorded"):policy.index("## Releases are rc-first")]

    assert "widening this bullet stays with the code owner" in rm_block
    assert rm_block.rstrip().endswith("Other bots and contributor agents stay proposal-only.")
    for granted in (
        "Triage delegation (recorded by the code owner on 2026-12-05;",
        "widening this bullet stays with the code owner",
        "As the one exception to the proposal-only rule above, the code owner delegates issue triage to one triage agent",
        "It covers type, priority and triage labels, and placement on existing milestones, for the issues it triages,"
        " and the comments and register rows those actions need.",
        "It may reopen an issue it closed, when that close proves wrong or a real session shows a named limit it"
        " folded; other reopens are the release manager's.",
        "It also covers four kinds of close:",
        "a duplicate of an open issue with the same root cause, traced as the filing rule above requires, after"
        " copying to the open issue, as new acceptance items, its trigger, repro and every acceptance item and"
        " release line it still needs;",
        "an issue whose own acceptance is met in a published GA release (not a release candidate) on every release"
        " line the issue names, and merged on `main` unless the issue records that `main` is not affected (an issue"
        " that names no line takes the lines of its milestone's release and of every release whose pull request"
        " cites it, and with neither it still needs the fix in a published GA);",
        "as not planned, a P3 or P4 issue triaged at least 30 days ago with no comment, body edit, reopen or label"
        " change in the last 30 days;",
        "a named limit, folded into the named-limits register (#3367) as a row and closed as a duplicate of #3367"
        " once its row reads back.",
    ):
        assert granted in triage, granted
    for limit in (
        "It does not close an issue that an open PR, an open issue (as a checklist item, dependency or blocker), a"
        " release-manager decision, a milestone description or the readiness rules keep open.",
        "It never closes a P0 or P1 issue or a tracker, for any reason.",
        "It never closes an issue listed in `ISSUES` in `bench/instruments/reliability/cells.py` on `main` or a"
        " release branch, because the reliability gate (G-REL-1) counts a failing cell as covered only while one of"
        " its target issues is open.",
        "It never closes an issue whose `P0`, `P1`, `data-integrity` or `security` label, or \"Nothing lost\""
        " milestone, it removed; the release manager closes those, and each such removal leaves a comment that"
        " names the triage delegation.",
        "It never closes a `data-integrity` or `security` issue, an issue on a \"Nothing lost\" milestone, an outside"
        " reporter's issue, or an issue an outside reporter's issue was folded into, as not planned.",
        "It never creates milestones.",
        "It leaves to the code owner every issue under private vulnerability handling and every `security` issue the"
        " code owner has not cleared in a comment on the issue.",
        "A release-manager decision on an issue wins.",
        "Where it may not act on a public item, it comments with the evidence and the release manager acts; an item"
        " it leaves to the code owner goes to the code owner privately, with no public comment.",
        "Each action re-fetches live state first and reads back the result; each close leaves a comment with the"
        " reason, a pointer and what would reopen it, names the triage delegation and the kind of close, and for a"
        " `data-integrity` issue closed as fixed says what was checked.",
    ):
        assert limit in triage, limit
    assert "only when the shared root cause is traced and the fold comment cites the shared code path" in policy
    assert "It never folds a P0 or P1 issue" in policy
    assert "for an item left to the code owner, the row waits until the code owner clears publication." in policy
    for bound in (
        "a release candidate does not count",
        "Leave every issue and pull request under private vulnerability handling out of all the steps below",
        "if closing it would leave a failed bar of a cell it targets with no other open target that covers that bar"
        " on that host and transport, keep it open",
        "An issue closed as a duplicate stays closed",
        "Close the milestone once nothing open remains on it except items left to the code owner.",
        "The milestone is closed and holds no open issue or pull request except items left to the code owner, and"
        " every moved item shows its new milestone.",
        "the published unit release counts as their GA for the Claude Code line only.",
        "comparing its published asset with the last published `claude-code-v*` release",
    ):
        assert bound in closeout, bound
    assert ("The triage agent's delegated actions (AGENTS.md, Maintainer And Bot Roles) are outside this"
            " skill and follow that bullet.") in skill
    assert "The triage agent holds the narrower triage delegation listed there" in guide
