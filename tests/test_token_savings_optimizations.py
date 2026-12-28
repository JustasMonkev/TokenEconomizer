"""Tests for token-savings optimizations across side calls, micro-skills, loop guard, and
tool pruning."""
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from fixtures import write_claude_transcript
from tokeneconomizer.config import InjectionConfig
from tokeneconomizer.loopguard.rules import DEFAULT_THRESHOLDS
from tokeneconomizer.loopguard.turn import TurnGuard
from tokeneconomizer.microskills import (
    GENERIC, PYTHON_GIT, ComposedDistiller, Distiller, EnvFactsDistiller, PrefixStage,
)
from tokeneconomizer.microskills import distiller as dist
from tokeneconomizer.microskills import envfacts as ef
from tokeneconomizer.plugin import cli, denylist, fold, hosts, sidecall, toolcheck
from tokeneconomizer.plugin.config import LiveConfig, load_config
from tokeneconomizer.plugin.context import LiveContext


# ---------------------------------------------------------------------------
# 1. Claude Code lean side calls
# ---------------------------------------------------------------------------
@pytest.mark.real_sidecalls
def test_claude_side_call_replaces_system_prompt_and_disables_memory(monkeypatch):
    helps = {
        "full": "  --no-session-persistence\n  --safe-mode\n  --system-prompt <prompt>\n"
                "  --disable-slash-commands",
        "nosafe": "  --no-session-persistence\n  --system-prompt <prompt>\n"
                  "  --disable-slash-commands",
        "old": "  -p",
    }
    seen = []

    def fake_run(cmd, **kw):
        if cmd[1:] == ["--help"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=helps[cmd[0]], stderr="")
        seen.append((cmd, kw["env"]))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
            "result": "OK",
            "usage": {"input_tokens": 50, "output_tokens": 5},
            "modelUsage": {"claude-haiku-4-5": {}},
        }), stderr="")

    monkeypatch.setattr(sidecall.subprocess, "run", fake_run)
    monkeypatch.setattr(sidecall, "_HELP", {})

    assert sidecall.claude_call("hello", cli="full")[0] == "OK"
    cmd_full, env_full = seen[-1]
    assert "--safe-mode" in cmd_full
    assert cmd_full[cmd_full.index("--system-prompt") + 1] == sidecall.SIDE_SYSTEM_PROMPT
    assert "--disable-slash-commands" not in cmd_full
    assert env_full["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert env_full["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    # Catalog probes keep the user's real prompt and customizations.
    assert "--system-prompt" not in sidecall.claude_flags("full")
    assert "--disable-slash-commands" not in sidecall.claude_flags("full")

    assert sidecall.claude_call("hello", cli="nosafe")[0] == "OK"
    cmd_nosafe, _ = seen[-1]
    assert "--system-prompt" in cmd_nosafe
    assert "--disable-slash-commands" in cmd_nosafe

    assert sidecall.claude_call("hello", cli="old")[0] == "OK"
    cmd_old, _ = seen[-1]
    assert "--system-prompt" not in cmd_old
    assert "--disable-slash-commands" not in cmd_old


# ---------------------------------------------------------------------------
# 2. Micro-skills: zero-command skip, adaptive backoff, compact prompt,
#    bounded & byte-stable rendering, single shared header
# ---------------------------------------------------------------------------
def _sess(tmp_path, i, calls):
    return write_claude_transcript(str(tmp_path / f"s{i}.jsonl"), calls)


def test_generic_proposer_skips_zero_command_sessions_then_fires_on_next_command(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(dist, "PROPOSE_EVERY", 3)
    calls = []

    def runner(prompt, model):
        calls.append(prompt)
        return '{"extractors": [], "facts": []}', 50.0

    d = Distiller("acme/app", runner=runner, vocab=GENERIC)
    # Three read/edit-only sessions (0 shell commands): must NOT pay for a proposer call.
    for i in range(4):
        d.update(_sess(tmp_path, i, [
            ("Read", {"file_path": f"/r/src/f{i}.py"}, "code"),
            ("Edit", {"file_path": f"/r/src/f{i}.py"}, "ok"),
        ]), iid=f"q{i}")
    assert len(calls) == 0 and d.opt_tokens == 0.0

    # The first session with an actual shell command triggers the deferred proposer tick.
    d.update(_sess(tmp_path, 99, [
        ("Bash", {"command": "pytest -q"}, "3 passed"),
    ]), iid="c0")
    assert len(calls) == 1


def test_generic_proposer_backs_off_when_idle_and_wakes_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "PROPOSE_EVERY", 3)
    propose_at = []

    def empty_runner(prompt, model):
        propose_at.append(d.now)
        return '{"extractors": [], "facts": []}', 100.0

    root = str(tmp_path / "state")
    clean = [("Bash", {"command": "pytest -q"}, "3 passed")]
    # Run 25 clean steady-state sessions reloading from disk every time (as live fold does).
    for i in range(25):
        d = Distiller.load("acme/stable", root, runner=empty_runner, vocab=GENERIC)
        d.update(_sess(tmp_path, i, clean), iid=f"s{i}")
        d.save(root)

    # Without backoff (every 3 sessions): 8 calls (at 2, 5, 8, 11, 14, 17, 20, 23).
    # With exponential idle backoff (3 -> 6 -> 12): only 3 calls (at 2, 8, 20)!
    assert propose_at == [2, 8, 20]
    assert d.idle_propose_ticks == 3

    # A routine TDD assertion failure on the already-seen `pytest -q` command must NOT reset
    # idle backoff (effective cadence is 24 after 3 idle ticks: next would be 20 + 24 = 44).
    tdd_fail = [("Bash", {"command": "pytest -q"}, "Exit code 1\nAssertionError: expected 2 == 3")]
    for i in range(25, 28):
        d = Distiller.load("acme/stable", root, runner=empty_runner, vocab=GENERIC)
        d.update(_sess(tmp_path, i, tdd_fail), iid=f"tdd{i}")
        d.save(root)
    assert propose_at == [2, 8, 20]

    # A failing unseen command (`npm run build`) wakes the proposer back at base cadence (PROPOSE_EVERY = 3 -> at 29).
    failing = [("Bash", {"command": "npm run build"}, "Exit code 1\nError: missing dist")]
    for i in range(28, 30):
        d = Distiller.load("acme/stable", root, runner=empty_runner, vocab=GENERIC)
        d.update(_sess(tmp_path, i, failing), iid=f"s{i}")
        d.save(root)
    assert propose_at == [2, 8, 20, 29]


def test_generic_proposer_wakes_on_env_error_even_for_seen_command(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "PROPOSE_EVERY", 3)
    propose_at = []

    def empty_runner(prompt, model):
        propose_at.append(d.now)
        return '{"extractors": [], "facts": []}', 100.0

    root = str(tmp_path / "state_env")
    clean = [("Bash", {"command": "pytest -q"}, "3 passed")]
    for i in range(10):
        d = Distiller.load("acme/envwake", root, runner=empty_runner, vocab=GENERIC)
        d.update(_sess(tmp_path, i, clean), iid=f"c{i}")
        d.save(root)
    assert propose_at == [2, 8]

    # Same `pytest -q` command, but now fails with missing_dependency -> wakes at now=11.
    env_err = [("Bash", {"command": "pytest -q"}, "Exit code 1\nModuleNotFoundError: No module named 'yaml'")]
    d = Distiller.load("acme/envwake", root, runner=empty_runner, vocab=GENERIC)
    d.update(_sess(tmp_path, 10, env_err), iid="e0")
    d.save(root)
    assert propose_at == [2, 8, 11]


def test_non_generic_proposer_keeps_fixed_cadence(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "PROPOSE_EVERY", 3)
    calls = []

    def empty_runner(prompt, model):
        calls.append(prompt)
        return '{"extractors": [], "facts": []}', 10.0

    d = Distiller("acme/swe", runner=empty_runner, vocab=PYTHON_GIT)
    for i in range(11):
        d.update(_sess(tmp_path, i, [("Bash", {"command": "pytest -q"}, "1 passed")]), iid=f"t{i}")
    # Fixed cadence: ticks at now=2, 5, 8, 11 (4 calls, no backoff).
    assert len(calls) == 4


def test_generic_proposer_prompt_is_compact_and_lossless_for_lifecycle(tmp_path):
    # A refactor touching 30 files with repeated check commands and falsy extractor features.
    calls = [("Edit", {"file_path": f"/r/src/f{i:02d}.ts"}, "ok") for i in range(30)]
    calls += [
        ("Bash", {"command": "npm run build"}, "ok"),
        ("Bash", {"command": "npm test"}, "Exit code 1\nError: boom"),
        ("Bash", {"command": "git status"}, "clean"),
    ]
    dg = dist.build_generic_digest("acme/web", _sess(tmp_path, 0, calls), "s0")
    dg["features"] = {"f_false": False, "f_zero": 0, "f_true": True}
    # Full edited_files stays on dg for Lifecycle._drifted_confirms.
    assert len(dg["edited_files"]) == 30

    compact_prompt = dist.build_proposer_prompt("acme/web", [dg], {}, {"f_true"}, [], generic=True)
    # Compare against uncompacted indent=1 serialization of raw proposer_view.
    legacy_json = json.dumps([dist.proposer_view(dg)], indent=1)
    compact_json = compact_prompt.split("Task digests (chronological):\n", 1)[1].split(
        "\n\nReturn the JSON", 1)[0]
    assert len(compact_json) < len(legacy_json) * 0.65
    parsed = json.loads(compact_json)[0]
    assert "resolved" not in parsed
    assert "missing_command" not in parsed
    assert parsed["features"] == {"f_true": True}
    assert len(parsed["edited_files"]) == dist.PROMPT_MAX_EDITED_FILES
    assert parsed["edited_files_total"] == 30
    # Deduplicated: npm run build / npm test are in check_commands/failed_commands, not duplicated.
    assert parsed["cmd_templates"] == ["git status"]


def test_generic_distiller_and_composed_enforce_caps_dedup_and_stable_order():
    d = Distiller("acme/app", vocab=GENERIC, max_facts=2, max_tokens=80)
    for fid, rate, text in (
        ("z-fact", 5, "Run `make build` before `make test`."),
        ("a-fact", 4, "Use `uv run pytest` for unit tests."),
        ("m-fact", 2, "Low priority fact that should not win the 2-fact cap."),
    ):
        f = dist.Fact({"id": fid, "claim": text, "injection": text, "detector": {"scope": "x"}})
        f.life.state = "ACTIVE"
        f.life.fire_num, f.life.fire_den = rate, 5
        d.facts[fid] = f

    rendered1 = d.render()
    lines1 = [ln for ln in rendered1.splitlines() if ln.startswith("- ")]
    # Top 2 by firing rate (z-fact, a-fact), ordered stably by id (a-fact before z-fact).
    assert lines1 == [
        "- Use `uv run pytest` for unit tests.",
        "- Run `make build` before `make test`.",
    ]
    # Flipping firing rate between the same two selected facts keeps bytes IDENTICAL.
    d.facts["a-fact"].life.fire_num = 5
    d.facts["z-fact"].life.fire_num = 4
    assert d.render() == rendered1

    # ComposedDistiller enforces shared budget & deduplicates claims across layers.
    env = EnvFactsDistiller("acme/app", vocab=GENERIC, max_facts=2, max_tokens=150)
    ef_fact = ef.EnvFact("absent_tool:ruff", "absent_tool", True,
                         {"tool": "ruff", "intent": "run_build"})
    ef_fact.life.state = "ACTIVE"
    ef_fact.life.fire_num = ef_fact.life.fire_den = 5
    env.facts[ef_fact.id] = ef_fact
    # Add a distiller fact duplicating envfacts's exact claim; it must not appear twice.
    dup = dist.Fact({"id": "dup-ruff", "claim": ef_fact.claim(), "injection": ef_fact.claim(),
                     "detector": {"scope": "x"}})
    dup.life.state = "ACTIVE"
    dup.life.fire_num = dup.life.fire_den = 5
    d.facts["dup-ruff"] = dup

    comp = ComposedDistiller(env, d)
    block = comp.render()
    bullets = [ln for ln in block.splitlines() if ln.startswith("- ")]
    assert len(bullets) == 2
    assert bullets.count(f"- {ef_fact.claim()}") == 1
    # Generic ComposedDistiller renders under ONE shared header (no duplicate `# repo operating manual`).
    assert "# environment facts" in block
    assert "# repo operating manual" not in block
    assert block.count("## ") + block.count("# ") == 1

    # When envfacts renders nothing, distiller keeps its own header.
    empty_env = EnvFactsDistiller("acme/app", vocab=GENERIC, max_facts=2, max_tokens=150)
    only_dist = ComposedDistiller(empty_env, d).render()
    assert "# repo operating manual" in only_dist


def test_envfacts_render_is_byte_stable_across_firing_rate_and_host_count_shifts():
    env = EnvFactsDistiller("acme/app", vocab=GENERIC)
    for tool, fnum in (("mypy", 4), ("ruff", 5)):
        f = ef.EnvFact(f"absent_tool:{tool}", "absent_tool", True,
                       {"tool": tool, "intent": "run_build"})
        f.life.state = "ACTIVE"
        f.life.fire_num, f.life.fire_den = fnum, 5
        env.facts[f.id] = f
    b = ef.EnvFact("boundary:fetch_remote", "boundary", True,
                   {"hosts": {"b.example.com": 5, "a.example.com": 4}})
    b.life.state = "ACTIVE"
    b.life.fire_num = b.life.fire_den = 5
    env.facts[b.id] = b

    first = env.render()
    # Swap firing rates and host counts without changing the active set.
    env.facts["absent_tool:mypy"].life.fire_num = 5
    env.facts["absent_tool:ruff"].life.fire_num = 4
    env.facts["boundary:fetch_remote"].params["hosts"] = {"b.example.com": 4, "a.example.com": 6}
    assert env.render() == first


def test_prefix_stage_applies_caps_to_generic_distiller_not_experiments(tmp_path):
    cfg = InjectionConfig(enabled=True, profile="envfacts+distiller", max_facts=3, max_tokens=120)
    gen_adapter = SimpleNamespace(env_vocabulary=lambda: GENERIC)
    stage_gen = PrefixStage(cfg, "acme/app", str(tmp_path / "g"), fresh=True, adapter=gen_adapter)
    assert stage_gen.distiller.dist.max_facts == 3
    assert stage_gen.distiller.dist.max_tokens == 120

    exp_cfg = InjectionConfig(enabled=True, profile="envfacts+distiller")
    exp_adapter = SimpleNamespace(env_vocabulary=lambda: PYTHON_GIT)
    stage_exp = PrefixStage(exp_cfg, "acme/swe", str(tmp_path / "e"), fresh=True,
                            adapter=exp_adapter)
    assert stage_exp.distiller.dist.max_facts == 0
    assert stage_exp.distiller.dist.max_tokens == 0


# ---------------------------------------------------------------------------
# 4. Loop guard: suppress redundant paid judge calls after green or productive
# ---------------------------------------------------------------------------
class _StubAsyncJudge:
    def __init__(self):
        self.started = []
        self.verdict = None

    def start(self, guard, digest):
        self.started.append(digest)
        return f"j{len(self.started)}"

    def poll(self, guard):
        pending = guard.judge_pending or {}
        if self.verdict is None or pending.get("id") != f"j{len(self.started)}":
            return False, None
        v, self.verdict = self.verdict, None
        return True, v


def _live_thr(**overrides):
    return dict(DEFAULT_THRESHOLDS, gate_over_envelope=False, gate_min_turns=6, min_turns=6,
                **overrides)


def test_loopguard_skips_judge_after_tests_pass_and_wakes_on_new_failure():
    g, j = TurnGuard(turn_key="t1"), _StubAsyncJudge()
    thr = _live_thr()
    # Early bump: 2 identical failures before gate_min_turns.
    g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=10, thr=thr, judge=j)
    g.fold("Bash", {"command": "pytest -q"}, "AssertionError: bad", 1,
           envelope=10, thr=thr, judge=j)
    g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=10, thr=thr, judge=j)
    g.fold("Bash", {"command": "pytest -q"}, "AssertionError: bad", 1,
           envelope=10, thr=thr, judge=j)
    # Fixed! Verification passes.
    g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=10, thr=thr, judge=j)
    g.fold("Bash", {"command": "pytest -q"}, "5 passed in 0.2s", 0,
           envelope=10, thr=thr, judge=j)
    assert len(j.started) == 0

    # 15 clean follow-up calls: must NOT wake the judge for stale pre-fix errors.
    for k in range(15):
        g.fold("Read", {"file_path": f"/r/doc{k}.md"}, "docs", None,
               envelope=10, thr=thr, judge=j)
    assert len(j.started) == 0

    # A new edit + failing test immediately wakes the judge.
    g.fold("Edit", {"file_path": "/r/b.py"}, "ok", envelope=10, thr=thr, judge=j)
    g.fold("Bash", {"command": "pytest -q"}, "AssertionError: new", 1,
           envelope=10, thr=thr, judge=j)
    assert len(j.started) == 1


def test_loopguard_skips_repeat_judge_after_productive_until_new_error():
    g, j = TurnGuard(turn_key="t2"), _StubAsyncJudge()
    thr = _live_thr()
    # Trigger the judge once at turn 6.
    for _ in range(3):
        g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=20, thr=thr, judge=j)
        g.fold("Bash", {"command": "pytest -q"}, "AssertionError: x", 1,
               envelope=20, thr=thr, judge=j)
    assert len(j.started) == 1

    # Judge clears the turn as productive.
    j.verdict = {"stuck": False, "confidence": 0.85, "reason": "narrowing bug"}
    g.fold("Read", {"file_path": "/r/a.py"}, "code", None, envelope=20, thr=thr, judge=j)
    assert g.judge_pending is None
    assert g.judge_clear_errors == g.st.error_outputs

    # Round-trip through to_dict() to ensure persistence works across hook processes.
    g = TurnGuard(data=g.to_dict())

    # 25 clean calls (past judge_gap=10 and 15): ZERO additional judge calls!
    for k in range(25):
        g.fold("Read", {"file_path": f"/r/f{k}.py"}, "ok", None,
               envelope=20, thr=thr, judge=j)
    assert len(j.started) == 1

    # One new error re-opens the judge immediately (since judge_gap already elapsed).
    g.fold("Bash", {"command": "pytest -q"}, "AssertionError: y", 1,
           envelope=20, thr=thr, judge=j)
    assert len(j.started) == 2


def test_loopguard_error_during_inflight_judge_is_not_masked_by_productive_verdict():
    g, j = TurnGuard(turn_key="t3"), _StubAsyncJudge()
    thr = _live_thr()
    for _ in range(3):
        g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=20, thr=thr, judge=j)
        g.fold("Bash", {"command": "pytest -q"}, "AssertionError: x", 1,
               envelope=20, thr=thr, judge=j)
    assert len(j.started) == 1
    # A new error arrives WHILE job 1 is still in flight.
    g.fold("Bash", {"command": "pytest -q"}, "AssertionError: x", 1,
           envelope=20, thr=thr, judge=j)
    # Job 1 returns productive based on the EARLIER digest.
    j.verdict = {"stuck": False, "confidence": 0.8, "reason": "ok"}
    g.fold("Read", {"file_path": "/r/a.py"}, "ok", None, envelope=20, thr=thr, judge=j)
    # Because an error occurred after job 1 started, the next judge call IS allowed after gap.
    for k in range(g.judge_gap):
        g.fold("Read", {"file_path": f"/r/x{k}.py"}, "ok", None,
               envelope=20, thr=thr, judge=j)
    assert len(j.started) == 2


def test_loopguard_still_polls_inflight_judge_after_green_recovery():
    g, j = TurnGuard(turn_key="t4"), _StubAsyncJudge()
    thr = _live_thr()
    for _ in range(3):
        g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=20, thr=thr, judge=j)
        g.fold("Bash", {"command": "pytest -q"}, "AssertionError: x", 1,
               envelope=20, thr=thr, judge=j)
    assert g.judge_pending is not None
    # Tests pass AND the in-flight judge finishes: poll still cleans up judge_pending.
    j.verdict = {"stuck": False, "confidence": 0.9, "reason": "resolved"}
    g.fold("Bash", {"command": "pytest -q"}, "3 passed in 0.1s", 0,
           envelope=20, thr=thr, judge=j)
    assert g.judge_pending is None


def test_loopguard_explicit_nonzero_exit_without_err_re_invalidates_suppression():
    """Explicit non-zero exit codes whose output does not match ERR_RE (e.g. exit 127
    'command not found') must still invalidate both green-verify and productive-verdict
    suppression, including when they arrive while a judge job is in flight."""
    # 1. After green verification: repeated exit 127 'command not found' wakes the judge.
    g, j = TurnGuard(turn_key="t5"), _StubAsyncJudge()
    thr = _live_thr()
    for _ in range(2):
        g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=10, thr=thr, judge=j)
        g.fold("Bash", {"command": "pytest -q"}, "AssertionError: bad", 1,
               envelope=10, thr=thr, judge=j)
    g.fold("Edit", {"file_path": "/r/a.py"}, "ok", envelope=10, thr=thr, judge=j)
    g.fold("Bash", {"command": "pytest -q"}, "5 passed in 0.2s", 0,
           envelope=10, thr=thr, judge=j)
    assert len(j.started) == 0

    g.fold("Bash", {"command": "nonexistent_tool"}, "bash: nonexistent_tool: command not found",
           127, envelope=10, thr=thr, judge=j)
    assert len(j.started) == 1

    # 2. After productive verdict (with round-trip persistence): exit 127 wakes judge again.
    j.verdict = {"stuck": False, "confidence": 0.85, "reason": "trying tool"}
    g.fold("Read", {"file_path": "/r/a.py"}, "code", None, envelope=10, thr=thr, judge=j)
    g = TurnGuard(data=g.to_dict())
    for k in range(g.judge_gap + 2):
        g.fold("Read", {"file_path": f"/r/f{k}.py"}, "ok", None, envelope=10, thr=thr, judge=j)
    assert len(j.started) == 1

    g.fold("Bash", {"command": "nonexistent_tool"}, "bash: nonexistent_tool: command not found",
           127, envelope=10, thr=thr, judge=j)
    assert len(j.started) == 2

    # 3. Explicit exit 127 arriving while judge job 2 is still in flight is NOT masked.
    g.fold("Bash", {"command": "nonexistent_tool"}, "bash: nonexistent_tool: command not found",
           127, envelope=10, thr=thr, judge=j)
    j.verdict = {"stuck": False, "confidence": 0.8, "reason": "ok"}
    g.fold("Read", {"file_path": "/r/a.py"}, "ok", None, envelope=10, thr=thr, judge=j)
    for k in range(g.judge_gap):
        g.fold("Read", {"file_path": f"/r/x{k}.py"}, "ok", None, envelope=10, thr=thr, judge=j)
    assert len(j.started) == 3


# ---------------------------------------------------------------------------
# 4. Cache-safe incremental tool-pruning batching & auto catalog refresh
# ---------------------------------------------------------------------------
def _live_ctx(tmp_path, host_name="claude", extra_env=None):
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    }
    if extra_env:
        env.update(extra_env)
    return LiveContext.build(hosts.HOSTS[host_name](), str(repo), env), str(repo)


def test_toolprune_batching_config_and_config_show(tmp_path, monkeypatch, capsys):
    cfg = LiveConfig()
    assert cfg.toolprune_batch_days == 7
    assert cfg.toolprune_auto_catalog is True
    assert cfg.set("toolprune_batch_days", "0") and cfg.toolprune_batch_days == 0
    assert not cfg.set("toolprune_batch_days", "-1")

    env_cfg = load_config(str(tmp_path), env={
        "TE_TOOLPRUNE_BATCH_DAYS": "14",
        "TE_TOOLPRUNE_AUTO_CATALOG": "0",
    })
    assert env_cfg.toolprune_batch_days == 14
    assert env_cfg.toolprune_auto_catalog is False

    monkeypatch.setenv("TOKENECONOMIZER_HOME", str(tmp_path / "te"))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--cwd", str(tmp_path), "config", "show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["toolprune"]["toolprune_batch_days"] == 7
    assert shown["toolprune"]["toolprune_auto_catalog"] is True
    assert "toolprune_batch_days" not in shown["other"]
    assert "toolprune_auto_catalog" not in shown["other"]


def test_toolprune_batching_holds_trickle_updates_and_flushes_on_threshold_or_cooldown(
    tmp_path, monkeypatch
):
    ctx, repo = _live_ctx(tmp_path, "claude")
    t0 = 1_700_000_000.0
    # Fake last_activity to stay at t0 (then updated when sessions end).
    activity = [t0]
    monkeypatch.setattr(fold, "last_activity", lambda c: activity[0])

    # 1. First prune (`applied` empty): applies right after quiet_minutes (60m), NO 7-day wait.
    ctx.store.write("untool.json", {
        "proposal": ["ToolA", "ToolB"],
        "auto_pending": {"items": ["ToolA", "ToolB"], "root": repo, "since": t0},
    })
    assert fold.apply_pending(ctx, now=t0 + 3700) is None
    assert denylist.applied_for(ctx.store, repo, "claude") == ["ToolA", "ToolB"]
    unt = ctx.store.read("untool.json")
    assert unt["auto_applied_at"][os.path.realpath(repo)] == pytest.approx(t0 + 3700)

    # 2. Subsequent trickle (1 tool) 1 day later: held by 7-day batch cooldown even when idle!
    t1 = t0 + 3700 + 86400
    activity[0] = t1
    unt["proposal"] = ["ToolC"]
    unt["auto_pending"] = {"items": ["ToolC"], "root": repo, "since": t1}
    ctx.store.write("untool.json", unt)

    wait = fold.apply_pending(ctx, now=t1 + 7200)
    assert wait is not None and wait > 5 * 86400
    assert denylist.applied_for(ctx.store, repo, "claude") == ["ToolA", "ToolB"]

    # schedule_pending must NOT spawn a multi-day waiter when wait > PENDING_MAX_S.
    spawned = []
    monkeypatch.setattr(LiveContext, "spawn", lambda self, argv, log: spawned.append(argv))
    monkeypatch.setattr(fold, "apply_pending", lambda c, now=None: 5 * 86400)
    assert fold.schedule_pending(ctx) == 5 * 86400
    assert spawned == []
    monkeypatch.undo()
    monkeypatch.setattr(fold, "last_activity", lambda c: activity[0])

    # 3. Once 7 days pass, a just-ended session STILL waits quiet_minutes (warm cache protected!).
    t_after_batch = t0 + 3700 + 7 * 86400 + 60
    activity[0] = t_after_batch - 10     # session just ended 10s ago
    wait_quiet = fold.apply_pending(ctx, now=t_after_batch)
    assert wait_quiet is not None and 3500 < wait_quiet <= 3600
    assert denylist.applied_for(ctx.store, repo, "claude") == ["ToolA", "ToolB"]

    # After quiet_minutes elapse, ToolC is applied.
    assert fold.apply_pending(ctx, now=t_after_batch + 3700) is None
    assert denylist.applied_for(ctx.store, repo, "claude") == ["ToolA", "ToolB", "ToolC"]

    # 4. Accumulating >= BATCH_MIN_ITEMS (3) breaks batch cooldown early, still respecting quiet_minutes.
    t_early = t_after_batch + 3700 + 86400
    activity[0] = t_early - 10
    unt2 = ctx.store.read("untool.json")
    unt2["proposal"] = ["ToolD", "ToolE", "ToolF"]
    unt2["auto_pending"] = {"items": ["ToolD", "ToolE", "ToolF"], "root": repo, "since": t_early - 2 * 86400}
    ctx.store.write("untool.json", unt2)
    wait_batch = fold.apply_pending(ctx, now=t_early)
    assert wait_batch is not None and 3500 < wait_batch <= 3600
    assert "ready_since" in ctx.store.read("untool.json")["auto_pending"]
    assert fold.apply_pending(ctx, now=t_early + 3700) is None
    assert denylist.applied_for(ctx.store, repo, "claude") == [
        "ToolA", "ToolB", "ToolC", "ToolD", "ToolE", "ToolF"]

    # 5. Setting toolprune_batch_days=0 disables batch cooldown immediately.
    ctx_no_batch, _ = _live_ctx(tmp_path, "claude", {"TE_TOOLPRUNE_BATCH_DAYS": "0"})
    t_zero = t_early + 3700 + 7200
    activity[0] = t_zero - 7200
    unt3 = ctx_no_batch.store.read("untool.json")
    unt3["proposal"] = ["ToolG"]
    unt3["auto_pending"] = {"items": ["ToolG"], "root": repo, "since": t_zero - 7200}
    ctx_no_batch.store.write("untool.json", unt3)
    assert fold.apply_pending(ctx_no_batch, now=t_zero) is None
    assert "ToolG" in denylist.applied_for(ctx_no_batch.store, repo, "claude")


def test_auto_catalog_refresh_triggers_once_per_cli_signature_and_throttles(
    tmp_path, monkeypatch
):
    fake_bin = tmp_path / "bin" / "claude"
    fake_bin.parent.mkdir()
    fake_bin.write_text("#!/bin/sh\necho v1\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(toolcheck, "claude_cli", lambda: str(fake_bin))

    ctx, _ = _live_ctx(tmp_path, "claude")
    spawned = []
    monkeypatch.setattr(LiveContext, "spawn", lambda self, argv, log: spawned.append((argv, log)))

    t0 = 1_700_000_000.0
    # 1. Missing catalog -> spawns once and records attempt.
    assert toolcheck.maybe_refresh_catalog(ctx, now=t0) is True
    assert spawned == [(["toolprune", "refresh-catalog"], "catalog.log")]

    # 2. Retry within 24h for same binary -> throttled (no duplicate spawn).
    assert toolcheck.maybe_refresh_catalog(ctx, now=t0 + 3600) is False
    assert len(spawned) == 1

    # 3. Retry after 24h when catalog still missing -> spawns again.
    assert toolcheck.maybe_refresh_catalog(ctx, now=t0 + toolcheck.CATALOG_RETRY_S + 10) is True
    assert len(spawned) == 2

    # 4. Once catalog.json is recorded with matching cli_sig, stops spawning permanently.
    monkeypatch.setattr(toolcheck, "_init_tools", lambda extra, cli=None: (["Bash", "Read"], "2.1.320"))
    cat_path, tools = toolcheck.refresh_catalog(ctx.root, cli=str(fake_bin), host="claude")
    assert tools == ["Bash", "Read"]
    cat_doc = json.loads(open(cat_path, encoding="utf-8").read())
    assert cat_doc["cli_sig"] == toolcheck._cli_sig("claude", cli=str(fake_bin))
    assert toolcheck.maybe_refresh_catalog(ctx, now=t0 + 100 * 86400) is False

    # 5. CLI binary upgrade changes cli_sig -> refreshes automatically once.
    fake_bin.write_text("#!/bin/sh\necho upgraded-v2-binary\n")
    assert toolcheck.maybe_refresh_catalog(ctx, now=t0 + 100 * 86400) is True
    assert len(spawned) == 3

    # 6. Respects opt-out, shadow, TE_FOLD_SYNC, and unsupported hosts (codex).
    ctx_off, _ = _live_ctx(tmp_path, "claude", {"TE_TOOLPRUNE_AUTO_CATALOG": "0"})
    ctx_sync, _ = _live_ctx(tmp_path, "claude", {"TE_FOLD_SYNC": "1"})
    ctx_shadow, _ = _live_ctx(tmp_path, "claude", {"TE_SHADOW": "1"})
    ctx_codex, _ = _live_ctx(tmp_path, "codex")
    assert toolcheck.maybe_refresh_catalog(ctx_off, now=t0 + 200 * 86400) is False
    assert toolcheck.maybe_refresh_catalog(ctx_sync, now=t0 + 200 * 86400) is False
    assert toolcheck.maybe_refresh_catalog(ctx_shadow, now=t0 + 200 * 86400) is False
    assert toolcheck.maybe_refresh_catalog(ctx_codex, now=t0 + 200 * 86400) is False
