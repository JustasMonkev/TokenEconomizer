import json
import os
from pathlib import Path
import subprocess

import pytest

from tokeneconomizer.plugin import sidecall


pytestmark = pytest.mark.real_sidecalls


@pytest.fixture(autouse=True)
def _own_state_root(monkeypatch, tmp_path):
    """The validated overrides are remembered under the state root; each test starts empty."""
    monkeypatch.setenv("TOKENECONOMIZER_HOME", str(tmp_path / "te-state"))


def _reply(text="OK", usage=None):
    return "\n".join(json.dumps(event) for event in (
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
        {"type": "turn.completed", "usage": usage or {
            "input_tokens": 3400, "cached_input_tokens": 2000,
            "cache_write_input_tokens": 400, "output_tokens": 200,
            "reasoning_output_tokens": 100}},
    ))


def _cli(monkeypatch, *, supported=True, validation=0, servers=None, infer=None):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if cmd[1:] == ["app-server", "--help"]:
            text = "--strict-config --print-startup-config" if supported else "--listen"
        elif cmd[1:] == ["features", "list"]:
            text = "\n".join(f"{key} stable true" for key in (
                "shell_tool", "apps", "plugins", "multi_agent", "goals", "view_image",
                "skip_host_skill_discovery", "memories", "image_generation"))
        elif cmd[1:4] == ["mcp", "list", "--json"]:
            # Codex reads the instructions file while loading the config: it must exist.
            assert os.path.exists(json.loads(next(x.split("=", 1)[1] for x in _overrides(cmd)
                                                  if x.startswith("model_instructions_file="))))
            assert "features.apps=false" in _overrides(cmd)
            assert "features.plugins=false" in _overrides(cmd)
            text = json.dumps(servers or [])
        elif cmd[1:4] == ["app-server", "--strict-config", "--print-startup-config"]:
            return subprocess.CompletedProcess(cmd, validation, stdout="{}", stderr="")
        elif cmd[1] == "exec":
            return infer(cmd, kwargs) if infer else subprocess.CompletedProcess(
                cmd, 0, stdout=_reply(), stderr="")
        else:
            raise AssertionError(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    monkeypatch.setattr(sidecall.subprocess, "run", run)
    return calls


def _overrides(cmd):
    return [cmd[i + 1] for i, arg in enumerate(cmd[:-1]) if arg == "-c"]


def test_lean_call_preserves_routing_and_uses_only_temporary_overrides(monkeypatch, tmp_path):
    home = tmp_path / "codex home"
    home.mkdir()
    config = home / "config.toml"
    original = 'model_provider = "company"\nmodel = "configured-model"\n'
    config.write_text(original)
    skill = home / "skills" / ".system" / "example" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: example\n---\nExample skill")
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("COMPANY_API_KEY", "test-routing-key")
    seen = {}

    def infer(cmd, kwargs):
        overrides = _overrides(cmd)
        path = json.loads(next(x.split("=", 1)[1] for x in overrides
                               if x.startswith("model_instructions_file=")))
        seen.update(path=path, cwd=kwargs["cwd"])
        assert "do not use tools" in Path(path).read_text().lower()
        assert kwargs["env"]["CODEX_HOME"] == str(home)
        assert kwargs["env"]["COMPANY_API_KEY"] == "test-routing-key"
        assert kwargs["env"]["TE_SIDECALL"] == "1"
        assert "--ignore-user-config" not in cmd and "-m" not in cmd
        assert not any(x.startswith(("model_provider=", "model_providers.", "openai_base_url=")) for x in overrides)
        assert "features.shell_tool=false" in overrides
        assert "features.plugins=false" in overrides and "features.apps=false" in overrides
        assert "project_doc_max_bytes=0" in overrides and 'web_search="disabled"' in overrides
        assert any(json.dumps(os.path.realpath(skill)) in x and "enabled=false" in x
                   for x in overrides)
        assert "mcp_servers.acme-db.enabled=false" in overrides
        assert "--disable" in cmd and "hooks" in cmd
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert cmd[cmd.index("-s") + 1] == "read-only"
        return subprocess.CompletedProcess(cmd, 0, stdout=_reply(), stderr="")

    calls = _cli(monkeypatch, servers=[{"name": "acme-db", "enabled": True}], infer=infer)
    text, cost = sidecall.codex_call("Return JSON", timeout=17)
    assert text == "OK" and cost is not None
    assert not Path(seen["path"]).exists() and not Path(seen["cwd"]).exists()
    assert config.read_text() == original
    assert sum(cmd[1] == "exec" for cmd, _ in calls) == 1
    assert 0 < calls[-1][1]["timeout"] <= 17


@pytest.mark.parametrize("supported,validation", [(False, 0), (True, 1)])
def test_unsupported_cli_falls_back_before_the_single_model_call(monkeypatch, supported, validation):
    calls = _cli(monkeypatch, supported=supported, validation=validation)
    # Codex's output_tokens already includes reasoning_output_tokens:
    # 1000*1 + 2000*0.05 + 400*1.25 + 200*5 = 2600.
    assert sidecall.codex_call("Reply OK", model="gpt-6.1-sol") == ("OK", 2600)
    command = next(cmd for cmd, _ in calls if cmd[1] == "exec")
    assert _overrides(command) == []
    assert command[command.index("-m") + 1] == "gpt-6.1-sol"
    assert sum(cmd[1] == "exec" for cmd, _ in calls) == 1


def test_lean_call_prices_all_reported_usage_buckets(monkeypatch):
    _cli(monkeypatch)
    assert sidecall.codex_call("Reply OK", model="gpt-6.1-sol") == ("OK", 2600)


def test_a_server_name_that_is_no_bare_key_stays_on_and_the_rest_stay_lean(monkeypatch):
    calls = _cli(monkeypatch, servers=[{"name": "acme.db", "enabled": True},
                                       {"name": "plain", "enabled": True}])
    assert sidecall.codex_call("Reply OK")[0] == "OK"
    overrides = _overrides(next(cmd for cmd, _ in calls if cmd[1] == "exec"))
    assert "mcp_servers.plain.enabled=false" in overrides
    assert "features.shell_tool=false" in overrides
    assert not any("acme" in x for x in overrides)


def test_model_failure_is_not_retried_and_is_reported(monkeypatch):
    noted = []
    monkeypatch.setattr(sidecall, "_no_reply", lambda host, out: noted.append((host, out.returncode)))
    calls = _cli(monkeypatch, infer=lambda cmd, kwargs: subprocess.CompletedProcess(
        cmd, 1, stdout="", stderr="Not logged in"))
    assert sidecall.codex_call("Reply OK") == ("", None)
    assert noted == [("codex", 1)]
    assert sum(cmd[1] == "exec" for cmd, _ in calls) == 1


def test_timeout_removes_temporary_instructions_and_is_not_retried(monkeypatch):
    directories = []

    def infer(cmd, kwargs):
        directories.append(kwargs["cwd"])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    calls = _cli(monkeypatch, infer=infer)
    with pytest.raises(subprocess.TimeoutExpired):
        sidecall.codex_call("Reply OK", timeout=1)
    assert all(not os.path.exists(p) for p in directories)
    assert sum(cmd[1] == "exec" for cmd, _ in calls) == 1


def test_probes_get_a_quarter_of_the_budget_and_a_slow_one_falls_back(monkeypatch):
    now = [0]
    monkeypatch.setattr(sidecall.time, "monotonic", lambda: now[0])
    calls = _cli(monkeypatch)
    original = sidecall.subprocess.run

    def elapsed(cmd, **kwargs):
        now[0] += 2
        return original(cmd, **kwargs)

    monkeypatch.setattr(sidecall.subprocess, "run", elapsed)
    # 12s budget: the probes may use 3s; two take 4s, the third is not started.
    assert sidecall.codex_call("Reply OK", timeout=12)[0] == "OK"
    exec_cmd, exec_kwargs = calls[-1]
    assert exec_cmd[1] == "exec" and _overrides(exec_cmd) == []
    assert exec_kwargs["timeout"] == 8
    assert not os.path.exists(sidecall._lean_cache_path(os.environ))   # a timeout is not kept


def test_a_probe_that_times_out_leaves_the_model_call_the_rest(monkeypatch):
    now = [0]
    monkeypatch.setattr(sidecall.time, "monotonic", lambda: now[0])
    commands = []

    def run(cmd, **kwargs):
        commands.append((cmd, kwargs["timeout"]))
        if cmd[1] == "exec":
            return subprocess.CompletedProcess(cmd, 0, stdout=_reply(), stderr="")
        now[0] += kwargs["timeout"]
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(sidecall.subprocess, "run", run)
    assert sidecall.codex_call("Reply OK", timeout=1)[0] == "OK"
    assert [c[1] for c, _ in commands] == ["app-server", "exec"]
    assert commands[-1][1] == pytest.approx(0.75)


def test_the_probes_run_once_and_again_after_the_config_changes(monkeypatch, tmp_path):
    home = tmp_path / "codex"
    home.mkdir()
    config = home / "config.toml"
    config.write_text('model = "a"\n')
    monkeypatch.setenv("CODEX_HOME", str(home))
    calls = _cli(monkeypatch)
    for _ in range(3):
        assert sidecall.codex_call("Reply OK")[0] == "OK"
    probes = [cmd for cmd, _ in calls if cmd[1] != "exec"]
    execs = [cmd for cmd, _ in calls if cmd[1] == "exec"]
    assert len(probes) == 4 and len(execs) == 3
    assert all("features.shell_tool=false" in _overrides(cmd) for cmd in execs)
    paths = {json.loads(next(x.split("=", 1)[1] for x in _overrides(cmd)
                             if x.startswith("model_instructions_file="))) for cmd in execs}
    assert len(paths) == 3        # each call writes its own instructions file
    config.write_text('model = "b"\n[mcp_servers.new]\ncommand = "x"\n')
    calls.clear()
    assert sidecall.codex_call("Reply OK")[0] == "OK"
    assert sum(cmd[1] != "exec" for cmd, _ in calls) == 4


def test_a_cli_without_the_overrides_is_noted_once_and_not_probed_again(monkeypatch, tmp_path):
    calls = _cli(monkeypatch, supported=False)
    for _ in range(3):
        assert sidecall.codex_call("Reply OK")[0] == "OK"
    assert sum(cmd[1] != "exec" for cmd, _ in calls) == 1
    assert all(_overrides(cmd) == [] for cmd, _ in calls if cmd[1] == "exec")
    log = (tmp_path / "te-state" / "errors.log").read_text()
    assert log.count("lean overrides unavailable") == 1


def test_probe_diagnostics_are_not_printed_or_forwarded_to_model(monkeypatch, capsys):
    calls = _cli(monkeypatch)
    original = sidecall.subprocess.run

    def failed_validation(cmd, **kwargs):
        if cmd[1:4] == ["app-server", "--strict-config", "--print-startup-config"]:
            return subprocess.CompletedProcess(cmd, 1, stdout='{"detail":"private-config"}',
                                               stderr="private-diagnostic")
        return original(cmd, **kwargs)

    monkeypatch.setattr(sidecall.subprocess, "run", failed_validation)
    assert sidecall.codex_call("Reply OK")[0] == "OK"
    command = next(cmd for cmd, _ in calls if cmd[1] == "exec")
    assert command[-1] == "Reply OK" and _overrides(command) == []
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_skill_discovery_handles_symlinks_without_revisiting_cycles(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path / "codex"
    root = home / "skills"
    skill = root / "example" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("Example skill")
    try:
        (root / "alias").symlink_to(skill.parent, target_is_directory=True)
        (skill.parent / "cycle").symlink_to(root, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlink unavailable: {error}")
    assert sidecall._codex_skill_paths({"CODEX_HOME": str(home)}) == [os.path.realpath(skill)]


def test_a_failed_probe_is_remembered_for_an_hour_not_a_day(monkeypatch, tmp_path):
    now = [1_000_000.0]
    monkeypatch.setattr(sidecall.time, "time", lambda: now[0])
    calls = _cli(monkeypatch, validation=1)          # the strict check fails once...
    assert sidecall.codex_call("Reply OK")[0] == "OK"
    calls2 = _cli(monkeypatch)                       # ...then the CLI is healthy
    assert sidecall.codex_call("Reply OK")[0] == "OK"
    assert all(cmd[1] == "exec" for cmd, _ in calls2)          # still remembered
    now[0] += sidecall.LEAN_FAILURE_TTL_S + 1
    calls2.clear()
    assert sidecall.codex_call("Reply OK")[0] == "OK"
    exec_cmd = next(cmd for cmd, _ in calls2 if cmd[1] == "exec")
    assert "features.shell_tool=false" in _overrides(exec_cmd)
    log = (tmp_path / "te-state" / "errors.log").read_text()
    assert log.count("strict config check failed") == 1
