# Plugin runtime

What the plugin's hooks and the `te` command run. The agent launches itself; this package runs
only when the agent calls a hook, each call a fresh process, so what is learned lives on disk and
every handler returns fast and fails open.

What happens at each hook, and how each agent was verified to behave, is in
[`docs/PLUGIN.md`](../../docs/PLUGIN.md); `controller.py` implements it.

| Module | |
|---|---|
| `hook.py`, `cli.py` | entry points: the hook dispatcher and `te` |
| `controller.py` | what happens at each hook |
| `hosts.py` | per-agent hook payloads and outputs (Claude Code, Codex, Copilot CLI, Pi, opencode, Cursor, Hermes Agent) |
| `fold.py` | a finished session through `PrefixStage` and `ToolingStage` |
| `history.py` | `te history import`: a repository's Claude Code sessions from before the plugin, folded once, oldest first, to learn from |
| `denylist.py` | writing the deny list into each agent's settings (by itself under `auto`, on `toolprune apply` under `propose`), and taking it back |
| `toolcheck.py` | asking the agent CLIs what a session loads, and what a deny list removed |
| `config.py` | settings, their sources, and the earlier names they are still read under |
| `context.py`, `paths.py`, `store.py` | where state lives, which repository a session is in, locked atomic JSON |
| `repos.py` | which repository's state a session belongs to over time: session pins, `te repos`, `repos migrate` and `merge` |
| `adapter.py` | the `DomainAdapter` for a real repository |
| `accounting.py` | the session ledger |
| `feedback.py` | `te feedback`: the counts-only summary, sending it with the person's answers (or a filled-in form link), and when and how the plugin asks: a turn continued for the model to ask, the questions for Pi's dialogs, or a session-start line |
| `sidecall.py`, `judge.py` | the plugin's model calls (the loop guard's judge, micro-skills' proposer) through the agent's own CLI, off the hook's critical path |
| `repomap.py`, `repomap_gen.py` | the opt-in repository map |
| `probe.py` | `te --host copilot probe`: the plugin end to end in real Copilot sessions |

The installable plugin directory -- manifests, hook files and launchers -- is `plugin/` at the
repository root; see `plugin/README.md` there and `docs/PLUGIN.md`.

Codex optimizer side calls keep the user's provider, authentication, model, and Codex home.
When the installed CLI validates the configuration offline, per-call overrides replace the
base instructions with a short text-helper prompt and suppress project documents, discovered
skills, supported tool features, plugins/apps, and MCP servers. Temporary instructions are
removed after the call; user settings and interactive sessions are not edited. Compatibility
probes use at most a quarter of the caller's timeout and their answer is remembered per CLI
binary, Codex config and skill set (`hosts/codex/lean-sidecall.json` under the state root;
a day, or an hour after a failed probe); a
CLI that cannot take the overrides is noted once in errors.log. A failed paid call is never
retried. An MCP server whose name is not a bare TOML key stays on.
Unsupported CLI/configuration combinations use the previous invocation. Native tool schemas
without a supported toggle may remain; this is lean context, not a universal no-tools API.
