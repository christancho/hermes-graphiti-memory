# hermes-graphiti-memory

Long-term memory for [Hermes Agent](https://github.com/NousResearch/hermes-agent), stored in a **self-hosted [Graphiti](https://github.com/getzep/graphiti) knowledge graph** and reached through Graphiti's MCP server.

The graph database (FalkorDB or Neo4j) and the extraction LLM key stay on your server. Hermes only needs the MCP URL. The plugin has **no Python dependencies**: it uses the standard library only.

```
Hermes profile ──HTTP (MCP)──▶ Graphiti MCP server ──▶ FalkorDB / Neo4j
  recall / capture / tools         entity + fact extraction (LLM)
```

## What it does

| Hook | Behavior |
|---|---|
| **Recall** (before each turn) | Searches the profile's group plus shared groups for facts related to your message and injects the top results. Time-boxed (default 2 s) and skipped for trivial prompts ("ok", "thanks", slash commands). |
| **Capture** (default: `facts`) | After each turn, a small model distills **only that turn** (your message, the tools the agent ran and their results, its reply) into 0–5 verified facts, which are written right away, so other sessions can use them while this one is still open. Guesses, shopping research and chit-chat are dropped; most turns produce nothing. Subagents are skipped. |
| **Mirror** | Writes to Hermes's built-in memory (`MEMORY.md` / `USER.md`) are copied into the profile's group (`USER.md` entries go to the first shared group only if you configured one). |
| **Tools** | `graphiti_search` (facts or entities, scope own / shared / all) and `graphiti_remember`. There are **no delete tools**, so a model can't wipe memory. |

### Groups

Each Hermes profile gets its own Graphiti group, named after the profile (the `default` profile maps to `hermes`). **By default profiles are kept separate**, as Hermes keeps them: a profile only reads and writes its own group.

Sharing is opt-in. Set `shared_groups` (e.g. `["main"]`) in each profile that should take part: those profiles then also **read** the shared groups, and write to them only on purpose (`graphiti_remember` with `shared: true`, or a mirrored `USER.md` entry). That gives several bots one common memory of you plus their own working knowledge. Anything in a shared group is readable by every profile that lists it.

## Requirements

- Hermes Agent 0.23.4 or newer (declared as `requires_hermes` in `plugin.yaml`).
- A Graphiti MCP server reachable over Streamable HTTP, e.g. `mcp_server/docker/docker-compose-falkordb.yml` from the Graphiti repo. Use an image that persists data (FalkorDB with `appendonly yes`): see [getzep/graphiti#2117](https://github.com/getzep/graphiti/issues/2117).

## Install

```bash
hermes plugins install christancho/hermes-graphiti-memory
hermes memory setup          # pick "graphiti", enter the MCP URL
hermes memory status         # Provider: graphiti, Status: available ✓
```

Per profile: `hermes -p <profile> memory setup`. Restart the gateway (or start a new session) to activate it.

If you already added the same server under `mcp_servers:`, remove that entry (`hermes mcp remove <name>`). Otherwise the model sees two sets of memory tools.

> **Don't name an MCP server `memory`.** That name collides with Hermes's built-in `memory` toolset. If the server is disabled, Hermes drops the whole `memory` toolset, which removes the built-in memory tool **and** this provider's tools (the log says `the 'memory' toolset is gated off`). Remove the entry, or name it e.g. `graphiti`.

### How fact capture works

- **Only what's new.** The plugin remembers how far into each session it has read. A turn is never re-sent, and a session resumed after days starts from its newest message, not the top.
- **Verified only.** A fact counts when a tool result in the turn shows it, or you stated it. The agent's guesses, plans and "probably"s are left out.
- **Durable only.** Facts about your own systems, decisions and their reasons, root causes, your preferences, tracked work. Not things a web search finds again (specs, prices, listings) or errands still in progress.
- **No repeats.** The facts recalled for the turn are passed to the extractor as already known.
- **Secrets.** Hermes masks secrets before a provider sees the turn, and the plugin also drops any fact that looks like a credential.
- **Where it runs.** Extraction uses a Hermes auxiliary model (`auxiliary.graphiti_extract`), so the model and its key stay in your Hermes config. Tool output goes to that model, never to Graphiti; Graphiti only receives the resulting facts.

**Pick a small model for extraction.** Left on `auto`, it uses your main chat model. In `config.yaml`:

```yaml
auxiliary:
  graphiti_extract:
    provider: anthropic        # or openrouter, openai, a local endpoint…
    model: claude-haiku-4-5
```

The older raw-transcript modes are still there: `session_end` (one episode per session, when the session really ends for Hermes) and `turn` (one raw episode per turn).

## Configuration

`$HERMES_HOME/graphiti.json` (written by `hermes memory setup`; edit for the advanced keys):

```json
{
  "url": "https://memory.example.com/mcp",
  "group_id": "",
  "shared_groups": [],
  "recall": true,
  "recall_max_facts": 8,
  "recall_budget_seconds": 2.0,
  "capture": "facts",
  "facts_max_per_turn": 5,
  "facts_turn_max_chars": 12000,
  "facts_tool_max_chars": 1500,
  "mirror_builtin": true,
  "use_env_proxy": true,
  "timeout_seconds": 30
}
```

| Key | Default | Meaning |
|---|---|---|
| `url` | — | Graphiti MCP endpoint. Use `/mcp` **without** a trailing slash: Graphiti redirects `/mcp/` to plain http. `GRAPHITI_MCP_URL` overrides it. |
| `group_id` | profile name | This profile's group (`default` profile → `hermes`). |
| `shared_groups` | `[]` | Opt-in groups shared by the profiles that list them (read by each; `USER.md` mirrors go to the first). Empty keeps the profile private. |
| `capture` | `facts` | `facts` (verified facts after each turn), `session_end` (raw transcript at session end), `turn` (raw text of every turn), or `off`. |
| `facts_max_per_turn` | `5` | Cap on facts saved from one turn. |
| `facts_turn_max_chars` | `12000` | How much of one turn the extractor reads (start and end kept). |
| `facts_tool_max_chars` | `1500` | How much of each tool result the extractor reads. |
| `recall_budget_seconds` | `2.0` | Maximum time a turn waits for recall before going on without it. |
| `mirror_builtin` | `true` | Copy built-in memory writes into the graph. |
| `use_env_proxy` | `true` | Honor `HTTPS_PROXY` (e.g. a credential-injecting proxy). Set `false` for direct LAN access. |

Secrets: `GRAPHITI_MCP_TOKEN` (optional), sent as `Authorization: Bearer …`, goes in `$HERMES_HOME/.env`. Graphiti's MCP server has no authentication of its own, so put a reverse proxy that checks a token (or an identity-aware proxy) in front of it if it's reachable by anything other than your agents.

## Privacy and cost

**Disclosure.** The plugin talks only to the Graphiti MCP server URL you configure (and through `HTTPS_PROXY` if `use_env_proxy` is on). It runs short-lived background threads for recall and writes; nothing keeps running after a session ends. Redirects are followed only within the configured server's scheme, host and port, so the token is never sent to another host or over plain http. It reads only its own `$HERMES_HOME/graphiti.json`; the optional bearer token is read through Hermes's secret route (`GRAPHITI_MCP_TOKEN`), never from a file. It runs no shell commands, stores no credentials and sends no telemetry.

- **What leaves Hermes:** distilled facts (in `facts` mode), `graphiti_remember` content and mirrored built-in memory entries. Raw tool output is never sent to Graphiti: in `facts` mode it goes only to the extraction model you configured in Hermes. The legacy `session_end`/`turn` modes send user and assistant text. Hermes masks recognizable secrets before handing anything to a memory provider.
- **What leaves your server:** Graphiti sends every episode to its configured LLM and embedding provider for extraction. Use a local model (e.g. via an OpenAI-compatible endpoint) if memories must not leave your network.
- **Cost:** each episode triggers several LLM calls on the server. In `facts` mode a turn costs one short call to your extraction model (skipped for trivial turns without tool use), and an episode is written only when the turn produced facts.

## Development

```bash
python -m unittest                              # stubs Hermes if it isn't installed
HERMES_AGENT_DIR=~/.hermes/hermes-agent <hermes-venv-python> -m unittest   # also runs the MemoryManager test
GRAPHITI_MCP_URL=https://memory.example.com/mcp python -m tests.live_check  # real server, throwaway group
```

The tests start a fake Graphiti MCP server (JSON and SSE replies, session expiry) and cover recall, capture, mirroring, tools, config and Hermes's `MemoryManager` lifecycle.

## License

MIT
