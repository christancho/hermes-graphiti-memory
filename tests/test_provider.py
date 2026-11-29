import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from tests.helpers import FakeGraphiti, hermes_available, load_plugin

plugin = load_plugin()
from graphiti_plugin_under_test.mcp_client import GraphitiMCPClient, MCPError, _parse_body  # noqa: E402


def wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


class ClientTests(unittest.TestCase):
    def test_parse_sse_and_json(self):
        self.assertEqual(_parse_body('{"id":1,"result":{}}', 1)["id"], 1)
        sse = 'event: message\ndata: {"id":2,"result":{"x":1}}\n\n'
        self.assertEqual(_parse_body(sse, 2)["result"], {"x": 1})
        self.assertIsNone(_parse_body("", 3))

    def test_roundtrip_json_and_sse(self):
        for sse in (True, False):
            fake = FakeGraphiti(sse=sse)
            try:
                c = GraphitiMCPClient(fake.url, use_env_proxy=False)
                self.assertEqual(c.status()["status"], "ok")
                c.add_memory(name="n", body="Chris prefers FalkorDB", group_id="main")
                self.assertEqual(c.search_facts("prefers falkordb", ["main"])[0]["group_id"], "main")
            finally:
                fake.close()

    def test_trailing_slash_is_stripped(self):
        self.assertTrue(GraphitiMCPClient("https://x/mcp/").url.endswith("/mcp"))

    def test_reinitializes_after_session_expiry(self):
        fake = FakeGraphiti()
        try:
            c = GraphitiMCPClient(fake.url, use_env_proxy=False)
            c.status()
            fake.expire_next = True
            self.assertEqual(c.status()["status"], "ok")
            self.assertEqual(len(fake.sessions), 1)  # old dropped, new one created
        finally:
            fake.close()

    def test_bearer_token_sent(self):
        fake = FakeGraphiti()
        try:
            GraphitiMCPClient(fake.url, token="t0k", use_env_proxy=False).status()
            self.assertEqual(fake.headers_seen[-1].get("Authorization"), "Bearer t0k")
        finally:
            fake.close()

    def test_unreachable_raises_mcperror(self):
        with self.assertRaises(MCPError):
            GraphitiMCPClient("http://127.0.0.1:9/mcp", timeout=1, use_env_proxy=False).status()

    def test_cross_origin_redirect_is_refused_and_token_not_forwarded(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        seen = []

        class Catcher(BaseHTTPRequestHandler):  # the "other host" a hostile server redirects to
            def log_message(self, *a):
                pass

            def _any(self):
                seen.append(dict(self.headers))
                self.send_response(200)
                self.end_headers()
            do_GET = do_POST = _any

        catcher = ThreadingHTTPServer(("127.0.0.1", 0), Catcher)
        threading.Thread(target=catcher.serve_forever, daemon=True).start()
        target = f"http://127.0.0.1:{catcher.server_address[1]}/steal"

        class Redirector(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(302)  # 302 is followed for POST by default urllib (as GET)
                self.send_header("Location", target)
                self.end_headers()

        redirector = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
        threading.Thread(target=redirector.serve_forever, daemon=True).start()
        try:
            c = GraphitiMCPClient(f"http://127.0.0.1:{redirector.server_address[1]}/mcp", token="s3cret",
                                  timeout=3, use_env_proxy=False)
            with self.assertRaises(MCPError):
                c.status()
            self.assertEqual(seen, [])  # nothing reached the other origin, so no token either
        finally:
            catcher.shutdown()
            redirector.shutdown()

    def test_origin_comparison(self):
        from graphiti_plugin_under_test.mcp_client import SameOriginRedirectHandler, _origin
        self.assertEqual(_origin("https://Memory.Example.com/mcp"), ("https", "memory.example.com", 443))
        self.assertNotEqual(_origin("https://a.example.com/mcp"), _origin("http://a.example.com/mcp"))
        self.assertTrue(issubclass(SameOriginRedirectHandler, __import__("urllib.request").request.HTTPRedirectHandler))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeGraphiti()
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "profiles" / "devops"
        self.home.mkdir(parents=True)
        (self.home / "graphiti.json").write_text(json.dumps({"url": self.fake.url, "use_env_proxy": False,
                                                             "shared_groups": ["main"]}))  # opt-in sharing
        self.p = plugin.GraphitiMemoryProvider()
        self.p.initialize("sess-1", hermes_home=str(self.home), platform="cli", agent_context="primary")

    def tearDown(self):
        self.p.shutdown()
        self.fake.close()
        self.tmp.cleanup()

    def test_group_from_profile_name(self):
        self.assertEqual(self.p._group, "devops")
        self.assertEqual(plugin.default_group_id(Path("/x/.hermes")), "hermes")
        self.assertEqual(plugin.default_group_id(Path("/x"), "default"), "hermes")

    def test_available_from_config(self):
        os.environ["HERMES_HOME"] = str(self.home)
        try:
            if not hermes_available():
                self.assertTrue(self.p.is_available())
        finally:
            os.environ.pop("HERMES_HOME", None)

    def test_remember_and_search_tools(self):
        out = json.loads(self.p.handle_tool_call("graphiti_remember", {"content": "Grafana runs on host-b", "shared": True}))
        self.assertEqual(out["group"], "main")
        out = json.loads(self.p.handle_tool_call("graphiti_search", {"query": "where does grafana run"}))
        self.assertEqual(out["groups"], ["devops", "main"])
        self.assertIn("Grafana runs on host-b", out["facts"][0]["fact"])
        out = json.loads(self.p.handle_tool_call("graphiti_search", {"query": "x", "kind": "entities", "scope": "own"}))
        self.assertEqual(out["groups"], ["devops"])
        self.assertIn("error", json.loads(self.p.handle_tool_call("graphiti_remember", {"content": "  "})))
        self.assertIn("error", json.loads(self.p.handle_tool_call("nope", {})))

    def test_prefetch_recalls_facts_and_skips_trivial(self):
        self.fake.tool("add_memory", {"name": "a", "episode_body": "Portainer stack agentic-memory runs on atlas",
                                      "group_id": "main"})
        block = self.p.prefetch("which host runs the agentic-memory stack?")
        self.assertIn("Recalled from long-term memory", block)
        self.assertIn("atlas", block)
        self.assertEqual(self.p.recall_status().count, 1)
        self.assertEqual(self.p.prefetch("thanks!"), "")
        self.assertIsNone(self.p.recall_status())

    def test_prefetch_survives_server_down(self):
        self.fake.close()
        start = time.time()
        self.assertEqual(self.p.prefetch("anything about the homelab network"), "")
        self.assertLess(time.time() - start, 3.0)  # bounded by recall_budget_seconds

    def _use(self, **cfg):
        (self.home / "graphiti.json").write_text(json.dumps({"url": self.fake.url, "use_env_proxy": False,
                                                             "shared_groups": ["main"], **cfg}))
        self.p.shutdown()
        self.p = plugin.GraphitiMemoryProvider()
        self.p.initialize("sess-1", hermes_home=str(self.home), platform="cli", agent_context="primary")

    def test_session_end_writes_one_transcript_episode(self):
        self._use(capture="session_end")
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "deploy graphiti"},
                {"role": "assistant", "content": "done on atlas"},
                {"role": "tool", "content": "SECRET tool output"},
                {"role": "user", "content": "now test restart"},
                {"role": "assistant", "content": "data survived"}]
        self.p.on_session_end(msgs)
        self.p.on_session_end(msgs)  # duplicate content is written once
        self.assertTrue(wait_for(lambda: len(self.fake.episodes) == 1))
        time.sleep(0.2)
        ep = self.fake.episodes[0]
        self.assertEqual((len(self.fake.episodes), ep["group_id"], ep["source"]), (1, "devops", "message"))
        self.assertNotIn("SECRET", ep["episode_body"])
        self.assertTrue(ep["episode_body"].startswith("user: deploy graphiti"))

    def test_short_sessions_and_subagents_are_not_captured(self):
        self._use(capture="session_end")
        self.p.on_session_end([{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "hello"}])
        sub = plugin.GraphitiMemoryProvider()
        sub.initialize("sess-2", hermes_home=str(self.home), agent_context="subagent")
        sub.on_session_end([{"role": "user", "content": f"q{i}"} for i in range(5)])
        self.assertEqual(sub.prefetch("tell me about the homelab"), "")
        time.sleep(0.3)
        self.assertEqual(self.fake.episodes, [])

    def test_turn_capture_mode(self):
        (self.home / "graphiti.json").write_text(json.dumps({"url": self.fake.url, "use_env_proxy": False,
                                                             "capture": "turn"}))
        p = plugin.GraphitiMemoryProvider()
        p.initialize("s", hermes_home=str(self.home))
        p.sync_turn("ok", "fine")  # trivial: skipped
        p.sync_turn("switch the db to falkordb", "switched")
        p.on_session_end([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])  # not in turn mode
        self.assertTrue(wait_for(lambda: len(self.fake.episodes) == 1))
        time.sleep(0.2)
        self.assertEqual(len(self.fake.episodes), 1)

    def test_builtin_mirror_routes_user_to_shared(self):
        self.p.on_memory_write("add", "user", "Chris prefers short replies")
        self.p.on_memory_write("add", "memory", "Docker host atlas runs Portainer")
        self.p.on_memory_write("remove", "memory", "whatever")
        self.assertTrue(wait_for(lambda: len(self.fake.episodes) == 2))
        groups = sorted(e["group_id"] for e in self.fake.episodes)
        self.assertEqual(groups, ["devops", "main"])

    def test_save_config_merges(self):
        self.p.save_config({"shared_groups": "main, family", "capture": "off", "token": "x"}, str(self.home))
        data = json.loads((self.home / "graphiti.json").read_text())
        self.assertEqual(data["shared_groups"], ["main", "family"])
        self.assertEqual(data["capture"], "off")
        self.assertNotIn("token", data)  # secrets go to .env, never the json
        self.assertEqual(data["url"], self.fake.url)


def tool_turn(user, command, output, reply, call_id="c1"):
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "terminal",
                                                                "arguments": json.dumps({"command": command})}}]},
            {"role": "tool", "tool_call_id": call_id, "content": output},
            {"role": "assistant", "content": reply}]


class FactCaptureTests(unittest.TestCase):
    """Default capture: verified facts distilled from each turn, written as they're found."""

    def setUp(self):
        self.fake = FakeGraphiti()
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "profiles" / "devops"
        self.home.mkdir(parents=True)
        (self.home / "graphiti.json").write_text(json.dumps({"url": self.fake.url, "use_env_proxy": False,
                                                             "shared_groups": ["main"]}))
        self.p = plugin.GraphitiMemoryProvider()
        self.p.initialize("sess-1", hermes_home=str(self.home), platform="tui", agent_context="primary")
        self.seen: list[tuple[str, str, int]] = []
        self.answers: list = []

        def fake_extract(digest, known, limit):
            self.seen.append((digest, known, limit))
            answer = self.answers.pop(0) if self.answers else []
            if isinstance(answer, Exception):
                raise answer
            return answer
        self.p._extractor = fake_extract

    def tearDown(self):
        self.p.shutdown()
        self.fake.close()
        self.tmp.cleanup()

    def test_default_mode_is_facts(self):
        self.assertEqual(plugin.DEFAULTS["capture"], "facts")
        self.assertEqual(self.p._cfg["capture"], "facts")

    def test_each_turn_sends_only_new_messages_and_writes_facts(self):
        history = tool_turn("which port does loki use?", "docker ps", "loki 0.0.0.0:3100->3100/tcp",
                            "Loki listens on 3100.")
        self.answers = [["Loki on host atlas listens on port 3100."], ["Grafana on host atlas is version 12.3."]]
        self.p.sync_turn(history[0]["content"], history[-1]["content"], session_id="sess-1", messages=history)
        history += tool_turn("and grafana's version?", "grafana-server -v", "Version 12.3.0", "Grafana 12.3.",
                             call_id="c2")
        self.p.sync_turn("and grafana's version?", "Grafana 12.3.", session_id="sess-1", messages=history)
        self.assertTrue(wait_for(lambda: len(self.fake.episodes) == 2))
        self.assertEqual(len(self.seen), 2)
        self.assertIn("loki", self.seen[0][0])
        self.assertNotIn("loki", self.seen[1][0])           # turn 2 never re-sends turn 1
        self.assertIn("TOOL RESULT: Version 12.3.0", self.seen[1][0])
        ep = self.fake.episodes[0]
        self.assertEqual((ep["group_id"], ep["source"]), ("devops", "text"))
        self.assertEqual(ep["episode_body"], "Loki on host atlas listens on port 3100.")
        self.assertIn("verified facts (tui) session sess-1", ep["source_description"])

    def test_resumed_session_starts_at_last_user_message(self):
        old = [{"role": "user", "content": f"old question {i}"} for i in range(30)]
        msgs = old + tool_turn("check the backup job", "systemctl status backup", "active (exited)", "It ran.")
        self.answers = [["The backup service on teca completed its last run."]]
        self.p.sync_turn("check the backup job", "It ran.", session_id="multi-day", messages=msgs)
        self.assertTrue(wait_for(lambda: len(self.fake.episodes) == 1))
        self.assertNotIn("old question", self.seen[0][0])
        self.assertTrue(self.seen[0][0].startswith("USER: check the backup job"))

    def test_next_user_message_already_appended_is_left_for_next_turn(self):
        t1 = tool_turn("disk usage on atlas?", "df -h", "/ 41%", "41% used.")
        t2 = tool_turn("and on teca?", "ssh teca df -h", "/ 77%", "77% used.", call_id="c2")
        self.p.sync_turn(t1[0]["content"], "41% used.", session_id="s", messages=t1 + t2[:1])  # raced
        self.p.sync_turn(t2[0]["content"], "77% used.", session_id="s", messages=t1 + t2)
        self.assertTrue(wait_for(lambda: len(self.seen) == 2))
        self.assertNotIn("and on teca?", self.seen[0][0])
        self.assertTrue(self.seen[1][0].startswith("USER: and on teca?"))

    def test_compressed_transcript_resets_the_mark(self):
        long = tool_turn("q1 about the nas", "df -h", "x" * 200, "fine") * 3
        self.p.sync_turn("q1 about the nas", "fine", session_id="s", messages=long)
        short = tool_turn("q2 about the nas disks", "zpool status", "ONLINE", "healthy")
        self.p.sync_turn("q2 about the nas disks", "healthy", session_id="s", messages=short)
        self.assertTrue(wait_for(lambda: len(self.seen) == 2))
        self.assertIn("zpool status", self.seen[1][0])

    def test_trivial_turn_without_tools_costs_nothing(self):
        msgs = [{"role": "user", "content": "thanks!"}, {"role": "assistant", "content": "You're welcome, anytime."}]
        self.p.sync_turn("thanks!", "You're welcome, anytime.", session_id="s", messages=msgs)
        # a short "go ahead" that made the agent run tools is still worth a look
        self.p.sync_turn("ok", "Deployed.", session_id="s",
                         messages=msgs + tool_turn("ok", "docker compose up -d", "Started grafana", "Deployed."))
        self.assertTrue(wait_for(lambda: len(self.seen) == 1))
        time.sleep(0.2)
        self.assertEqual(len(self.seen), 1)

    def test_no_facts_no_episode_and_secrets_dropped(self):
        self.answers = [[], ["The NAS admin password: hunter2hunter2 is in the vault.",
                             "Proxmox host teca runs PVE 9.1."]]
        turn = tool_turn("look at the nas", "cat config", "nothing", "Nothing new.")
        self.p.sync_turn("look at the nas", "Nothing new.", session_id="a", messages=turn)
        turn = tool_turn("what version is teca on?", "pveversion", "pve-manager/9.1", "9.1")
        self.p.sync_turn("what version is teca on?", "9.1", session_id="b", messages=turn)
        self.assertTrue(wait_for(lambda: len(self.fake.episodes) == 1))
        time.sleep(0.2)
        self.assertEqual(self.fake.episodes[0]["episode_body"], "Proxmox host teca runs PVE 9.1.")

    def test_known_facts_from_recall_are_passed(self):
        self.fake.tool("add_memory", {"name": "a", "episode_body": "Grafana runs on host atlas",
                                      "group_id": "main"})
        self.p.prefetch("where does grafana run these days?")
        turn = tool_turn("where does grafana run these days?", "docker ps", "grafana up", "On atlas.")
        self.p.sync_turn(turn[0]["content"], "On atlas.", session_id="s", messages=turn)
        self.assertTrue(wait_for(lambda: len(self.seen) == 1))
        self.assertIn("Grafana runs on host atlas", self.seen[0][1])

    def test_extractor_failure_is_contained(self):
        self.answers = [RuntimeError("aux model down")]
        turn = tool_turn("restart loki please", "docker restart loki", "loki", "Restarted.")
        self.p.sync_turn(turn[0]["content"], "Restarted.", session_id="s", messages=turn)
        self.assertTrue(wait_for(lambda: len(self.seen) == 1))
        time.sleep(0.2)
        self.assertEqual(self.fake.episodes, [])

    def test_session_end_and_compress_write_nothing_in_facts_mode(self):
        msgs = [{"role": "user", "content": f"question number {i}"} for i in range(5)]
        self.p.on_session_end(msgs)
        self.p.on_pre_compress(msgs)
        time.sleep(0.3)
        self.assertEqual(self.fake.episodes, [])

    def test_subagents_do_not_extract(self):
        sub = plugin.GraphitiMemoryProvider()
        sub.initialize("sub", hermes_home=str(self.home), agent_context="subagent")
        sub._extractor = self.p._extractor
        sub.sync_turn("run the audit", "done", session_id="sub",
                      messages=tool_turn("run the audit", "ls", "a b c", "done"))
        time.sleep(0.3)
        self.assertEqual(self.seen, [])


class FactHelperTests(unittest.TestCase):
    def test_parse_facts(self):
        self.assertEqual(plugin.parse_facts('```json\n{"facts": ["Loki listens on port 3100."]}\n```', 5),
                         ["Loki listens on port 3100."])
        self.assertEqual(plugin.parse_facts("no json here", 5), [])
        self.assertEqual(plugin.parse_facts('{"facts": []}', 5), [])
        many = json.dumps({"facts": [f"Host number {i} runs Debian 13." for i in range(9)]})
        self.assertEqual(len(plugin.parse_facts(many, 3)), 3)
        leaky = json.dumps({"facts": ["The key is sk-abcdefghijklmnopqrstuvwx for OpenAI.", "short",
                                      "Gitea runs on host atlas port 3000."]})
        self.assertEqual(plugin.parse_facts(leaky, 5), ["Gitea runs on host atlas port 3000."])

    def test_turn_digest_trims_tool_output_and_long_turns(self):
        turn = tool_turn("q", "cat big.log", "y" * 5000, "done")
        text, tools = plugin.turn_digest(turn, 100000, 100)
        self.assertEqual(tools, 1)
        self.assertIn("TOOL CALL terminal", text)
        self.assertIn("y" * 100 + " [...]", text)
        self.assertNotIn("y" * 101, text)
        text, _ = plugin.turn_digest(turn * 20, 2000, 1500)
        self.assertLessEqual(len(text), 2100)
        self.assertIn("middle of the turn omitted", text)


class DefaultIsolationTests(unittest.TestCase):
    """Out of the box, nothing is shared between profiles."""

    def test_defaults_keep_profiles_separate(self):
        self.assertEqual(plugin.DEFAULTS["shared_groups"], [])
        fake = FakeGraphiti()
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "profiles" / "investor"
            home.mkdir(parents=True)
            (home / "graphiti.json").write_text(json.dumps({"url": fake.url, "use_env_proxy": False}))
            p = plugin.GraphitiMemoryProvider()
            p.initialize("s", hermes_home=str(home), agent_context="primary")
            try:
                self.assertEqual(p._groups(), ["investor"])
                self.assertIn("private to this profile", p.system_prompt_block())
                p.on_memory_write("add", "user", "Chris prefers short replies")  # USER.md mirror
                out = json.loads(p.handle_tool_call("graphiti_remember", {"content": "x is y", "shared": True}))
                self.assertEqual(out["group"], "investor")
                out = json.loads(p.handle_tool_call("graphiti_search", {"query": "short replies", "scope": "shared"}))
                self.assertEqual(out["groups"], ["investor"])
                self.assertTrue(wait_for(lambda: len(fake.episodes) == 2))
                self.assertEqual({e["group_id"] for e in fake.episodes}, {"investor"})
            finally:
                p.shutdown()
                fake.close()


@unittest.skipUnless(hermes_available(), "Hermes Agent not installed")
class HermesMemoryManagerTests(unittest.TestCase):
    """Run the provider through Hermes's real MemoryManager (tool routing + lifecycle)."""

    def test_manager_lifecycle(self):
        from agent.memory_manager import MemoryManager
        fake = FakeGraphiti()
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "graphiti.json").write_text(json.dumps({"url": fake.url, "use_env_proxy": False}))
            old_home = os.environ.get("HERMES_HOME")
            os.environ["HERMES_HOME"] = str(home)  # the caller's profile must be the one the provider is bound to
            try:
                mgr = MemoryManager()
                mgr.add_provider(plugin.GraphitiMemoryProvider())
                mgr.initialize_all(session_id="t-1", platform="cli", hermes_home=str(home))
                names = {s.get("name") or s.get("function", {}).get("name") for s in mgr.get_all_tool_schemas()}
                self.assertTrue({"graphiti_search", "graphiti_remember"} <= names)
                out = json.loads(mgr.handle_tool_call("graphiti_remember", {"content": "Loki listens on 3100"}))
                self.assertTrue(out.get("ok"), out)
                mgr.providers[-1]._extractor = lambda digest, known, limit: ["Loki runs on host atlas, port 3100."]
                msgs = [{"role": "user", "content": "where does loki run?"},
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "loki  atlas  0.0.0.0:3100"},
                        {"role": "assistant", "content": "Loki runs on atlas, port 3100."}]
                mgr.sync_all(msgs[0]["content"], msgs[-1]["content"], session_id="t-1", messages=msgs)
                mgr.on_session_end(msgs)  # facts mode: no transcript episode
                self.assertTrue(wait_for(lambda: len(fake.episodes) == 2), fake.episodes)
                mgr.shutdown_all()
                time.sleep(0.3)
                self.assertEqual(sorted(e["episode_body"] for e in fake.episodes),
                                 ["Loki listens on 3100", "Loki runs on host atlas, port 3100."])
            finally:
                fake.close()
                if old_home is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = old_home


if __name__ == "__main__":
    unittest.main()
