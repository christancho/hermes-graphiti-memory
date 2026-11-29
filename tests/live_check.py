"""Live check against a real Graphiti MCP server. Usage:
    GRAPHITI_MCP_URL=https://memory.example.com/mcp python -m tests.live_check
Writes to a throwaway group (graphiti-plugin-livecheck) and clears it at the end.
Fact capture calls Hermes's auxiliary model (task graphiti_extract), so run it with Hermes's python and
HERMES_HOME pointing at a configured profile.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from tests.helpers import load_plugin

plugin = load_plugin()
from graphiti_plugin_under_test.mcp_client import GraphitiMCPClient  # noqa: E402

URL = os.environ.get("GRAPHITI_MCP_URL") or sys.exit("set GRAPHITI_MCP_URL")
GROUP = "graphiti-plugin-livecheck"

with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    (home / "graphiti.json").write_text(json.dumps({"url": URL, "group_id": GROUP, "shared_groups": [],
                                                    "use_env_proxy": os.environ.get("USE_ENV_PROXY", "1") == "1"}))
    p = plugin.GraphitiMemoryProvider()
    p.initialize("live-1", hermes_home=str(home), platform="cli")
    print("status:", p._client.status().get("message"))
    print("remember:", json.loads(p.handle_tool_call("graphiti_remember", {
        "name": "livecheck", "content": "The livecheck service for the Graphiti plugin runs on host orion since November 24, 2026."})))
    # facts mode: one turn with a tool result -> extractor (Hermes auxiliary model) -> verified facts
    turn = [{"role": "user", "content": "Where do the nightly backups go now?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": "cat /etc/backup.conf"})}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": "target=nas-vega:/backups\nschedule=02:00\nretention_days=14"},
            {"role": "assistant", "content": "Nightly backups go to the NAS vega at 02:00, kept 14 days."}]
    p.sync_turn(turn[0]["content"], turn[-1]["content"], session_id="live-1", messages=turn)
    p.shutdown()
    t0, block = time.time(), ""
    while time.time() - t0 < 300 and not ("orion" in block.lower() and "vega" in block.lower()):
        time.sleep(10)
        block = p.prefetch(f"where do the livecheck service and backups run? ({int(time.time())})")
    print(f"recall after {int(time.time() - t0)}s (count={p.recall_status().count if p.recall_status() else 0}):\n{block}")
    ok = "orion" in block.lower() and "vega" in block.lower()
    c = GraphitiMCPClient(URL, use_env_proxy=os.environ.get("USE_ENV_PROXY", "1") == "1")
    print("cleanup:", c.call_tool("clear_graph", {"group_ids": [GROUP]}))
    print("LIVE CHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)
