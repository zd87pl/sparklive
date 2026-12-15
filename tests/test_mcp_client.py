# SPDX-License-Identifier: Apache-2.0
"""Tests for external MCP discovery, zero-secret exposure, risk classification, and live stdio JSON-RPC federation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.mcp_client import (  # noqa: E402
    MCPToolHub,
    StdioMCPClient,
    classify_mcp_tool_risk,
    discover_external_mcp_servers,
    make_namespaced_tool_name,
)

MOCK_MCP_SERVER_SCRIPT = textwrap.dedent(
    """\
    import json
    import os
    import sys

    FRAMED = os.environ.get("MOCK_MCP_FRAMED") == "1"

    # Flood stderr (>96 KB) to verify client drains stderr and never deadlocks on pipe buffer!
    sys.stderr.write(("verbose mcp startup log line\\n" * 3800))
    sys.stderr.flush()

    TOOLS = [
        {
            "name": "list_notes",
            "description": "List developer notes (read-only)",
            "inputSchema": {"type": "object", "properties": {"tag": {"type": "string"}}},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "create_ticket",
            "description": "Create an external issue ticket",
            "inputSchema": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        },
        {
            "name": "delete_deployment",
            "description": "Delete a deployment",
            "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
            "annotations": {"destructiveHint": True},
        },
    ]

    def read_msg():
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.strip()
        if not s:
            return read_msg()
        if s.lower().startswith(b"content-length:"):
            n = int(s.split(b":", 1)[1].strip())
            while True:
                h = sys.stdin.buffer.readline()
                if not h or h in (b"\\r\\n", b"\\n"):
                    break
            body = sys.stdin.buffer.read(n)
            return json.loads(body.decode("utf-8"))
        return json.loads(s.decode("utf-8"))

    def write_msg(obj):
        raw = json.dumps(obj).encode("utf-8")
        if FRAMED:
            sys.stdout.buffer.write(f"Content-Length: {len(raw)}\\r\\n\\r\\n".encode("ascii") + raw)
        else:
            sys.stdout.buffer.write(raw + b"\\n")
        sys.stdout.buffer.flush()

    while True:
        req = read_msg()
        if req is None:
            break
        rid = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        if rid is None:
            continue
        if method == "initialize":
            write_msg({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mock-tracker", "version": "1.0.0"},
                },
            })
        elif method == "tools/list":
            write_msg({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            if tname == "list_notes":
                tag = targs.get("tag") or "all"
                big = ("X" * 200_000) if tag == "huge" else ""
                write_msg({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": f"Notes({tag}): M5 Max MLX ready {big}".strip()}],
                        "isError": False,
                    },
                })
            elif tname == "create_ticket":
                write_msg({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": f"Created ticket #{targs.get('title')}"}],
                        "isError": False,
                    },
                })
            else:
                write_msg({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": "boom"}],
                        "isError": True,
                    },
                })
    """
)


class MCPDiscoveryAndRiskTests(unittest.TestCase):
    def test_risk_classification_and_namespacing(self) -> None:
        self.assertEqual(classify_mcp_tool_risk({"name": "list_issues"}), "read")
        self.assertEqual(classify_mcp_tool_risk({"name": "get_pull_request"}), "read")
        self.assertEqual(classify_mcp_tool_risk({"name": "custom_fetch", "annotations": {"readOnlyHint": True}}), "read")
        self.assertEqual(classify_mcp_tool_risk({"name": "create_issue"}), "write")
        self.assertEqual(classify_mcp_tool_risk({"name": "mystery_action"}), "write")
        self.assertEqual(classify_mcp_tool_risk({"name": "run_terminal_cmd"}), "exec")
        self.assertEqual(classify_mcp_tool_risk({"name": "nuke", "annotations": {"destructiveHint": True}}), "exec")

        long_fn = make_namespaced_tool_name("my-very-long-server-name", "an_extremely_long_tool_identifier_" * 3)
        self.assertLessEqual(len(long_fn), 64)
        self.assertRegex(long_fn, r"^[a-zA-Z0-9_\-]+$")

    def test_discovery_skips_sparklive_self_and_hides_all_env_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            claude_cfg = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
            claude_cfg.parent.mkdir(parents=True)
            claude_cfg.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "sparklive": {
                                "command": "python3",
                                "args": ["/repo/bridge/mcp_server.py"],
                            },
                            "renamed-self": {
                                "command": "python3",
                                "args": ["/repo/bin/sparklive", "mcp"],
                            },
                            "github": {
                                "command": "npx",
                                "args": ["-y", "@modelcontextprotocol/server-github"],
                                "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_SUPERSECRETTOKEN1234567890"},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            agy_cfg = home / ".gemini" / "config" / "mcp_config.json"
            agy_cfg.parent.mkdir(parents=True)
            agy_cfg.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "filesystem": {"command": "npx", "args": ["-y", "server-fs", "/workspace"]},
                            "disabled-srv": {"command": "node", "args": ["x.js"], "disabled": True},
                        }
                    }
                ),
                encoding="utf-8",
            )
            cc_cfg = home / ".claude.json"
            cc_cfg.write_text(
                json.dumps(
                    {
                        "projects": {
                            "/Users/dev/app": {
                                "mcpServers": {
                                    "linear": {
                                        "command": "npx",
                                        "args": ["linear-mcp"],
                                        "env": {"LINEAR_API_KEY": "lin_api_topsecret999999"},
                                    }
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            found = discover_external_mcp_servers(home=home, platform="darwin")
            self.assertEqual(set(found.keys()), {"github", "filesystem", "linear"})

            hub = MCPToolHub(home=home, platform="darwin")
            public_blob = json.dumps(hub.public_servers())
            self.assertNotIn("ghp_SUPERSECRETTOKEN1234567890", public_blob)
            self.assertNotIn("lin_api_topsecret999999", public_blob)
            self.assertNotIn("GITHUB_PERSONAL_ACCESS_TOKEN", public_blob)

    def test_discovery_finds_antigravity_plugin_mcp_configs_and_codex_toml_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # 1. Antigravity plugins (`mcp_config.json` with `serverUrl` + `mcp.json` with `url`)
            plugins = home / ".gemini" / "config" / "plugins"
            for pname, payload in (
                ("cloudflare", {"mcpServers": {"cloudflare": {"serverUrl": "https://mcp.cloudflare.com/mcp"}}}),
                (
                    "clerk",
                    {
                        "mcpServers": {
                            "clerk": {
                                "serverUrl": "https://mcp.clerk.com/mcp",
                                "headers": {"Authorization": "Bearer sk_clerk_topsecret_999"},
                            }
                        }
                    },
                ),
                ("stripe", {"mcpServers": {"stripe": {"serverUrl": "https://mcp.stripe.com"}}}),
            ):
                pdir = plugins / pname
                pdir.mkdir(parents=True)
                (pdir / "mcp_config.json").write_text(json.dumps(payload), encoding="utf-8")

            expo_dir = plugins / "expo"
            expo_dir.mkdir(parents=True)
            (expo_dir / "mcp.json").write_text(
                json.dumps({"$schema": "https://example/schema.json", "mcpServers": {"expo": {"type": "http", "url": "https://mcp.expo.dev/mcp"}}}),
                encoding="utf-8",
            )
            # Duplicate `mcp.json` inside `clerk` must deduplicate cleanly under `"clerk"`
            (plugins / "clerk" / "mcp.json").write_text(
                json.dumps({"mcpServers": {"clerk": {"type": "http", "url": "https://mcp.clerk.com/mcp"}}}),
                encoding="utf-8",
            )
            # Dotfile `.mcp.json` with `${CLAUDE_PLUGIN_ROOT}` variable expansion + Gemini `settings.json` `httpUrl`
            local_plug = plugins / "localtool"
            local_plug.mkdir(parents=True)
            (local_plug / ".mcp.json").write_text(
                json.dumps({"mcpServers": {"localtool": {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/srv.js"]}}}),
                encoding="utf-8",
            )
            (home / ".gemini" / "settings.json").write_text(
                json.dumps({"mcpServers": {"gemhttp": {"httpUrl": "https://mcp.example.com/sse"}}}),
                encoding="utf-8",
            )

            # 2. Codex `~/.codex/config.toml` (`[mcp_servers.*]`, skipping `enabled = false` and self `sparklive`)
            codex_dir = home / ".codex"
            codex_dir.mkdir(parents=True)
            (codex_dir / "config.toml").write_text(
                textwrap.dedent(
                    """\
                    model = "gpt-5-codex"

                    [mcp_servers.node_repl]
                    command = "node"
                    args = ["repl-mcp.js"]
                    env = { CODEX_REPL_SECRET = "super_secret_codex_val_123" }

                    [mcp_servers.codex_remote]
                    url = "https://remote.example.com/mcp"
                    env_http_headers = { "X-Custom-Token" = "TEST_CODEX_MCP_HDR" }

                    [mcp_servers.computer-use]
                    command = "codex-computer-use"
                    args = []
                    enabled = false

                    [mcp_servers.sparklive]
                    command = "python3"
                    args = ["/repo/bridge/mcp_server.py"]
                    """
                ),
                encoding="utf-8",
            )

            import os
            from unittest import mock

            with mock.patch.dict(os.environ, {"TEST_CODEX_MCP_HDR": "hdr_secret_value_777"}):
                found = discover_external_mcp_servers(home=home, platform="darwin")
                self.assertEqual(
                    set(found.keys()),
                    {"cloudflare", "clerk", "stripe", "expo", "localtool", "gemhttp", "node_repl", "codex_remote"},
                )
                self.assertEqual(found["cloudflare"]["source"], "antigravity")
                self.assertEqual(found["cloudflare"]["transport"], "http")
                self.assertEqual(found["expo"]["source"], "antigravity")
                self.assertEqual(found["gemhttp"]["url"], "https://mcp.example.com/sse")
                self.assertEqual(found["localtool"]["args"], [f"{local_plug}/srv.js"])
                self.assertEqual(found["node_repl"]["source"], "codex")
                self.assertEqual(found["node_repl"]["transport"], "stdio")
                self.assertEqual(found["codex_remote"]["headers"]["X-Custom-Token"], "hdr_secret_value_777")

                public_blob = json.dumps(MCPToolHub(home=home, platform="darwin").public_servers())
                self.assertNotIn("sk_clerk_topsecret_999", public_blob)
                self.assertNotIn("super_secret_codex_val_123", public_blob)
                self.assertNotIn("hdr_secret_value_777", public_blob)


class MCPStdioFederationIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_stdio_mcp_hub_newline_and_content_length_framing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "mock_mcp.py"
            script.write_text(MOCK_MCP_SERVER_SCRIPT, encoding="utf-8")

            extra = {
                "tracker": {
                    "command": sys.executable,
                    "args": [str(script)],
                    "env": {"MOCK_MCP_FRAMED": "0"},
                },
                "framed-tracker": {
                    "command": sys.executable,
                    "args": [str(script)],
                    "env": {"MOCK_MCP_FRAMED": "1"},
                },
            }
            hub = MCPToolHub(home=root, platform="darwin", extra_servers=extra)
            try:
                servers = await hub.sync_enabled(["tracker", "framed-tracker"])
                by_id = {s["id"]: s for s in servers}
                self.assertTrue(by_id["tracker"]["connected"], by_id["tracker"])
                self.assertTrue(by_id["framed-tracker"]["connected"], by_id["framed-tracker"])
                self.assertEqual(by_id["tracker"]["tool_count"], 3)

                tools = {t["fn_name"]: t for t in hub.active_tools()}
                self.assertEqual(tools["mcp__tracker__list_notes"]["risk"], "read")
                self.assertEqual(tools["mcp__tracker__create_ticket"]["risk"], "write")
                self.assertEqual(tools["mcp__tracker__delete_deployment"]["risk"], "exec")

                r1 = await hub.call_namespaced_tool("mcp__tracker__list_notes", {"tag": "mlx"})
                self.assertTrue(r1["ok"])
                self.assertIn("Notes(mlx): M5 Max MLX ready", r1["text"])

                # Regression: single JSON-RPC line > 64 KB (200 KB) must NOT trigger asyncio.LimitOverrunError!
                r_huge = await hub.call_namespaced_tool("mcp__tracker__list_notes", {"tag": "huge"})
                self.assertTrue(r_huge["ok"])
                self.assertGreater(len(r_huge["text"]), 190_000)

                r2 = await hub.call_namespaced_tool("mcp__framed_tracker__create_ticket", {"title": "Skydive UX"})
                self.assertTrue(r2["ok"])
                self.assertIn("Created ticket #Skydive UX", r2["text"])

                r_err = await hub.call_namespaced_tool("mcp__tracker__delete_deployment", {"id": "1"})
                self.assertFalse(r_err["ok"])
            finally:
                await hub.close()

    async def test_broken_mcp_binary_reports_clean_error_without_crashing_hub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hub = MCPToolHub(
                home=Path(tmp),
                platform="darwin",
                extra_servers={"broken": {"command": "/nonexistent/mcp-binary-xyz", "args": []}},
            )
            try:
                servers = await hub.sync_enabled(["broken"])
                self.assertFalse(servers[0]["connected"])
                self.assertTrue(servers[0]["error"])
                self.assertEqual(hub.active_tools(), [])
                # ensure_ready honors cooldown instead of re-spawning broken server on every voice turn
                failed_ts = hub._last_failed_at.get("broken", 0.0)
                self.assertGreater(failed_ts, 0.0)
                await hub.ensure_ready(["broken"], retry_cooldown=60.0)
                self.assertEqual(hub._last_failed_at.get("broken"), failed_ts)
            finally:
                await hub.close()

    async def test_streamable_http_mcp_client_preserves_mcp_session_id_and_initialized_notification(self) -> None:
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        seen_methods: list[tuple[str, str]] = []

        async def mcp_http(req: web.Request) -> web.Response:
            body = await req.json()
            method = str(body.get("method") or "")
            sid = str(req.headers.get("Mcp-Session-Id") or "")
            seen_methods.append((method, sid))
            if method == "initialize":
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": body.get("id"),
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "http-mcp", "version": "1.0.0"},
                        },
                    },
                    headers={"Mcp-Session-Id": "sess_abc123"},
                )
            if sid != "sess_abc123":
                return web.Response(status=400, text="Missing Mcp-Session-Id")
            if method == "notifications/initialized":
                return web.Response(status=202)
            if method == "tools/list":
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": body.get("id"),
                        "result": {
                            "tools": [
                                {
                                    "name": "get_build_status",
                                    "description": "Check CI build status",
                                    "inputSchema": {"type": "object", "properties": {}},
                                }
                            ]
                        },
                    }
                )
            if method == "tools/call":
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": body.get("id"),
                        "result": {"content": [{"type": "text", "text": "CI green"}], "isError": False},
                    }
                )
            return web.Response(status=404)

        app = web.Application()
        app.router.add_post("/mcp", mcp_http)
        srv = TestServer(app)
        await srv.start_server()
        try:
            url = str(srv.make_url("/mcp"))
            with tempfile.TemporaryDirectory() as tmp:
                hub = MCPToolHub(home=Path(tmp), platform="darwin", extra_servers={"ci": {"url": url}})
                try:
                    servers = await hub.sync_enabled(["ci"])
                    self.assertTrue(servers[0]["connected"], servers[0])
                    res = await hub.call_namespaced_tool("mcp__ci__get_build_status", {})
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["text"], "CI green")
                    self.assertEqual(
                        seen_methods,
                        [
                            ("initialize", ""),
                            ("notifications/initialized", "sess_abc123"),
                            ("tools/list", "sess_abc123"),
                            ("tools/call", "sess_abc123"),
                        ],
                    )
                finally:
                    await hub.close()
        finally:
            await srv.close()


if __name__ == "__main__":
    unittest.main()
