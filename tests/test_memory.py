# SPDX-License-Identifier: Apache-2.0
"""Tests for local SQLite + FTS5 memory vault, secret redaction, and external agent memory ingestion."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.memory import (  # noqa: E402
    MemoryStore,
    mount_memory_routes,
    redact_secrets,
    sanitize_display_path,
    scrub_local_paths,
)
from gateway.webrtc_gateway import create_app  # noqa: E402


class MemoryStoreUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state_dir = self.root / "state"
        self.home_dir = self.root / "home"
        self.ws_dir = self.root / "workspace"
        self.home_dir.mkdir(parents=True)
        self.ws_dir.mkdir(parents=True)
        self.store = MemoryStore(self.state_dir, workspace_dir=self.ws_dir, home_dir=self.home_dir)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_database_has_owner_only_permissions_and_rejects_empty_content(self) -> None:
        mode = stat.S_IMODE(self.store.db_path.stat().st_mode)
        self.assertEqual(mode, 0o600)
        with self.assertRaises(ValueError):
            self.store.add("   ")

    def test_secret_redaction_scrubs_api_keys_tokens_and_private_keys(self) -> None:
        raw = (
            "OpenAI sk-proj-abcdefghijklmnopqrstuvwxyz123456 and Anthropic sk-ant-api03-abcdefghijklmno12345 "
            "plus xai-1234567890abcdefghij and AIzaSyD-1234567890abcdefghijklmnopqr and ghp_1234567890abcdefghijklmno "
            "Authorization: Bearer super_secret_bearer_token_999 and API_KEY='my_ultra_secret_val' "
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----"
        )
        scrubbed = redact_secrets(raw)
        for leaked in (
            "sk-proj-abcdef",
            "sk-ant-api03",
            "xai-1234567890",
            "AIzaSyD-",
            "ghp_1234567890",
            "super_secret_bearer_token_999",
            "my_ultra_secret_val",
            "MIIEowIBAAKCAQEA",
        ):
            self.assertNotIn(leaked, scrubbed)

        saved = self.store.add(raw, title="Key note sk-ant-secret1234567890")
        self.assertNotIn("sk-ant-", saved["title"])
        self.assertNotIn("sk-proj-", saved["content"])

    def test_sanitize_display_path_hides_raw_user_home_paths(self) -> None:
        self.assertEqual(
            sanitize_display_path(self.ws_dir / "bridge" / "copilot.py", home=self.home_dir, workspace=self.ws_dir),
            "<workspace>/bridge/copilot.py",
        )
        self.assertEqual(
            sanitize_display_path(self.home_dir / ".claude" / "CLAUDE.md", home=self.home_dir, workspace=self.ws_dir),
            "~/.claude/CLAUDE.md",
        )
        self.assertEqual(sanitize_display_path("/Users/alice/projects/demo"), "~/projects/demo")

        # Claude Code encoded home-directory slugs (`-Users-<user>-` / `-home-<user>-`) must never leak usernames!
        encoded_mac = self.home_dir / ".claude" / "projects" / "-Users-secretdev--paperclip-default" / "memory" / "MEMORY.md"
        disp_mac = sanitize_display_path(encoded_mac, home=self.home_dir, workspace=self.ws_dir)
        self.assertNotIn("secretdev", disp_mac)
        self.assertEqual(disp_mac, "~/.claude/projects/~--paperclip-default/memory/MEMORY.md")

        disp_linux = sanitize_display_path("/home/bobuser/.claude/projects/-home-bobuser-git-app/memory/MEMORY.md")
        self.assertNotIn("bobuser", disp_linux)
        self.assertEqual(disp_linux, "~/.claude/projects/~-git-app/memory/MEMORY.md")

        # Dotted/hyphenated usernames matching `home` are scrubbed too
        dotted_home = self.root / "Users" / "jane.doe"
        dotted_proj = dotted_home / ".claude" / "projects" / "-Users-jane-doe-git-repo" / "memory" / "MEMORY.md"
        disp_dotted = sanitize_display_path(dotted_proj, home=dotted_home)
        self.assertNotIn("jane", disp_dotted)
        self.assertNotIn("doe", disp_dotted)

        freeform = scrub_local_paths(
            "Loaded /Users/secretdev/git/repo and -Users-secretdev-git-repo plus /home/bobuser/.hermes/SOUL.md"
        )
        self.assertNotIn("secretdev", freeform)
        self.assertNotIn("bobuser", freeform)

        # Hyphenated, dotted, custom-home, quote/backtick-wrapped, and bracketed paths preserve delimiters
        self.assertEqual(
            scrub_local_paths("See -Users-john-doe-git-repo and /Users/john-doe/git/repo", home=Path("/Users/john-doe")),
            "See ~-git-repo and ~/git/repo",
        )
        self.assertEqual(
            scrub_local_paths("See -Users-jane-doe-git-repo and /Users/jane.doe/git/repo", home=Path("/Users/jane.doe")),
            "See ~-git-repo and ~/git/repo",
        )
        self.assertEqual(
            scrub_local_paths("Folder `~/.claude/projects/-Users-secretuser`", home=Path("/Users/other")),
            "Folder `~/.claude/projects/~`",
        )
        self.assertEqual(
            scrub_local_paths('Path "-home-secretlinux" and [/Users/alice]', home=Path("/Users/other")),
            'Path "~" and [~]',
        )
        self.assertEqual(
            scrub_local_paths(
                "Edited /opt/customhomes/devgirl/app.py and -opt-customhomes-devgirl-repo",
                home=Path("/opt/customhomes/devgirl"),
            ),
            "Edited ~/app.py and ~-repo",
        )

    def test_fts5_search_ranking_pinned_priority_and_hostile_query_syntax(self) -> None:
        self.store.add("Runs native MLX Metal inference on Apple M5 Max 128GB", title="Hardware target", kind="fact")
        self.store.add("Use pytest -q before finishing any change", title="Test rule", kind="preference", pinned=True)
        self.store.add("WebRTC Opus audio runs at 48 kHz", title="Audio rate", kind="fact")

        hits = self.store.search("Apple M5 Max Metal")
        self.assertGreaterEqual(len(hits), 1)
        # Pinned items rank first when matched, or direct match surfaces
        titles = [h["title"] for h in hits]
        self.assertIn("Hardware target", titles)

        # Hostile FTS5 punctuation / unbalanced quotes / operators must never raise OperationalError
        for hostile in ('"unclosed quote * OR AND NOT (foo):bar^', "??? !!! ---", "", "   ", "a"):
            res = self.store.search(hostile)
            self.assertIsInstance(res, list)

    def test_deduplication_update_and_delete(self) -> None:
        first = self.store.add("Always run ruff and pytest", title="Checks", kind="preference")
        second = self.store.add("Always run ruff and pytest", title="Updated Checks", kind="preference", pinned=True)
        self.assertEqual(first["id"], second["id"])
        self.assertTrue(second["pinned"])
        self.assertEqual(self.store.stats()["total"], 1)

        patched = self.store.update(first["id"], {"content": "Always run pytest -q", "pinned": False})
        assert patched is not None
        self.assertEqual(patched["content"], "Always run pytest -q")
        self.assertFalse(patched["pinned"])
        self.assertIsNone(self.store.update("mem_nonexistent", {"pinned": True}))
        self.assertTrue(self.store.delete(first["id"]))
        self.assertFalse(self.store.delete(first["id"]))
        self.assertEqual(self.store.stats()["total"], 0)

    def test_external_agent_memory_discovery_and_idempotent_import(self) -> None:
        # Populate Claude Code, Antigravity, Codex, Cursor, and Workspace markdown memories
        claude_mem = self.home_dir / ".claude" / "projects" / "sparklive" / "memory"
        claude_mem.mkdir(parents=True)
        (claude_mem / "MEMORY.md").write_text(
            "# User Preferences\nAlways prefer native Apple Silicon MLX over Docker on M5 Max.\n\n"
            "## Secret Note\nNever leak sk-ant-1234567890abcdefghijklmnop in logs.\n",
            encoding="utf-8",
        )
        agy_know = self.home_dir / ".gemini" / "antigravity" / "knowledge"
        agy_know.mkdir(parents=True)
        (agy_know / "gateway.md").write_text(
            "# Gateway Architecture\nKeep `/v1/live/*` and `/offer` endpoints backward-compatible.\n",
            encoding="utf-8",
        )
        codex_dir = self.home_dir / ".codex"
        codex_dir.mkdir(parents=True)
        (codex_dir / "AGENTS.md").write_text(
            "# Global Codex Rules\nWrite deterministic unit tests without external network dependencies.\n",
            encoding="utf-8",
        )
        (self.ws_dir / "AGENTS.md").write_text(
            "<!-- SPDX -->\n# Repo Rules\nNever commit `.plan` or `.glit` binaries.\n",
            encoding="utf-8",
        )
        (self.ws_dir / ".cursorrules").write_text(
            "Keep browser UI zero-dependency and dark-themed.\n",
            encoding="utf-8",
        )

        sources = self.store.discover_sources()
        by_id = {s["id"]: s for s in sources}
        for expected in ("claude-code", "antigravity", "codex", "cursor", "workspace"):
            self.assertTrue(by_id[expected]["available"], expected)
            self.assertGreaterEqual(by_id[expected]["card_count"], 1)
            for f in by_id[expected]["files"]:
                self.assertNotIn(str(self.root), f["display_path"])

        first_imp = self.store.import_sources(["all"])
        self.assertTrue(first_imp["ok"])
        self.assertGreaterEqual(first_imp["imported"], 6)
        self.assertEqual(first_imp["updated"], 0)

        # Re-importing the same files is 100% idempotent (updates in place, zero duplicates)
        second_imp = self.store.import_sources(["all"])
        self.assertEqual(second_imp["imported"], 0)
        self.assertEqual(second_imp["updated"], first_imp["imported"])

        # Secret inside Claude Code's MEMORY.md was scrubbed before entering SQLite
        all_rows = self.store.search("", limit=50)
        joined = "\n".join(r["content"] for r in all_rows)
        self.assertNotIn("sk-ant-1234567890", joined)
        self.assertIn("[REDACTED_ANTHROPIC_KEY]", joined)

    def test_real_layout_antigravity_brain_plugins_hermes_codex_and_encoded_claude_slugs(self) -> None:
        # 1. Claude Code project folder with encoded `-Users-<username>-` slug
        claude_slug_mem = self.home_dir / ".claude" / "projects" / "-Users-devperson-git-sparklive" / "memory"
        claude_slug_mem.mkdir(parents=True)
        (claude_slug_mem / "MEMORY.md").write_text("# Stack\nRun native MLX on M5 Max.\n", encoding="utf-8")

        # 2. Google Antigravity real layout: brain walkthrough/implementation_plan (excluding .system_generated),
        #    plugin rules (`~/.gemini/config/plugins/*/rules/*.md`), and workspace `.agents/rules/*.md` + `.agent/rules/*.md`
        brain_ok = self.home_dir / ".gemini" / "antigravity" / "brain" / "session-123"
        brain_ok.mkdir(parents=True)
        (brain_ok / "implementation_plan.md").write_text("# Plan\nWire Vision OCR helper for MLX.\n", encoding="utf-8")
        (brain_ok / "walkthrough.md").write_text(
            "# Walkthrough (/Users/devperson/git/sparklive)\n"
            "Verified 25 fps WebRTC stage in [index.html](file:///Users/devperson/git/sparklive/web/index.html) "
            "and `-Users-devperson-git-sparklive`.\n",
            encoding="utf-8",
        )
        (brain_ok / "scratch_ignore.md").write_text("# Ignored\nNot a plan or walkthrough.\n", encoding="utf-8")
        sys_gen = brain_ok / ".system_generated"
        sys_gen.mkdir()
        (sys_gen / "implementation_plan.md").write_text("# System Generated\nMust never be imported.\n", encoding="utf-8")
        top_sys_gen = self.home_dir / ".gemini" / "antigravity" / "brain" / ".system_generated"
        top_sys_gen.mkdir()
        (top_sys_gen / "walkthrough.md").write_text("# Hidden Brain\nMust never be imported.\n", encoding="utf-8")

        plugin_rules = self.home_dir / ".gemini" / "config" / "plugins" / "cloudflare" / "rules"
        plugin_rules.mkdir(parents=True)
        (plugin_rules / "workers.md").write_text("# Workers Rule\nPrefer Workers KV bindings.\n", encoding="utf-8")

        ws_agents_plural = self.ws_dir / ".agents" / "rules"
        ws_agents_plural.mkdir(parents=True)
        (ws_agents_plural / "mlx.md").write_text("# Plural Agents Rule\nKeep TTFT under 150 ms.\n", encoding="utf-8")
        ws_agent_singular = self.ws_dir / ".agent" / "rules"
        ws_agent_singular.mkdir(parents=True)
        (ws_agent_singular / "stage.md").write_text("# Singular Agent Rule\nPreserve /offer compatibility.\n", encoding="utf-8")

        # 3. Hermes (`~/.hermes/SOUL.md` & `~/.hermes/memories/*.md`)
        hermes_dir = self.home_dir / ".hermes"
        (hermes_dir / "memories").mkdir(parents=True)
        (hermes_dir / "SOUL.md").write_text("# Hermes Soul\nSpeak crisply and stay helpful.\n", encoding="utf-8")
        (hermes_dir / "memories" / "USER.md").write_text("# User Profile\nBuilds real-time voice avatars.\n", encoding="utf-8")

        # 4. Codex with 0-byte AGENTS.md + populated `~/.codex/memories/*.md` + `memories_1.sqlite` `stage1_outputs`
        codex_mem = self.home_dir / ".codex" / "memories"
        codex_mem.mkdir(parents=True)
        (self.home_dir / ".codex" / "AGENTS.md").write_text("", encoding="utf-8")
        (codex_mem / "testing.md").write_text("# Codex Memory\nAlways run pytest before reporting.\n", encoding="utf-8")
        import sqlite3

        codex_db = sqlite3.connect(str(self.home_dir / ".codex" / "memories_1.sqlite"))
        codex_db.execute(
            "CREATE TABLE stage1_outputs (thread_id TEXT, source_updated_at INTEGER, raw_memory TEXT, rollout_summary TEXT, rollout_slug TEXT)"
        )
        codex_db.execute(
            "INSERT INTO stage1_outputs VALUES ('t1', 100, 'Prefer zero-copy Metal buffers in /Users/devperson/app.', '', 'metal-zero-copy')"
        )
        codex_db.commit()
        codex_db.close()

        sources = self.store.discover_sources()
        sources_json = str(sources)
        self.assertNotIn("devperson", sources_json)

        by_id = {s["id"]: s for s in sources}
        self.assertTrue(by_id["antigravity"]["available"])
        self.assertEqual(by_id["antigravity"]["file_count"], 5)  # plan + walkthrough + plugin rule + .agents + .agent
        self.assertTrue(by_id["hermes"]["available"])
        self.assertEqual(by_id["hermes"]["file_count"], 2)
        self.assertTrue(by_id["codex"]["available"])
        self.assertEqual(by_id["codex"]["file_count"], 2)

        imp = self.store.import_sources(["claude-code", "antigravity", "hermes", "codex"])
        self.assertTrue(imp["ok"])
        all_rows = self.store.search("", limit=100)
        blob = "\n".join(f"{r['source_ref']} | {r['title']} | {r['content']}" for r in all_rows)
        self.assertNotIn("devperson", blob)
        self.assertNotIn(b"devperson", self.store.db_path.read_bytes())
        self.assertNotIn("Must never be imported", blob)
        self.assertNotIn("Not a plan or walkthrough", blob)
        self.assertIn("Wire Vision OCR helper", blob)
        self.assertIn("Prefer Workers KV bindings", blob)
        self.assertIn("Keep TTFT under 150 ms", blob)
        self.assertIn("Speak crisply and stay helpful", blob)
        self.assertIn("Always run pytest before reporting", blob)
        self.assertIn("Prefer zero-copy Metal buffers", blob)

    def test_compressed_turn_recall_and_auto_observation(self) -> None:
        for i in range(15):
            self.store.add(
                f"Detailed architectural note #{i}: " + ("MLX Metal unified memory pipeline " * 8),
                title=f"Architecture {i}",
                pinned=(i < 2),
            )
        brief = self.store.format_turn_context("Tell me about MLX Metal pipeline", entity="mira", max_chars=900)
        self.assertIn("[Verified Local Memory", brief)
        self.assertLessEqual(len(brief), 1050)

        observed = self.store.observe_turn(
            "Please remember that I deploy to an M5 Max 128GB workstation in Warsaw.",
            "Got it, I'll remember that.",
            entity="mira",
        )
        self.assertEqual(len(observed), 1)
        self.assertTrue(observed[0]["pinned"])
        self.assertIn("M5 Max 128GB", observed[0]["content"])


class MemoryHttpAndCsrfTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory()
        env = {
            "SPARKLIVE_STATE_DIR": f"{self._tmp.name}/state",
            "SPARKLIVE_PACKS_DIR": f"{self._tmp.name}/packs",
            "SPARKLIVE_BANKS_DIR": f"{self._tmp.name}/banks",
        }
        with mock.patch.dict(os.environ, env):
            app = create_app("http://127.0.0.1:1", REPO_ROOT / "web")
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_memory_crud_and_cross_site_csrf_protection(self) -> None:
        # Cross-site browser requests cannot read, poison, or wipe private local memory
        cross = {"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}
        self.assertEqual((await self.client.get("/v1/memory", headers=cross)).status, 403)
        self.assertEqual((await self.client.get("/v1/memory/sources", headers=cross)).status, 403)
        r_forbidden = await self.client.post("/v1/memory", json={"content": "injected"}, headers=cross)
        self.assertEqual(r_forbidden.status, 403)
        self.assertEqual((await self.client.post("/v1/memory/clear", json={}, headers=cross)).status, 403)

        # Same-origin / local client CRUD works cleanly
        r_create = await self.client.post(
            "/v1/memory",
            json={"content": "Prefer concise spoken updates during coding", "title": "Voice style", "pinned": True},
        )
        self.assertEqual(r_create.status, 200)
        created = (await r_create.json())["memory"]
        mid = created["id"]

        r_list = await self.client.get("/v1/memory?q=spoken")
        self.assertEqual(r_list.status, 200)
        listed = await r_list.json()
        self.assertEqual(len(listed["memories"]), 1)
        self.assertEqual(listed["memories"][0]["id"], mid)

        r_upd = await self.client.put(f"/v1/memory/{mid}", json={"pinned": False})
        self.assertEqual(r_upd.status, 200)
        self.assertFalse((await r_upd.json())["memory"]["pinned"])

        r_del = await self.client.delete(f"/v1/memory/{mid}")
        self.assertEqual(r_del.status, 200)
        self.assertTrue((await r_del.json())["deleted"])


if __name__ == "__main__":
    unittest.main()
