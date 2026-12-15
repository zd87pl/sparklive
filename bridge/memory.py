# SPDX-License-Identifier: Apache-2.0
"""Local SQLite + FTS5 memory vault and external agent memory ingestion for SparkLive Co-Pilot.

Provides:
  - Private on-device persistent memory (`<state_dir>/memory.db`, owner-only `0o600`)
  - Automatic secret redaction so API keys/tokens never enter the local store or LLM prompts
  - Safe FTS5 BM25 + pinned/importance/recency retrieval (with automatic non-FTS fallback)
  - Knowledge-compressed turn recall (`<= 1400` chars) preserving `<100 ms` local MLX TTFT
  - Selective discovery & idempotent ingestion of developer memory/rules from:
      * Claude Code (`~/.claude/CLAUDE.md`, `~/.claude/projects/*/memory/*.md`, `<workspace>/CLAUDE.md`)
      * Google Antigravity (`~/.gemini/GEMINI.md`, `~/.gemini/antigravity/knowledge/**/*.md`,
        `~/.gemini/antigravity/brain/*/{walkthrough.md,implementation_plan.md}`,
        `~/.gemini/config/plugins/*/rules/*.md`, `<workspace>/{.agent,.agents}/rules/*.md`)
      * Hermes Agent (`~/.hermes/SOUL.md`, `~/.hermes/memories/*.md`)
      * OpenAI Codex (`~/.codex/AGENTS.md`, `~/.codex/memories/*.md`)
      * Cursor (`<workspace>/.cursorrules`, `<workspace>/.cursor/rules/*.md|*.mdc`)
      * Workspace (`<workspace>/AGENTS.md`)
  - Automatic episodic/preference extraction from voice & Co-Pilot turns
  - HTTP API (`/v1/memory/*`)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
from typing import Any
import uuid

from aiohttp import web

MEMORY_KINDS: tuple[str, ...] = ("fact", "preference", "project", "decision", "episode", "imported")
EXTERNAL_SOURCES: tuple[str, ...] = ("claude-code", "antigravity", "hermes", "codex", "cursor", "workspace")

# Patterns scrubbed automatically before storing or returning any memory text.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bxai-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_XAI_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{28,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_GITLAB_TOKEN]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    (
        re.compile(r"(?i)\b(authorization\s*:\s*bearer\s+)[^\s\"'`]{10,}"),
        r"\1[REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"(?i)\b([a-z0-9_]*(?:api_key|apikey|secret|access_token|auth_token|password)[a-z0-9_]*\s*[=:]\s*[\"']?)([^\s\"'`,;]{8,})([\"']?)"
        ),
        r"\1[REDACTED]\3",
    ),
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "for",
        "from",
        "get",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "hey",
        "hi",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "let",
        "me",
        "my",
        "no",
        "not",
        "now",
        "of",
        "ok",
        "okay",
        "on",
        "or",
        "our",
        "please",
        "she",
        "so",
        "some",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "up",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "yeah",
        "yes",
        "you",
        "your",
    }
)

_EXPLICIT_REMEMBER_RE = re.compile(
    r"(?i)(?:^|[.!;]\s*)(?:please\s+)?(?:remember\s+that|remember\s+to|remember:\s*|keep\s+in\s+mind(?:\s+that)?|note\s+that|don't\s+forget(?:\s+that)?)\s+(.{8,400})"
)
_PREFERENCE_RE = re.compile(
    r"(?i)\b(?:i\s+(?:always\s+|really\s+)?(?:prefer|like\s+using|use|work\s+on)|my\s+(?:name|stack|machine|laptop|project|goal|editor|ide)\s+is|always\s+use|never\s+use)\s+(.{4,320})"
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and private keys from text."""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


_SLUG_LEFT_BOUNDARY = r"(?:^|(?<=[/\s\"'`,;(\[<:=]))"
_SLUG_RIGHT_BOUNDARY = r"(?=-|/|[\s\"'`,;)\]>:.!?]|$)"


def _scrub_encoded_home_slugs(text: str, *, home_paths: list[Path], freeform: bool = False) -> str:
    """Scrub Claude-style encoded home directory slugs (`-Users-<user>-` / `-home-<user>-`)."""
    out = text
    left = _SLUG_LEFT_BOUNDARY if freeform else r"(?:^|(?<=/))"
    right = _SLUG_RIGHT_BOUNDARY if freeform else r"(?=-|/|$)"
    seen_slugs: set[str] = set()
    # Sort longest home path first so full custom paths (e.g. `-opt-customhomes-devgirl`) match before shorter ones
    ordered_homes = sorted(home_paths, key=lambda p: len(p.as_posix()), reverse=True)
    for candidate in ordered_homes:
        posix = candidate.as_posix().rstrip("/")
        if posix and posix != "/":
            slug = re.sub(r"[^A-Za-z0-9]", "-", posix)
            if len(slug) > 4 and slug not in seen_slugs:
                seen_slugs.add(slug)
                out = re.sub(rf"{left}{re.escape(slug)}{right}", "~", out)
        uname = candidate.name
        if uname and uname not in ("/", "Users", "home"):
            enc_uname = re.sub(r"[^A-Za-z0-9]", "-", uname)
            for u_variant in sorted(dict.fromkeys((uname, enc_uname)), key=len, reverse=True):
                if u_variant:
                    out = re.sub(
                        rf"{left}-(?:Users|home)-{re.escape(u_variant)}{right}",
                        "~",
                        out,
                    )
    # Generic fallback for any remaining `-Users-<user>` or `-home-<user>` segment (never swallowing quotes/backticks/brackets)
    out = re.sub(rf"{left}-(?:Users|home)-[A-Za-z0-9._]+{right}", "~", out)
    return out


def scrub_local_paths(text: str, *, home: Path | None = None, workspace: Path | None = None) -> str:
    """Scrub raw local `/Users/<user>` / `/home/<user>` paths and encoded `-Users-<user>-` slugs from freeform text."""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    home_candidates: list[Path] = []
    if workspace is not None:
        for raw_ws in (Path(workspace).expanduser(),):
            ws_str = raw_ws.as_posix().rstrip("/")
            if ws_str and ws_str != "/":
                cleaned = cleaned.replace(ws_str, "<workspace>")
            try:
                ws_res = raw_ws.resolve()
                ws_res_str = ws_res.as_posix().rstrip("/")
                if ws_res_str and ws_res_str != "/":
                    cleaned = cleaned.replace(ws_res_str, "<workspace>")
            except OSError:
                pass
    for raw_hp in (home, Path.home()):
        if raw_hp is None:
            continue
        hp = Path(raw_hp).expanduser()
        home_candidates.append(hp)
        try:
            hp_res = hp.resolve()
            home_candidates.append(hp_res)
        except OSError:
            pass
    for hp in sorted(home_candidates, key=lambda p: len(p.as_posix()), reverse=True):
        hp_str = hp.as_posix().rstrip("/")
        if hp_str and hp_str != "/":
            cleaned = cleaned.replace(hp_str, "~")
    # Scrub home-aware encoded slugs BEFORE generic path/slug fallbacks so hyphenated/dotted usernames match in full
    cleaned = _scrub_encoded_home_slugs(cleaned, home_paths=home_candidates, freeform=True)
    cleaned = re.sub(r"(?:/System/Volumes/Data)?/(?:Users|home)/[^/\s\"'`,;)\]>:]+", "~", cleaned)
    return cleaned


def sanitize_display_path(path: Path | str, *, home: Path | None = None, workspace: Path | None = None) -> str:
    """Format a filesystem path without exposing raw local usernames (`/Users/<user>/...` -> `~/...`)."""
    raw = str(path or "").strip()
    if not raw:
        return ""
    try:
        resolved = Path(raw).expanduser().resolve()
    except OSError:
        resolved = Path(raw)

    base_home = (Path(home) if home is not None else Path.home()).expanduser()
    home_candidates: list[Path] = [base_home, Path.home()]
    for hp in list(home_candidates):
        try:
            home_candidates.append(hp.resolve())
        except OSError:
            pass

    if workspace is not None:
        try:
            ws_res = Path(workspace).expanduser().resolve()
            rel = resolved.relative_to(ws_res)
            disp = f"<workspace>/{rel.as_posix()}" if str(rel) != "." else "<workspace>"
            return _scrub_encoded_home_slugs(disp, home_paths=home_candidates)
        except (ValueError, OSError):
            pass

    try:
        home_res = base_home.resolve()
        rel_home = resolved.relative_to(home_res)
        disp = f"~/{rel_home.as_posix()}" if str(rel_home) != "." else "~"
        return _scrub_encoded_home_slugs(disp, home_paths=home_candidates)
    except (ValueError, OSError):
        pass

    # Fallback: scrub `/Users/<name>/` or `/home/<name>/` (including macOS `/System/Volumes/Data/...`) plus encoded home directory slugs
    scrubbed = re.sub(r"^(?:/System/Volumes/Data)?/(?:Users|home)/[^/]+", "~", resolved.as_posix())
    return _scrub_encoded_home_slugs(scrubbed, home_paths=home_candidates)


def _tokenize_query(query: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_.\-]{2,}", str(query or "").lower())
    seen: set[str] = set()
    kept: list[str] = []
    for tok in tokens:
        clean = tok.strip(".-_")
        if len(clean) < 2 or clean in _STOPWORDS or clean in seen:
            continue
        seen.add(clean)
        kept.append(clean)
        if len(kept) >= 12:
            break
    return kept


def _fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _chunk_markdown_document(
    text: str,
    *,
    default_title: str,
    max_chunk_chars: int = 560,
    max_chunks: int = 24,
    home: Path | None = None,
    workspace: Path | None = None,
) -> list[tuple[str, str]]:
    """Compress a markdown file into concise `(section_title, content)` memory cards."""
    cleaned = scrub_local_paths(redact_secrets(text), home=home, workspace=workspace).replace("\r\n", "\n").strip()
    if not cleaned:
        return []
    # Strip HTML comments (like SPDX headers)
    cleaned = re.sub(r"<!--[\s\S]*?-->", "", cleaned).strip()
    if not cleaned:
        return []

    sections: list[tuple[str, list[str]]] = []
    cur_title = default_title
    cur_lines: list[str] = []

    in_code_fence = False
    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            cur_lines.append(raw_line)
            continue
        if not in_code_fence and re.match(r"^#{1,3}\s+\S", stripped):
            heading = re.sub(r"^#{1,3}\s+", "", stripped).strip()
            if cur_lines:
                sections.append((cur_title, cur_lines))
                cur_lines = []
            cur_title = f"{default_title} — {heading}" if heading.lower() != default_title.lower() else heading
            continue
        cur_lines.append(raw_line)
    if cur_lines:
        sections.append((cur_title, cur_lines))

    cards: list[tuple[str, str]] = []
    for title, lines in sections:
        body = "\n".join(lines).strip()
        # Collapse runs of blank lines
        body = re.sub(r"\n{3,}", "\n\n", body)
        if len(body) < 12:
            continue
        if len(body) <= max_chunk_chars:
            cards.append((title[:120], body))
        else:
            # Split long sections on paragraph/bullet boundaries
            paras = re.split(r"\n\n+", body)
            buf = ""
            part = 1
            for para in paras:
                para = para.strip()
                if not para:
                    continue
                if len(para) > max_chunk_chars:
                    para = para[: max_chunk_chars - 1].rstrip() + "…"
                candidate = f"{buf}\n\n{para}" if buf else para
                if len(candidate) <= max_chunk_chars:
                    buf = candidate
                else:
                    if buf:
                        suffix = f" ({part})" if part > 1 else ""
                        cards.append((f"{title[:110]}{suffix}", buf))
                        part += 1
                    buf = para
                    if len(cards) >= max_chunks:
                        break
            if buf and len(cards) < max_chunks:
                suffix = f" ({part})" if part > 1 else ""
                cards.append((f"{title[:110]}{suffix}", buf))
        if len(cards) >= max_chunks:
            break
    return cards[:max_chunks]


def discover_external_memory_files(
    *,
    home: Path | None = None,
    workspace: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Locate readable developer memory & instruction files across Claude Code, Antigravity, Hermes, Codex, Cursor, and Workspace."""
    base_home = (Path(home) if home is not None else Path.home()).expanduser()
    ws = Path(workspace).expanduser().resolve() if workspace is not None else None

    candidates: dict[str, list[Path]] = {src: [] for src in EXTERNAL_SOURCES}

    def _safe_mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    # 1. Claude Code
    claude_dir = base_home / ".claude"
    if (claude_dir / "CLAUDE.md").is_file():
        candidates["claude-code"].append(claude_dir / "CLAUDE.md")
    projects_dir = claude_dir / "projects"
    if projects_dir.is_dir():
        try:
            proj_mds: list[Path] = []
            for proj in sorted(projects_dir.iterdir()):
                if not proj.is_dir():
                    continue
                mem_dir = proj / "memory"
                if mem_dir.is_dir():
                    for md in sorted(mem_dir.glob("*.md"))[:20]:
                        if md.is_file():
                            proj_mds.append(md)
            proj_mds.sort(key=lambda p: (-_safe_mtime(p), str(p)))
            candidates["claude-code"].extend(proj_mds[:40])
        except OSError:
            pass

    # 2. Google Antigravity / Gemini
    gemini_dir = base_home / ".gemini"
    if (gemini_dir / "GEMINI.md").is_file():
        candidates["antigravity"].append(gemini_dir / "GEMINI.md")
    agy_knowledge = gemini_dir / "antigravity" / "knowledge"
    if agy_knowledge.is_dir():
        try:
            for md in sorted(agy_knowledge.rglob("*.md"))[:30]:
                if ".system_generated" not in md.parts and md.is_file():
                    candidates["antigravity"].append(md)
        except OSError:
            pass
    agy_brain = gemini_dir / "antigravity" / "brain"
    if agy_brain.is_dir():
        try:
            brain_docs: list[Path] = []
            for bdir in agy_brain.iterdir():
                if not bdir.is_dir() or bdir.name.startswith(".") or ".system_generated" in bdir.parts:
                    continue
                for fname in ("walkthrough.md", "implementation_plan.md"):
                    doc_path = bdir / fname
                    if doc_path.is_file():
                        brain_docs.append(doc_path)
            brain_docs.sort(key=lambda p: (-_safe_mtime(p), str(p)))
            candidates["antigravity"].extend(brain_docs[:25])
        except OSError:
            pass
    agy_plugins = gemini_dir / "config" / "plugins"
    if agy_plugins.is_dir():
        try:
            plugin_rules: list[Path] = []
            for pdir in sorted(agy_plugins.iterdir()):
                if not pdir.is_dir() or pdir.name.startswith("."):
                    continue
                rules_dir = pdir / "rules"
                if rules_dir.is_dir():
                    for md in sorted(rules_dir.glob("*.md"))[:15]:
                        if md.is_file():
                            plugin_rules.append(md)
            candidates["antigravity"].extend(plugin_rules[:30])
        except OSError:
            pass

    # 3. Hermes Agent
    hermes_dir = base_home / ".hermes"
    if (hermes_dir / "SOUL.md").is_file():
        candidates["hermes"].append(hermes_dir / "SOUL.md")
    hermes_mem = hermes_dir / "memories"
    if hermes_mem.is_dir():
        try:
            for md in sorted(hermes_mem.rglob("*.md"))[:30]:
                if not any(part.startswith(".") for part in md.relative_to(hermes_mem).parts) and md.is_file():
                    candidates["hermes"].append(md)
        except OSError:
            pass

    # 4. Codex global rules & memories (`AGENTS.md`, `memories/**/*.md`, plus `memories*.sqlite` `stage1_outputs`)
    codex_dir = base_home / ".codex"
    for fname in ("AGENTS.md", "instructions.md"):
        if (codex_dir / fname).is_file():
            candidates["codex"].append(codex_dir / fname)
    codex_mem = codex_dir / "memories"
    if codex_mem.is_dir():
        try:
            for md in sorted(codex_mem.rglob("*.md"))[:30]:
                if not any(part.startswith(".") for part in md.relative_to(codex_mem).parts) and md.is_file():
                    candidates["codex"].append(md)
        except OSError:
            pass

    codex_sqlite_items: list[dict[str, Any]] = []
    if codex_dir.is_dir():
        try:
            for db_file in sorted(codex_dir.glob("memories*.sqlite"))[:3]:
                if not db_file.is_file():
                    continue
                ro_conn = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True, timeout=0.5)
                try:
                    rows = ro_conn.execute(
                        """
                        SELECT rollout_slug, rollout_summary, raw_memory
                        FROM stage1_outputs
                        WHERE TRIM(COALESCE(raw_memory, '') || COALESCE(rollout_summary, '')) != ''
                        ORDER BY source_updated_at DESC
                        LIMIT 25
                        """
                    ).fetchall()
                finally:
                    ro_conn.close()
                sqlite_cards: list[tuple[str, str]] = []
                for r_slug, r_sum, r_mem in rows:
                    doc_txt = str(r_mem or r_sum or "").strip()
                    if not doc_txt:
                        continue
                    title_hint = scrub_local_paths(
                        redact_secrets(str(r_slug or "Codex Memory").strip()), home=base_home, workspace=ws
                    )[:80] or "Codex Memory"
                    sqlite_cards.extend(
                        _chunk_markdown_document(
                            doc_txt,
                            default_title=title_hint,
                            max_chunks=4,
                            home=base_home,
                            workspace=ws,
                        )
                    )
                    if len(sqlite_cards) >= 24:
                        break
                if sqlite_cards:
                    disp_db = sanitize_display_path(db_file, home=base_home, workspace=ws)
                    codex_sqlite_items.append(
                        {
                            "path": str(db_file.resolve()),
                            "display_path": disp_db,
                            "cards": sqlite_cards[:24],
                            "card_count": len(sqlite_cards[:24]),
                            "preview_titles": [t for t, _ in sqlite_cards[:4]],
                        }
                    )
        except (OSError, sqlite3.Error):
            pass

    # 5. Workspace-local agent instructions & cursor rules
    if ws is not None and ws.is_dir():
        for rel in ("CLAUDE.md", ".claude/CLAUDE.md"):
            p = ws / rel
            if p.is_file():
                candidates["claude-code"].append(p)
        claude_rules = ws / ".claude" / "rules"
        if claude_rules.is_dir():
            for md in sorted(claude_rules.glob("*.md"))[:15]:
                if md.is_file():
                    candidates["claude-code"].append(md)

        for rel in ("GEMINI.md", ".gemini/GEMINI.md"):
            p = ws / rel
            if p.is_file():
                candidates["antigravity"].append(p)
        for rules_rel in (".agent/rules", ".agents/rules"):
            agent_rules = ws / rules_rel
            if agent_rules.is_dir():
                for md in sorted(agent_rules.glob("*.md"))[:15]:
                    if md.is_file():
                        candidates["antigravity"].append(md)

        if (ws / "AGENTS.md").is_file():
            candidates["workspace"].append(ws / "AGENTS.md")

        if (ws / ".cursorrules").is_file():
            candidates["cursor"].append(ws / ".cursorrules")
        cursor_rules = ws / ".cursor" / "rules"
        if cursor_rules.is_dir():
            for pat in ("*.md", "*.mdc"):
                for md in sorted(cursor_rules.glob(pat))[:15]:
                    if md.is_file():
                        candidates["cursor"].append(md)

    discovered: dict[str, list[dict[str, Any]]] = {}
    seen_realpaths: set[tuple[str, str]] = set()
    for source, paths in candidates.items():
        items: list[dict[str, Any]] = []
        for p in paths:
            try:
                real = str(p.resolve())
                st = p.stat()
                if st.st_size <= 0 or st.st_size > 512_000:
                    continue
                raw_text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if (source, real) in seen_realpaths:
                continue
            seen_realpaths.add((source, real))
            disp = sanitize_display_path(p, home=base_home, workspace=ws)
            cards = _chunk_markdown_document(raw_text, default_title=p.stem or p.name, home=base_home, workspace=ws)
            if not cards:
                continue
            items.append(
                {
                    "path": real,
                    "display_path": disp,
                    "cards": cards,
                    "card_count": len(cards),
                    "preview_titles": [t for t, _ in cards[:4]],
                }
            )
        if source == "codex" and codex_sqlite_items:
            items.extend(codex_sqlite_items)
        discovered[source] = items
    return discovered


class MemoryStore:
    """Thread-safe local SQLite + FTS5 memory store (`<state_dir>/memory.db`, owner-only `0o600`)."""

    def __init__(
        self,
        state_dir: Path | str,
        *,
        workspace_dir: Path | str | None = None,
        home_dir: Path | str | None = None,
    ) -> None:
        self.dir = Path(state_dir).expanduser().resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "memory.db"
        self.workspace_dir = Path(workspace_dir).expanduser().resolve() if workspace_dir else None
        self.home_dir = Path(home_dir).expanduser().resolve() if home_dir else None
        self._lock = threading.RLock()
        self._fts_enabled = False
        self._conn = self._open_db()

    def _open_db(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            fd = os.open(self.db_path, os.O_WRONLY | os.O_CREAT, 0o600)
            os.close(fd)
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL DEFAULT 'global',
                kind TEXT NOT NULL DEFAULT 'fact',
                source TEXT NOT NULL DEFAULT 'user',
                source_ref TEXT NOT NULL DEFAULT '',
                fingerprint TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                pinned INTEGER NOT NULL DEFAULT 0,
                importance REAL NOT NULL DEFAULT 0.6,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_source ON memories(source);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_fp ON memories(fingerprint);")
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id UNINDEXED,
                    title,
                    content,
                    tags
                );
                """
            )
            self._fts_enabled = True
        except sqlite3.OperationalError:
            self._fts_enabled = False
        conn.commit()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass
        return conn

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            tags = json.loads(row["tags_json"] or "[]")
            if not isinstance(tags, list):
                tags = []
        except ValueError:
            tags = []
        return {
            "id": row["id"],
            "scope": row["scope"],
            "kind": row["kind"],
            "source": row["source"],
            "source_ref": row["source_ref"],
            "title": row["title"],
            "content": row["content"],
            "tags": [str(t) for t in tags if str(t).strip()],
            "pinned": bool(row["pinned"]),
            "importance": round(float(row["importance"]), 3),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def _sync_fts(self, mem_id: str, title: str, content: str, tags: list[str]) -> None:
        if not self._fts_enabled:
            return
        self._conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
        self._conn.execute(
            "INSERT INTO memories_fts(id, title, content, tags) VALUES (?, ?, ?, ?)",
            (mem_id, title, content, " ".join(tags)),
        )

    def add(
        self,
        content: str,
        *,
        title: str = "",
        kind: str = "fact",
        scope: str = "global",
        source: str = "user",
        source_ref: str = "",
        tags: list[str] | None = None,
        pinned: bool = False,
        importance: float = 0.65,
        dedupe_key: str = "",
    ) -> dict[str, Any]:
        """Insert or idempotently update a memory entry (automatically scrubbing secrets and raw local paths)."""
        clean_content = scrub_local_paths(
            redact_secrets(str(content or "")), home=self.home_dir, workspace=self.workspace_dir
        ).strip()[:4000]
        if not clean_content:
            raise ValueError("memory content is required")
        clean_title = scrub_local_paths(
            redact_secrets(str(title or "")), home=self.home_dir, workspace=self.workspace_dir
        ).strip()[:140]
        if not clean_title:
            first_line = clean_content.splitlines()[0].strip(" -*#\t")
            clean_title = (first_line[:76] + "…") if len(first_line) > 77 else first_line
        clean_kind = str(kind or "fact").strip().lower()
        if clean_kind not in MEMORY_KINDS:
            clean_kind = "fact"
        clean_scope = re.sub(r"[^a-z0-9_.\-]+", "-", str(scope or "global").strip().lower()).strip("-") or "global"
        clean_source = re.sub(r"[^a-z0-9_.\-]+", "-", str(source or "user").strip().lower()).strip("-") or "user"
        clean_ref = scrub_local_paths(
            redact_secrets(str(source_ref or "")), home=self.home_dir, workspace=self.workspace_dir
        ).strip()[:260]
        clean_tags = [
            re.sub(r"[^a-z0-9_.\-]+", "-", str(t).strip().lower()).strip("-")
            for t in (tags or [])
            if str(t).strip()
        ]
        clean_tags = [t for t in dict.fromkeys(clean_tags) if t][:12]
        clamped_imp = max(0.0, min(1.0, float(importance)))
        fp = _fingerprint(dedupe_key or f"{clean_scope}|{clean_source}|{clean_ref}|{clean_content}")
        now = time.time()

        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM memories WHERE fingerprint = ? LIMIT 1",
                (fp,),
            ).fetchone()
            if existing is not None:
                mem_id = existing["id"]
                keep_pinned = int(bool(pinned) or bool(existing["pinned"]))
                new_imp = max(clamped_imp, float(existing["importance"]))
                self._conn.execute(
                    """
                    UPDATE memories
                    SET title = ?, content = ?, kind = ?, tags_json = ?, pinned = ?, importance = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        clean_title,
                        clean_content,
                        clean_kind,
                        json.dumps(clean_tags),
                        keep_pinned,
                        new_imp,
                        now,
                        mem_id,
                    ),
                )
                self._sync_fts(mem_id, clean_title, clean_content, clean_tags)
                self._conn.commit()
                row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
                return {**self._row_to_dict(row), "_updated_existing": True}

            mem_id = f"mem_{uuid.uuid4().hex[:12]}"
            self._conn.execute(
                """
                INSERT INTO memories(
                    id, scope, kind, source, source_ref, fingerprint, title, content,
                    tags_json, pinned, importance, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    clean_scope,
                    clean_kind,
                    clean_source,
                    clean_ref,
                    fp,
                    clean_title,
                    clean_content,
                    json.dumps(clean_tags),
                    int(bool(pinned)),
                    clamped_imp,
                    now,
                    now,
                ),
            )
            self._sync_fts(mem_id, clean_title, clean_content, clean_tags)
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
            return self._row_to_dict(row)

    def get(self, memory_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (str(memory_id or "").strip(),)).fetchone()
            return self._row_to_dict(row) if row else None

    def update(self, memory_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(patch, dict):
            raise ValueError("patch must be an object")
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (str(memory_id or "").strip(),)).fetchone()
            if row is None:
                return None
            cur = self._row_to_dict(row)
            title = (
                scrub_local_paths(
                    redact_secrets(str(patch["title"])), home=self.home_dir, workspace=self.workspace_dir
                ).strip()[:140]
                if "title" in patch
                else cur["title"]
            )
            content = (
                scrub_local_paths(
                    redact_secrets(str(patch["content"])), home=self.home_dir, workspace=self.workspace_dir
                ).strip()[:4000]
                if "content" in patch
                else cur["content"]
            )
            if not content:
                raise ValueError("memory content cannot be empty")
            if not title:
                first_line = content.splitlines()[0].strip(" -*#\t")
                title = (first_line[:76] + "…") if len(first_line) > 77 else first_line
            kind = str(patch.get("kind") or cur["kind"]).strip().lower()
            if kind not in MEMORY_KINDS:
                kind = cur["kind"]
            pinned = bool(patch["pinned"]) if "pinned" in patch else cur["pinned"]
            importance = (
                max(0.0, min(1.0, float(patch["importance"]))) if "importance" in patch else cur["importance"]
            )
            tags = cur["tags"]
            if "tags" in patch and isinstance(patch["tags"], list):
                tags = [
                    re.sub(r"[^a-z0-9_.\-]+", "-", str(t).strip().lower()).strip("-")
                    for t in patch["tags"]
                    if str(t).strip()
                ][:12]
            now = time.time()
            self._conn.execute(
                """
                UPDATE memories
                SET title = ?, content = ?, kind = ?, tags_json = ?, pinned = ?, importance = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, content, kind, json.dumps(tags), int(pinned), importance, now, cur["id"]),
            )
            self._sync_fts(cur["id"], title, content, tags)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM memories WHERE id = ?", (cur["id"],)).fetchone()
            return self._row_to_dict(updated)

    def delete(self, memory_id: str) -> bool:
        mid = str(memory_id or "").strip()
        if not mid:
            return False
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
            if self._fts_enabled:
                self._conn.execute("DELETE FROM memories_fts WHERE id = ?", (mid,))
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self, *, source: str = "", scope: str = "") -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if source:
            clauses.append("source = ?")
            params.append(source.strip().lower())
        if scope:
            clauses.append("scope = ?")
            params.append(scope.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            if where:
                ids = [r["id"] for r in self._conn.execute(f"SELECT id FROM memories {where}", params).fetchall()]
                if not ids:
                    return 0
                cur = self._conn.execute(f"DELETE FROM memories {where}", params)
                if self._fts_enabled:
                    for mid in ids:
                        self._conn.execute("DELETE FROM memories_fts WHERE id = ?", (mid,))
            else:
                cur = self._conn.execute("DELETE FROM memories")
                if self._fts_enabled:
                    self._conn.execute("DELETE FROM memories_fts")
            self._conn.commit()
            return int(cur.rowcount or 0)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()["n"])
            pinned = int(self._conn.execute("SELECT COUNT(*) AS n FROM memories WHERE pinned = 1").fetchone()["n"])
            by_source: dict[str, int] = {}
            for row in self._conn.execute("SELECT source, COUNT(*) AS n FROM memories GROUP BY source").fetchall():
                by_source[str(row["source"])] = int(row["n"])
        return {"total": total, "pinned": pinned, "by_source": by_source}

    def search(
        self,
        query: str = "",
        *,
        scope: str = "",
        source: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search memories using FTS5 BM25 + pinned/importance boost (or list recent when `query` is empty)."""
        clamped_limit = max(1, min(100, int(limit or 20)))
        clean_scope = str(scope or "").strip().lower()
        clean_source = str(source or "").strip().lower()
        tokens = _tokenize_query(query)

        scope_clause = ""
        filter_params: list[Any] = []
        if clean_scope and clean_scope != "all":
            scope_clause += " AND m.scope IN ('global', ?)"
            filter_params.append(clean_scope)
        if clean_source:
            scope_clause += " AND m.source = ?"
            filter_params.append(clean_source)

        with self._lock:
            if not tokens:
                rows = self._conn.execute(
                    f"""
                    SELECT m.* FROM memories m
                    WHERE 1=1 {scope_clause}
                    ORDER BY m.pinned DESC, m.importance DESC, m.updated_at DESC
                    LIMIT ?
                    """,
                    (*filter_params, clamped_limit),
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]

            if self._fts_enabled:
                # Quote each token safely and allow prefix matching: "tok1"* OR "tok2"*
                fts_expr = " OR ".join(f'"{t.replace(chr(34), "")}"*' for t in tokens)
                try:
                    rows = self._conn.execute(
                        f"""
                        SELECT m.*, bm25(memories_fts, 0.0, 2.5, 1.0, 1.5) AS rank_score
                        FROM memories_fts
                        JOIN memories m ON m.id = memories_fts.id
                        WHERE memories_fts MATCH ? {scope_clause}
                        ORDER BY m.pinned DESC, (rank_score - m.importance * 2.0) ASC, m.updated_at DESC
                        LIMIT ?
                        """,
                        (fts_expr, *filter_params, clamped_limit),
                    ).fetchall()
                    return [self._row_to_dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass

            # Fallback token-overlap LIKE search
            like_clauses = " OR ".join("(LOWER(m.title) LIKE ? OR LOWER(m.content) LIKE ?)" for _ in tokens)
            like_params: list[Any] = []
            for t in tokens:
                pat = f"%{t}%"
                like_params.extend([pat, pat])
            rows = self._conn.execute(
                f"""
                SELECT m.* FROM memories m
                WHERE ({like_clauses}) {scope_clause}
                ORDER BY m.pinned DESC, m.importance DESC, m.updated_at DESC
                LIMIT ?
                """,
                (*like_params, *filter_params, clamped_limit),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def recall_for_turn(
        self,
        user_text: str,
        *,
        entity: str = "",
        max_items: int = 6,
        max_chars: int = 1400,
    ) -> list[dict[str, Any]]:
        """Retrieve a compact, high-signal set of pinned + query-relevant memories for a live turn."""
        scope = str(entity or "").strip().lower()
        picked: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        with self._lock:
            # 1. Always consider top pinned items first
            pinned_params: list[Any] = []
            scope_sql = ""
            if scope:
                scope_sql = "AND scope IN ('global', ?)"
                pinned_params.append(scope)
            pinned_rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                WHERE pinned = 1 {scope_sql}
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
                """,
                (*pinned_params, max(1, max_items // 2 + 1)),
            ).fetchall()
            for r in pinned_rows:
                item = self._row_to_dict(r)
                seen_ids.add(item["id"])
                picked.append(item)

        # 2. Query-matched items
        if user_text and user_text.strip():
            matched = self.search(user_text, scope=scope, limit=max_items * 2)
            for item in matched:
                if item["id"] in seen_ids:
                    continue
                seen_ids.add(item["id"])
                picked.append(item)
                if len(picked) >= max_items:
                    break

        # 3. If query had no keyword hits yet we have recent explicit user/decision facts, include top 2
        if len(picked) < min(2, max_items):
            with self._lock:
                recent_params: list[Any] = []
                scope_sql = ""
                if scope:
                    scope_sql = "AND scope IN ('global', ?)"
                    recent_params.append(scope)
                recent_rows = self._conn.execute(
                    f"""
                    SELECT * FROM memories
                    WHERE kind IN ('preference', 'fact', 'decision', 'project', 'imported') {scope_sql}
                    ORDER BY pinned DESC, importance DESC, updated_at DESC
                    LIMIT 3
                    """,
                    recent_params,
                ).fetchall()
                for r in recent_rows:
                    item = self._row_to_dict(r)
                    if item["id"] not in seen_ids:
                        seen_ids.add(item["id"])
                        picked.append(item)
                    if len(picked) >= max_items:
                        break

        # Enforce strict character budget
        budgeted: list[dict[str, Any]] = []
        used = 0
        for item in picked[:max_items]:
            line_len = len(item["title"]) + len(item["content"]) + 24
            if budgeted and used + line_len > max_chars:
                continue
            budgeted.append(item)
            used += line_len
        return budgeted

    def format_turn_context(
        self,
        user_text: str,
        *,
        entity: str = "",
        max_items: int = 6,
        max_chars: int = 1400,
    ) -> str:
        """Render recalled memories into a Knowledge-Compressed Memory Brief for system_hint."""
        items = self.recall_for_turn(user_text, entity=entity, max_items=max_items, max_chars=max_chars)
        if not items:
            return ""
        lines = [
            "[Verified Local Memory — use naturally when relevant; never invent facts beyond these:]"
        ]
        for item in items:
            src_tag = f" ({item['source']})" if item["source"] not in ("user", "call") else ""
            snippet = re.sub(r"\s+", " ", item["content"]).strip()
            if len(snippet) > 260:
                snippet = snippet[:259].rstrip() + "…"
            if item["title"] and item["title"].lower() not in snippet[: len(item["title"]) + 8].lower():
                lines.append(f"- {item['title']}{src_tag}: {snippet}")
            else:
                lines.append(f"- {snippet}{src_tag}")
        return "\n".join(lines)

    def observe_turn(
        self,
        user_text: str,
        reply_text: str = "",
        *,
        entity: str = "",
        tool_summaries: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Extract high-signal user instructions/preferences or completed Co-Pilot outcomes automatically."""
        saved: list[dict[str, Any]] = []
        clean_user = redact_secrets(str(user_text or "")).strip()
        if not clean_user or clean_user.startswith("("):
            return saved

        m_rem = _EXPLICIT_REMEMBER_RE.search(clean_user) if "?" not in clean_user else None
        if m_rem:
            fact = m_rem.group(1).strip().rstrip(".!?")
            if len(fact) >= 8:
                saved.append(
                    self.add(
                        fact,
                        kind="preference",
                        scope=entity or "global",
                        source="call",
                        pinned=True,
                        importance=0.9,
                    )
                )

        if not m_rem:
            m_pref = _PREFERENCE_RE.search(clean_user)
            if m_pref and "?" not in clean_user:
                statement = clean_user[:320].strip()
                if len(statement) >= 10:
                    saved.append(
                        self.add(
                            statement,
                            kind="preference",
                            scope="global",
                            source="call",
                            importance=0.8,
                        )
                    )

        if tool_summaries:
            digest = "; ".join(s.strip() for s in tool_summaries if s.strip())[:360]
            if digest:
                saved.append(
                    self.add(
                        f"Task: {clean_user[:140]} -> {digest}",
                        title=f"Co-Pilot: {clean_user[:54]}",
                        kind="episode",
                        scope=entity or "global",
                        source="call",
                        importance=0.6,
                    )
                )
        return saved

    def discover_sources(self, *, workspace_dir: Path | str | None = None) -> list[dict[str, Any]]:
        ws = Path(workspace_dir).expanduser().resolve() if workspace_dir else self.workspace_dir
        raw = discover_external_memory_files(home=self.home_dir, workspace=ws)
        labels = {
            "claude-code": "Claude Code (CLAUDE.md & Project Memories)",
            "antigravity": "Google Antigravity (GEMINI.md, Brain Plans & Plugin Rules)",
            "hermes": "Hermes Agent (SOUL.md & Memories)",
            "codex": "Codex (AGENTS.md & Memories)",
            "cursor": "Cursor Rules (.cursorrules)",
            "workspace": "Workspace AGENTS.md",
        }
        existing_counts = self.stats()["by_source"]
        out: list[dict[str, Any]] = []
        for src in EXTERNAL_SOURCES:
            files = raw.get(src) or []
            card_total = sum(int(f["card_count"]) for f in files)
            out.append(
                {
                    "id": src,
                    "label": labels.get(src, src),
                    "available": bool(files),
                    "file_count": len(files),
                    "card_count": card_total,
                    "imported_count": int(existing_counts.get(src, 0)),
                    "files": [
                        {
                            "display_path": f["display_path"],
                            "card_count": f["card_count"],
                            "preview_titles": f["preview_titles"],
                        }
                        for f in files
                    ],
                }
            )
        return out

    def import_sources(
        self,
        sources: list[str] | None = None,
        *,
        workspace_dir: Path | str | None = None,
        scope: str = "global",
    ) -> dict[str, Any]:
        """Idempotently ingest selected external memory sources into the local memory vault."""
        wanted = [str(s).strip().lower() for s in (sources or list(EXTERNAL_SOURCES)) if str(s).strip()]
        if "all" in wanted:
            wanted = list(EXTERNAL_SOURCES)
        unknown = [s for s in wanted if s not in EXTERNAL_SOURCES]
        if unknown:
            raise ValueError(f"Unsupported memory source(s): {', '.join(unknown)}")

        ws = Path(workspace_dir).expanduser().resolve() if workspace_dir else self.workspace_dir
        discovered = discover_external_memory_files(home=self.home_dir, workspace=ws)

        imported = 0
        updated = 0
        per_source: dict[str, dict[str, int]] = {}
        for src in wanted:
            src_new = 0
            src_upd = 0
            for f in discovered.get(src, []):
                disp_path = f["display_path"]
                for idx, (card_title, card_body) in enumerate(f["cards"]):
                    res = self.add(
                        card_body,
                        title=card_title,
                        kind="imported",
                        scope=scope,
                        source=src,
                        source_ref=disp_path,
                        tags=[src],
                        importance=0.72 if src in ("workspace", "claude-code", "antigravity", "hermes") else 0.65,
                        dedupe_key=f"import|{src}|{disp_path}|{idx}|{card_title}",
                    )
                    if res.pop("_updated_existing", False):
                        updated += 1
                        src_upd += 1
                    else:
                        imported += 1
                        src_new += 1
            per_source[src] = {"imported": src_new, "updated": src_upd}

        return {
            "ok": True,
            "imported": imported,
            "updated": updated,
            "per_source": per_source,
            "stats": self.stats(),
        }


MEMORY_STORE_KEY: Any = (
    web.AppKey("memory_store", MemoryStore) if hasattr(web, "AppKey") else "memory_store"
)


def mount_memory_routes(app: web.Application, *, store: MemoryStore, bridge: Any = None) -> MemoryStore:
    app[MEMORY_STORE_KEY] = store
    if bridge is not None:
        bridge.memory_store = store

    async def _on_cleanup(_app: web.Application) -> None:
        store.close()

    app.on_cleanup.append(_on_cleanup)

    async def list_memories(req: web.Request) -> web.Response:
        q = str(req.query.get("q") or "").strip()
        scope = str(req.query.get("scope") or "").strip()
        source = str(req.query.get("source") or "").strip()
        try:
            limit = int(req.query.get("limit") or 30)
        except ValueError:
            limit = 30
        items = store.search(q, scope=scope, source=source, limit=limit)
        return web.json_response({"ok": True, "memories": items, "stats": store.stats()})

    async def create_memory(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        try:
            item = store.add(
                str(body.get("content") or ""),
                title=str(body.get("title") or ""),
                kind=str(body.get("kind") or "fact"),
                scope=str(body.get("scope") or "global"),
                source=str(body.get("source") or "user"),
                tags=body.get("tags") if isinstance(body.get("tags"), list) else None,
                pinned=bool(body.get("pinned", False)),
                importance=float(body.get("importance", 0.75)),
            )
            item.pop("_updated_existing", None)
            return web.json_response({"ok": True, "memory": item, "stats": store.stats()})
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def update_memory(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        try:
            updated = store.update(req.match_info["memory_id"], body)
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        if updated is None:
            return web.json_response({"ok": False, "error": "memory not found"}, status=404)
        return web.json_response({"ok": True, "memory": updated, "stats": store.stats()})

    async def delete_memory(req: web.Request) -> web.Response:
        deleted = store.delete(req.match_info["memory_id"])
        return web.json_response({"ok": True, "deleted": deleted, "stats": store.stats()})

    async def clear_memories(req: web.Request) -> web.Response:
        body: dict[str, Any] = {}
        if req.can_read_body:
            try:
                raw = await req.read()
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        removed = store.clear(
            source=str(body.get("source") or ""),
            scope=str(body.get("scope") or ""),
        )
        return web.json_response({"ok": True, "removed": removed, "stats": store.stats()})

    async def get_sources(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "sources": store.discover_sources(), "stats": store.stats()})

    async def post_import(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        raw_sources = body.get("sources")
        if raw_sources is not None and not isinstance(raw_sources, list):
            return web.json_response({"ok": False, "error": "sources must be a list"}, status=400)
        try:
            res = store.import_sources(
                raw_sources,
                scope=str(body.get("scope") or "global"),
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    app.router.add_get("/v1/memory", list_memories)
    app.router.add_post("/v1/memory", create_memory)
    app.router.add_get("/v1/memory/sources", get_sources)
    app.router.add_post("/v1/memory/import", post_import)
    app.router.add_post("/v1/memory/clear", clear_memories)
    app.router.add_put("/v1/memory/{memory_id}", update_memory)
    app.router.add_delete("/v1/memory/{memory_id}", delete_memory)
    return store


__all__ = [
    "EXTERNAL_SOURCES",
    "MEMORY_KINDS",
    "MEMORY_STORE_KEY",
    "MemoryStore",
    "discover_external_memory_files",
    "mount_memory_routes",
    "redact_secrets",
    "sanitize_display_path",
    "scrub_local_paths",
]
