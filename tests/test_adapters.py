# SPDX-License-Identifier: Apache-2.0
"""A local Claude Code session as an avatar's mind: one session for the whole call, whatever interrupts it."""

import asyncio
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aiohttp import web
from aiohttp.test_utils import TestServer

from bridge.adapters import AnthropicSSEAdapter, ClaudeCodeAdapter

# Speaks the stream-json protocol the way Claude Code does: one session that counts its turns, a reply
# that streams word by word, an interrupt request that ends the reply with a `result`, and, like the
# real one, an interrupt *signal* that ends the session.
FAKE_CLAUDE = r'''#!/usr/bin/env python3
import json, sys, threading, time
stop = threading.Event(); out = threading.Lock(); turns = 0
def emit(obj):
    with out:
        sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
def reply(n, words):
    for i in range(words):
        if stop.is_set():
            emit({"type": "result", "subtype": "error_during_execution", "is_error": True}); return
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": f"turn{n}-word{i} "}}})
        time.sleep(0.02)
    emit({"type": "result", "subtype": "success", "is_error": False})
for line in sys.stdin:
    msg = json.loads(line)
    if msg["type"] == "control_request" and msg["request"]["subtype"] == "interrupt":
        stop.set(); emit({"type": "control_response", "response": {"subtype": "success", "request_id": msg["request_id"]}})
    elif msg["type"] == "user":
        turns += 1; stop.clear()
        text = msg["message"]["content"][0]["text"]
        threading.Thread(target=reply, args=(turns, 200 if "long" in text else 3), daemon=True).start()
'''


class ClaudeCodeSession(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        binary = Path(tmp.name) / "claude"
        binary.write_text(FAKE_CLAUDE)
        os.chmod(binary, 0o755)
        self.bot = ClaudeCodeAdapter(binary=str(binary))
        self.addAsyncCleanup(self.bot.close)

    async def say(self, text: str, *, hear_only: int = 0, tell_it: bool = True) -> str:
        """One turn. With hear_only, walk away after that many words, as someone who starts talking does."""
        heard = ""
        turn = self.bot.stream_turn(text)
        async for ev in turn:
            self.assertNotEqual(ev.kind, "error", ev.error)
            heard += ev.text if ev.kind == "text_delta" else ""
            if hear_only and len(heard.split()) >= hear_only:
                if tell_it:
                    await self.bot.notify_barge_in()
                await turn.aclose()
                break
        return heard.strip()

    async def test_someone_starting_to_speak_between_turns_does_not_end_the_session(self):
        self.assertEqual(await self.say("hello"), "turn1-word0 turn1-word1 turn1-word2")
        await self.bot.notify_barge_in()  # the gateway says so every time the microphone hears speech
        await asyncio.sleep(0.1)
        self.assertEqual(await self.say("and again"), "turn2-word0 turn2-word1 turn2-word2")  # same session: it remembers

    async def test_a_reply_cut_short_stops_and_the_next_turn_hears_only_its_own_answer(self):
        heard = await self.say("a long one", hear_only=2)
        self.assertTrue(heard.startswith("turn1-word0"))
        self.assertEqual(await self.say("next"), "turn2-word0 turn2-word1 turn2-word2")
        self.assertEqual(await self.say("and next"), "turn3-word0 turn3-word1 turn3-word2")

    async def test_a_turn_dropped_without_a_word_does_not_hold_up_the_next(self):
        """A typed line replaces the turn in progress by cancelling it: nobody tells the session to stop."""
        await self.say("a long one", hear_only=2, tell_it=False)  # four seconds of reply still to come
        started = asyncio.get_running_loop().time()
        self.assertEqual(await self.say("next"), "turn2-word0 turn2-word1 turn2-word2")  # same session
        self.assertLess(asyncio.get_running_loop().time() - started, 2.0)

    async def test_a_session_that_died_is_started_again(self):
        await self.say("hello")
        self.bot._proc.kill()
        await self.bot._proc.wait()
        self.assertEqual(await self.say("still there?"), "turn1-word0 turn1-word1 turn1-word2")  # a new session


class ClaudeOverTheApi(unittest.IsolatedAsyncioTestCase):
    """A spoken reply wants its first word now, and thinking is paid for out of the reply's token cap."""

    async def asked(self, model: str) -> dict:
        seen: list[dict] = []

        async def messages(req: web.Request) -> web.Response:
            seen.append(await req.json())
            said = 'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi."}}\n\n'
            return web.Response(text=said + 'data: {"type": "message_stop"}\n\n', content_type="text/event-stream")

        api = web.Application()
        api.router.add_post("/v1/messages", messages)
        server = TestServer(api)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        bot = AnthropicSSEAdapter(api_key="sk-test", model=model, base_url=str(server.make_url("")), max_tokens=220)
        self.addAsyncCleanup(bot.close)
        self.assertEqual([ev.kind for ev in [ev async for ev in bot.stream_turn("hello")]], ["text_delta", "turn_end"])
        return seen[0]

    async def test_thinking_is_turned_off_the_way_each_model_accepts(self):
        haiku = await self.asked("claude-haiku-5-5")
        self.assertEqual((haiku["thinking"], haiku["max_tokens"]), ({"type": "disabled"}, 220))
        self.assertEqual((await self.asked("claude-sonnet-5-5"))["thinking"], {"type": "between_tools"})

    async def test_a_model_that_always_thinks_is_asked_for_little_and_given_room(self):
        opus = await self.asked("claude-opus-5-5")
        self.assertNotIn("thinking", opus)
        self.assertEqual(opus["output_config"], {"effort": "low"})
        self.assertGreater(opus["max_tokens"], 220)

    async def test_another_makers_model_on_this_api_is_sent_nothing_it_may_not_know(self):
        other = await self.asked("some-other-model")
        self.assertEqual(sorted(other), ["max_tokens", "messages", "model", "stream", "system"])


FAKE_COWORK_CLAUDE = r'''#!/usr/bin/env python3
import json, sys

for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") != "user":
        continue
    blocks = msg["message"]["content"]
    has_img = any(b.get("type") == "image" and b.get("source", {}).get("data") == "QUJD" for b in blocks)
    # 1. Pre-tool spoken chunk (no trailing space, testing multi-message space insertion)
    sys.stdout.write(json.dumps({"type": "stream_event", "event": {"type": "message_start", "message": {"id": "m1"}}}) + "\n")
    sys.stdout.write(json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Checking screen."}}}) + "\n")
    sys.stdout.write(json.dumps({"type": "assistant", "message": {"id": "m1", "content": [
        {"type": "text", "text": "Checking screen."},
        {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": "pytest -q", "description": "Run tests"}},
    ]}}) + "\n")
    sys.stdout.flush()

    # 2. Ask host for permission via stdio control_request
    sys.stdout.write(json.dumps({
        "type": "control_request",
        "request_id": "perm_1",
        "request": {"subtype": "can_use_tool", "tool_name": "Bash", "input": {"command": "pytest -q"}},
    }) + "\n")
    sys.stdout.flush()
    resp_line = sys.stdin.readline()
    perm = json.loads(resp_line)["response"]["response"]
    allowed = perm.get("behavior") == "allow"

    # 3. Emit tool_result + second assistant message
    sys.stdout.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu_1", "content": "12 passed" if allowed else "denied", "is_error": not allowed}
    ]}}) + "\n")
    final_txt = f"Image={has_img}, allowed={allowed}."
    sys.stdout.write(json.dumps({"type": "assistant", "message": {"id": "m2", "content": [{"type": "text", "text": final_txt}]}}) + "\n")
    sys.stdout.write(json.dumps({"type": "result", "subtype": "success", "is_error": False}) + "\n")
    sys.stdout.flush()
'''


class ClaudeCoworkVisionHudAndPermissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_cowork_forwards_screen_image_emits_hud_actions_and_gates_permissions(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        binary = Path(tmp.name) / "claude-cowork"
        binary.write_text(FAKE_COWORK_CLAUDE)
        os.chmod(binary, 0o755)

        seen_approvals: list[tuple[str, dict]] = []

        async def _approve(tool_name: str, tool_input: dict, _cancel) -> tuple[bool, str]:
            seen_approvals.append((tool_name, tool_input))
            return True, "allow_once"

        bot = ClaudeCodeAdapter(
            binary=str(binary),
            cowork_mode=True,
            approval_handler=_approve,
        )
        self.addAsyncCleanup(bot.close)

        texts: list[str] = []
        actions: list[dict] = []
        async for ev in bot.stream_turn("Run tests on this screen", snapshot_b64="data:image/jpeg;base64,QUJD"):
            if ev.kind == "text_delta":
                texts.append(ev.text)
            elif ev.kind == "action":
                actions.append(ev.meta)

        self.assertEqual("".join(texts), "Checking screen. Image=True, allowed=True.")
        self.assertEqual(len(seen_approvals), 1)
        self.assertEqual(seen_approvals[0][0], "Bash")
        self.assertEqual([a["status"] for a in actions], ["running", "ok"])
        self.assertEqual(actions[0]["source"], "cowork")
        self.assertIn("pytest -q", actions[0]["headline"])
        self.assertEqual(actions[1]["summary"], "12 passed")


class FakeCoworkClaudeWithArgs(unittest.IsolatedAsyncioTestCase):
    async def test_permission_prompt_stdio_passes_manual_permission_mode(self) -> None:
        import json

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args_file = Path(tmp.name) / "argv.json"
        binary = Path(tmp.name) / "claude-argv"
        binary.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            f"open({str(args_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
            "for line in sys.stdin:\n"
            "    msg = json.loads(line)\n"
            "    if msg.get('type') == 'user':\n"
            "        sys.stdout.write(json.dumps({'type': 'assistant', 'message': {'id': 'm1', 'content': [{'type': 'text', 'text': 'ok'}]}}) + '\\n')\n"
            "        sys.stdout.write(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False}) + '\\n')\n"
            "        sys.stdout.flush()\n"
        )
        os.chmod(binary, 0o755)
        bot = ClaudeCodeAdapter(binary=str(binary), cowork_mode=True)
        self.addAsyncCleanup(bot.close)
        out = [ev.text async for ev in bot.stream_turn("ping") if ev.kind == "text_delta"]
        self.assertEqual("".join(out), "ok")
        argv = json.loads(args_file.read_text())
        self.assertIn("--permission-prompt-tool", argv)
        self.assertIn("--permission-mode", argv)
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "manual")


if __name__ == "__main__":
    unittest.main()
