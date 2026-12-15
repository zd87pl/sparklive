# SPDX-License-Identifier: Apache-2.0
"""Stateless real-time embodiment layer for SparkLive.

Gives ANY external bot (Hermes, Claude Code, Codex, OpenClaw, Ollama, or custom agents)
natural conversational delivery without requiring a separate private cognitive runtime:
  - Live token-to-clause streaming splitter with fresh-KV `[whispering]` chunk isolation
  - One tone for a reply: a cue the bot writes (`[whispering]`, `[excited]`) holds from sentence to
    sentence until it writes another or `[normal]`
  - Expressive Drama 3 voice-register steering (warm/curious/playful/excited/soft/thoughtful)
    using official Drama 3 sampling (`temp=1.00-1.05, top_p=0.90-0.91, top_k=30, tower=1.00/0.90`)
  - Self-calibrating human vocal prosody EMA tracker (consumes Parakeet's zero-latency CPU prosody)
  - Optional opportunistic SparkScore voiceTone + vision facial-expression cueing & mirror bias
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import time
from typing import Any

VOICE_REGISTERS: tuple[str, ...] = (
    "warm",
    "curious",
    "playful",
    "excited",
    "soft",
    "thoughtful",
)

REGISTER_PROFILES: dict[str, dict[str, Any]] = {
    "warm": {
        "voice_register": "warm",
        "cue": "",
        "followup_cue": "",
        "temperature": 1.00,
        "top_p": 0.90,
        "top_k": 30,
        "tower_temperature": 1.00,
        "tower_top_p": 0.90,
        "cfg_gamma": 1.0,
        "mood": "warm",
    },
    "curious": {
        "voice_register": "curious",
        "cue": "[curious]",
        "followup_cue": "[curious]",
        "temperature": 1.03,
        "top_p": 0.90,
        "top_k": 30,
        "tower_temperature": 1.00,
        "tower_top_p": 0.90,
        "cfg_gamma": 1.0,
        "mood": "curious",
    },
    "playful": {
        "voice_register": "playful",
        "cue": "[playful]",
        "followup_cue": "[playful]",
        "temperature": 1.05,
        "top_p": 0.91,
        "top_k": 30,
        "tower_temperature": 1.00,
        "tower_top_p": 0.90,
        "cfg_gamma": 1.0,
        "mood": "smile",
    },
    "excited": {
        "voice_register": "excited",
        "cue": "[excited]",
        "followup_cue": "[excited]",
        "temperature": 1.05,
        "top_p": 0.91,
        "top_k": 30,
        "tower_temperature": 1.00,
        "tower_top_p": 0.90,
        "cfg_gamma": 1.0,
        "mood": "smile",
    },
    "soft": {
        "voice_register": "soft",
        "cue": "[softly]",
        "followup_cue": "[softly]",
        "temperature": 1.00,
        "top_p": 0.90,
        "top_k": 30,
        "tower_temperature": 1.00,
        "tower_top_p": 0.90,
        "cfg_gamma": 1.0,
        "mood": "warm",
    },
    "thoughtful": {
        "voice_register": "thoughtful",
        "cue": "[thoughtful]",
        "followup_cue": "[thoughtful]",
        "temperature": 1.00,
        "top_p": 0.90,
        "top_k": 30,
        "tower_temperature": 1.00,
        "tower_top_p": 0.90,
        "cfg_gamma": 1.0,
        "mood": "think",
    },
}

# A whisper is spoken on the main voice: an engine with no reference for a register falls back to
# it. Measured on a studio-built avatar, one whispered sentence a take: whispered in 12 of 16 on the
# main voice, 5 of 16 on the soft mood's voice and 1 of 16 on the thoughtful one, whose references
# pull it back to speech. It has a name of its own because the engine joins queued sentences that
# share a register into one pass: a whisper joined to speech comes out spoken, or the speech whispered.
REGISTER_PROFILES["whisper"] = {
    **REGISTER_PROFILES["warm"],
    "voice_register": "whisper",
    "cue": "[whispering]",
    "followup_cue": "[whispering]",
}

TONE_TO_DIRECTIVE: dict[str, dict[str, str]] = {
    "warm": {"voice_register": "warm", "cue": "", "followup_cue": ""},
    "smile": {"voice_register": "warm", "cue": "[warm]", "followup_cue": ""},
    "curious": {"voice_register": "curious", "cue": "[curious]", "followup_cue": "[curious]"},
    "playful": {"voice_register": "playful", "cue": "[playful]", "followup_cue": "[playful]"},
    "smug": {"voice_register": "playful", "cue": "[teasing]", "followup_cue": "[playful]"},
    "amused": {"voice_register": "playful", "cue": "[laughs softly]", "followup_cue": "[playful]"},
    "laugh": {"voice_register": "playful", "cue": "[laughs]", "followup_cue": "[playful]"},
    "sarcastic": {"voice_register": "playful", "cue": "[sarcastic]", "followup_cue": "[playful]"},
    "excited": {"voice_register": "excited", "cue": "[excited]", "followup_cue": "[excited]"},
    "surprised": {"voice_register": "excited", "cue": "[surprised]", "followup_cue": "[excited]"},
    "soft": {"voice_register": "soft", "cue": "[softly]", "followup_cue": "[softly]"},
    "whisper": {"voice_register": "whisper", "cue": "[whispering]", "followup_cue": "[whispering]"},
    "frown": {"voice_register": "soft", "cue": "[sighs] [softly]", "followup_cue": "[softly]"},
    "thoughtful": {"voice_register": "thoughtful", "cue": "[thoughtful]", "followup_cue": "[thoughtful]"},
    "think": {"voice_register": "thoughtful", "cue": "[thoughtful]", "followup_cue": "[thoughtful]"},
    "neutral": {"voice_register": "thoughtful", "cue": "", "followup_cue": ""},
}

_INLINE_CUE_RE = re.compile(
    r"\[([^\]]{1,40})\]|<((?:whisper|whispers|whispering|faster|slower|soft|laugh|chuckle|sigh)[^>]*)>",
    re.I,
)
# After cleaning, a whisper begins with `[whispering]` and a tone ends with `[normal]`. Each starts a
# piece of its own: a whisper comes out unvoiced only at the start of a fresh chunk.
_TONE_SPLIT_RE = re.compile(r"(?=\[(?:whispering|normal)\])", re.I)
_NORMAL_CUE_RE = re.compile(r"\[normal\]\s*", re.I)
# Cues for something that happens once, a sound or a movement. Every other cue is a tone of voice,
# and holds.
_MOMENT_CUE_RE = re.compile(
    r"\b(?:laugh|chuckl|giggl|snicker|snort|sigh|gasp|groan|breath(?:es?)?\b|exhal|inhal|cough|sniff|sobs?\b|"
    r"yawn|gulp|hums?\b|clears|pause|beat\b|wav(?:e|ing)|nod|shak|tilt|wink|blink|shrug|fidget|glar|scowl|"
    r"wide-eyed|look|glanc|star(?:es?|ing)\b|roll|thumb|lean|points?\b|clap|smiles\b|grins\b|smirks\b)",
    re.I,
)
_CUE_WORDS_RE = re.compile(r"[a-z][a-z' -]{1,30}", re.I)  # a direction, not a footnote or a number
_MARKDOWN_STRIP_RE = re.compile(r"```[\s\S]*?```|`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*|\[([^\]]+)\]\([^)]+\)")
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")
_ABBREV_END_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|etc|e\.g|i\.e)\.$", re.I)
_LAUGH_TEXT_RE = re.compile(r"\b(?:ha(?:ha)+|he(?:he)+|heh)\b", re.I)

_SOFT_RE = re.compile(
    r"\b(?:take a breath|i'm right here|i'm sorry|so sorry|sounds rough|hard day|rough day|"
    r"no rush|take your time|must hurt|that hurts|that's heavy|be gentle|quietly|softly|whisper|breathe)\b",
    re.I,
)
_PLAYFUL_RE = re.compile(
    r"\b(?:come on,|real talk|caught you|red-handed|don't tell me|plot twist|fair enough|"
    r"guilty as charged|just kidding|teasing you|haha|hehe|heh)\b",
    re.I,
)
_EXCITED_RE = re.compile(
    r"\b(?:look at this|you have to see|first try|changes everything|oh,?\s*nice|hell yeah|"
    r"no way|whoa|amazing|incredible|awesome|so cool|crushed it|nailed it|i'm excited|"
    r"love that|can't wait|there (?:he|she|you) (?:is|are)|welcome back|you're back)\b",
    re.I,
)
_EXCITED_NEG_RE = re.compile(r"\b(?:sorry|ouch|ugh|dammit|damn|stop|careful|watch out|hurts?|worried|sad|hate)\b", re.I)
_CURIOUS_RE = re.compile(
    r"^(?:wait(?: a second)?|hold on|hang on|curious|wait,\s*really|seriously\?|"
    r"have you noticed|how did|what if|why does|could we|would you)\b",
    re.I,
)
_THOUGHTFUL_RE = re.compile(
    r"\b(?:honestly,|i've been thinking|the truth is|sitting with|makes sense|on paper|from the inside)\b",
    re.I,
)

VOICE_TONE_CRITERIA: dict[str, str] = {
    "warm": "Warm, friendly, appreciative, greeting, or glad to talk",
    "curious": "Curious, interested, asking or exploring ideas",
    "playful": "Playful, teasing, witty, or light banter",
    "amused": "Funny moment, warm chuckle",
    "excited": "Enthusiastic, delighted, or energized",
    "soft": "Gentle, empathetic, quiet, or reflective",
    "thoughtful": "Thoughtful, earnest, or sincere",
    "surprised": "Startled, amazed, or pleasantly surprised",
    "neutral": "Flat, purely matter-of-fact command or mundane status",
}

VISION_EMOTION_CRITERIA: dict[str, str] = {
    "none": "No person visible",
    "laughing": "Laughing, chuckling, or open-mouthed amused grin",
    "smiling": "Smiling warmly or pleased",
    "animated": "Excited, energetic, or lively animated expression",
    "relaxed": "Calm, comfortable, or neutral",
    "focused": "Concentrating, reading, or thoughtful",
    "skeptical": "Raised eyebrow, wry, or doubtful look",
    "tired": "Fatigued, yawning, rubbing eyes, or sleepy",
    "frustrated": "Frowning, furrowed brow, annoyed, or stressed",
    "surprised": "Startled, wide-eyed, or amazed",
}

# How lively the moment is, asked of the scorer with every turn and every look through the
# camera. The engine rests the avatar for longer between accents when it is quiet and for less
# when it is lively.
ENERGY_QUESTION: dict[str, Any] = {
    "type": "score",
    "instructions": "How lively is this moment?",
    "criteria": [
        "Very quiet, tired, sad or withdrawn",
        "Calm and low-key",
        "Ordinary, even conversation",
        "Lively, engaged or animated",
        "Very excited, laughing or intense",
    ],
}
ENERGY_WHEN_ALONE = 0.25  # nobody on camera: calm

VISION_ATTENTION_CRITERIA: dict[str, str] = {
    "absent": "No person present",
    "engaged_here": "Facing toward the monitor or camera (including looking slightly below the lens at the screen)",
    "looking_away": "Head clearly turned far to the side, looking at a phone, or facing away from the desk",
    "stepping_away": "Standing or walking away",
}

VISUAL_MIRROR_MOOD: dict[str, str] = {
    "laughing": "smile",
    "smiling": "smile",
    "happy": "smile",
    "animated": "smile",
    "tired": "warm",
    "frustrated": "warm",
    "surprised": "curious",
}


_VOCAL_CUE_TAGS = frozenset(
    {
        "whisper",
        "whispers",
        "whispering",
        "soft",
        "sigh",
        "sighs",
        "laugh",
        "laughs",
        "chuckle",
        "excited",
        "normal",
    }
)
_BLOCK_HTML_TAGS = frozenset(
    {
        "br",
        "hr",
        "p",
        "div",
        "li",
        "ul",
        "ol",
        "tr",
        "td",
        "th",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "section",
        "article",
        "header",
        "footer",
        "pre",
    }
)


class StreamingHtmlTagFilter:
    """Streaming filter that strips HTML tags (e.g. `<span>...</span>`, `<p>`, `<br>`) across chunk boundaries.

    Preserves non-HTML angle brackets (`3 < 5`, `I <3 this`), square-bracket stage cues (`[laughs]`,
    `[whispering]`), and optionally angle-bracket vocal cues (`<whisper>`, `</whisper>`, etc.).
    """

    def __init__(self, *, preserve_cues: bool = True, max_tag_len: int = 512, max_comment_len: int = 2048) -> None:
        self.preserve_cues = bool(preserve_cues)
        self._max_tag_len = max_tag_len
        self._max_comment_len = max_comment_len
        self._buf = ""
        self._emitted_any = False
        self._last_was_space = False
        self._pending_space = False

    def _emit(self, chunk: str, out: list[str]) -> None:
        if not chunk:
            return
        if self._pending_space:
            if not self._last_was_space and not chunk[0].isspace():
                out.append(" ")
            self._pending_space = False
        out.append(chunk)
        if not self._emitted_any and chunk.strip():
            self._emitted_any = True
        self._last_was_space = chunk[-1].isspace()

    def _scan_tag(self, buf: str) -> tuple[str, int, str, bool]:
        """Inspect `buf` starting at `<`. Returns `(kind, end_idx, tag_name, is_comment)`."""
        if len(buf) < 2:
            return ("wait", 0, "", False)
        c1 = buf[1]
        if c1 == "!":
            if len(buf) < 4:
                return ("wait", 0, "", False) if "<!--".startswith(buf) else ("literal", 0, "", False)
            if not buf.startswith("<!--"):
                return ("literal", 0, "", False)
            end = buf.find("-->", 4)
            if end >= 0:
                return ("tag", end + 3, "", True)
            return ("wait", 0, "", False) if len(buf) < self._max_comment_len else ("literal", 0, "", False)
        if c1 == "/":
            if len(buf) < 3:
                return ("wait", 0, "", False)
            if not (buf[2].isascii() and buf[2].isalpha()):
                return ("literal", 0, "", False)
            i = 3
            while i < len(buf) and buf[i].isascii() and (buf[i].isalnum() or buf[i] in "-:"):
                i += 1
            name = buf[2:i].lower()
            while i < len(buf) and buf[i] in " \t\r\n":
                i += 1
            if i >= len(buf):
                return ("wait", 0, "", False) if len(buf) < self._max_tag_len else ("literal", 0, "", False)
            if buf[i] == ">":
                return ("tag", i + 1, name, False)
            return ("literal", 0, "", False)
        if c1.isascii() and c1.isalpha():
            i = 2
            while i < len(buf) and buf[i].isascii() and (buf[i].isalnum() or buf[i] in "-:"):
                i += 1
            if i >= len(buf):
                return ("wait", 0, "", False) if len(buf) < self._max_tag_len else ("literal", 0, "", False)
            name = buf[1:i].lower()
            ch = buf[i]
            if ch == ">":
                return ("tag", i + 1, name, False)
            if ch == "/":
                if i + 1 >= len(buf):
                    return ("wait", 0, "", False)
                if buf[i + 1] == ">":
                    return ("tag", i + 2, name, False)
                return ("literal", 0, "", False)
            if ch not in " \t\r\n":
                return ("literal", 0, "", False)
            quote = ""
            while i < len(buf):
                cur = buf[i]
                if quote:
                    if cur == quote:
                        quote = ""
                else:
                    if cur in "\"'":
                        quote = cur
                    elif cur == ">":
                        return ("tag", i + 1, name, False)
                    elif cur == "<":
                        return ("literal", 0, "", False)
                i += 1
            return ("wait", 0, "", False) if len(buf) < self._max_tag_len else ("literal", 0, "", False)
        return ("literal", 0, "", False)

    def push(self, piece: str) -> str:
        if not piece:
            return ""
        self._buf += piece
        out: list[str] = []
        while self._buf:
            lt = self._buf.find("<")
            if lt < 0:
                self._emit(self._buf, out)
                self._buf = ""
                break
            if lt > 0:
                self._emit(self._buf[:lt], out)
                self._buf = self._buf[lt:]
            kind, end, name, is_comment = self._scan_tag(self._buf)
            if kind == "wait":
                break
            if kind == "literal":
                self._emit("<", out)
                self._buf = self._buf[1:]
                continue
            if not is_comment and self.preserve_cues and name in _VOCAL_CUE_TAGS:
                self._emit(self._buf[:end], out)
            elif not is_comment and name in _BLOCK_HTML_TAGS and self._emitted_any and not self._last_was_space:
                self._pending_space = True
            self._buf = self._buf[end:]
        return "".join(out)

    def flush(self) -> str:
        if not self._buf:
            self._pending_space = False
            return ""
        buf = self._buf
        self._buf = ""
        # Drop unambiguous truncated closing HTML tags (e.g. `</sp` at max_tokens) and truncated comments.
        if buf.startswith("<!--") or re.fullmatch(r"</[a-zA-Z][a-zA-Z0-9:-]*\s*", buf):
            self._pending_space = False
            return ""
        out: list[str] = []
        self._emit(buf, out)
        self._pending_space = False
        return "".join(out)


def strip_html_tags(text: str, *, preserve_cues: bool = True) -> str:
    """Strip HTML tags from `text` while preserving non-HTML angle brackets and optional vocal cues."""
    if not text or "<" not in text:
        return text or ""
    flt = StreamingHtmlTagFilter(preserve_cues=preserve_cues)
    return flt.push(text) + flt.flush()


def clean_speakable_text(text: str) -> str:
    """Strip markdown/code/emojis/HTML tags while keeping Drama 3 inline delivery tags (`[laughs]`, `[whispering]`, `<whisper>`)."""
    if not text:
        return ""

    def _repl(m: re.Match) -> str:
        for g in (1, 2, 3, 4):
            if m.group(g) is not None:
                return m.group(g)
        return " "

    out = _MARKDOWN_STRIP_RE.sub(_repl, text)
    out = _EMOJI_RE.sub("", out)
    # Normalize Drama 3 whisper variants to `[whispering]` for crisp unvoiced onset, and the ways to
    # end a tone to `[normal]`
    out = re.sub(r"\[(?:whispers|whisper)\]|<whisper>", " [whispering] ", out, flags=re.I)
    out = re.sub(
        r"</(?:whisper|whispers|whispering|soft|excited|normal)>|\[(?:normal voice|normally)\]",
        " [normal] ",
        out,
        flags=re.I,
    )
    out = re.sub(r"</(?:sigh|sighs|laugh|laughs|chuckle)>", " ", out, flags=re.I)
    out = strip_html_tags(out, preserve_cues=True)
    out = re.sub(r"\s+", " ", out).strip()
    return out


class StreamingSentenceSplitter:
    """Splits live streamed LLM text deltas into natural spoken segments with whisper isolation."""

    def __init__(self, first_min_chars: int = 24, max_chars: int = 220) -> None:
        self._buf = ""
        self._ended = ""  # a `[normal]` written with nothing to say after it: it goes with the next piece
        self._emitted = 0
        self.first_min_chars = first_min_chars
        self.max_chars = max_chars

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        return self._drain(final=False)

    def flush(self) -> list[str]:
        return self._drain(final=True)

    def _emit_whisper_isolated(self, raw_seg: str) -> list[str]:
        out: list[str] = []
        for part in _TONE_SPLIT_RE.split(clean_speakable_text(raw_seg)):
            part = self._ended + part.strip()
            self._ended = ""
            if re.search(r"\w", _NORMAL_CUE_RE.sub("", part)):
                out.append(part)
            elif _NORMAL_CUE_RE.match(part):
                self._ended = "[normal] "
        return out

    def _drain(self, *, final: bool) -> list[str]:
        out: list[str] = []
        while self._buf:
            s = self._buf
            # Look for sentence-ending punctuation followed by whitespace (or end when final)
            cut = -1
            min_len = self.first_min_chars if self._emitted == 0 else 36
            for i, ch in enumerate(s):
                if ch in ".!?\n" and (i + 1 == len(s) and final or (i + 1 < len(s) and s[i + 1].isspace())):
                    cand = s[: i + 1].strip()
                    if ch == "." and _ABBREV_END_RE.search(cand):
                        continue
                    if ch == "." and i > 0 and i + 1 < len(s) and s[i - 1].isdigit() and s[i + 1].isdigit():
                        continue
                    if len(cand) >= min_len or (final and cand):
                        cut = i + 1
                        break
            if cut == -1 and len(s) >= self.max_chars:
                # Soft clause break on em-dash, semicolon, or comma
                for sep in (" — ", "; ", ", ", " "):
                    idx = s.rfind(sep, min_len, self.max_chars)
                    if idx != -1:
                        cut = idx + len(sep)
                        break
                if cut == -1:
                    cut = self.max_chars
            if cut == -1:
                if final:
                    seg = s.strip()
                    self._buf = ""
                    if seg:
                        for piece in self._emit_whisper_isolated(seg):
                            self._emitted += 1
                            out.append(piece)
                break
            seg = s[:cut].strip()
            self._buf = s[cut:].lstrip()
            if seg:
                for piece in self._emit_whisper_isolated(seg):
                    self._emitted += 1
                    out.append(piece)
        return out


@dataclass
class SpeechSegmentPlan:
    text: str
    voice_register: str
    mood: str
    temperature: float
    top_p: float
    top_k: int
    tower_temperature: float
    tower_top_p: float
    cfg_gamma: float
    source: str
    # The tone the reply is in after this segment: its voice register, and the cue to write again on
    # the next sentence ("" for none). Hand the plan to the next `plan_segment` as `previous`.
    holds: tuple[str, str] | None = None
    reset_conversation: bool = True
    continue_conversation: bool = False

    def to_speak_payload(self, entity: str, *, queue: bool = True) -> dict[str, Any]:
        return {
            "entity": entity,
            "voice_register": self.voice_register,
            "text": self.text,
            "mood": self.mood,
            "queue": queue,
            "reset_conversation": self.reset_conversation,
            "continue_conversation": self.continue_conversation,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "tower_temperature": self.tower_temperature,
            "tower_top_p": self.tower_top_p,
            "cfg_gamma": self.cfg_gamma,
        }


def _register_of_cue(cue: str) -> str | None:
    """The voice register a written cue asks for, if it names one."""
    if "whisper" in cue:
        return "whisper"
    if any(k in cue for k in ("soft", "sigh", "gentle", "sad", "quiet", "tender")):
        return "soft"
    if any(k in cue for k in ("laugh", "chuckle", "giggle", "playful", "teas", "sarcas", "wry", "amused")):
        return "playful"
    if any(k in cue for k in ("excit", "surpris", "amaze", "delight", "faster", "cheer")):
        return "excited"
    if any(k in cue for k in ("curious", "wonder", "intrig", "puzzl")):
        return "curious"
    if any(k in cue for k in ("thought", "earnest", "sincer", "serious", "reflect", "slow")):
        return "thoughtful"
    if any(k in cue for k in ("warm", "smile", "friendly")):
        return "warm"
    return None


def _written_tone(text: str) -> tuple[str, str | None, str]:
    """The cues a bot wrote into a segment: the tone of voice that holds from here (the last one, as
    written, or ""), the register its first sound asks for (`[laughs]` is playful), and the segment
    without its tones: what there is to say. A tone is a cue that names one of our registers, or any
    wording that opens the segment (`[sternly] ...`); brackets further in may be a footnote."""
    tone, sound, opening, to_say = "", None, 0, text
    for m in _INLINE_CUE_RE.finditer(text):
        cue = (m.group(1) or m.group(2) or "").strip().lower()
        opens = not text[opening : m.start()].strip()
        if opens:
            opening = m.end()
        if _MOMENT_CUE_RE.search(cue):
            sound = sound or _register_of_cue(cue)
        elif _register_of_cue(cue) or (opens and _CUE_WORDS_RE.fullmatch(cue)):
            tone = m.group(0)
            to_say = to_say.replace(tone, "", 1)
    return tone, sound, to_say


def infer_segment_register(text: str) -> tuple[str, str] | None:
    s = text.strip()
    if len(s) < 2:
        return None
    has_exclaim = "!" in s
    has_question = "?" in s
    if _SOFT_RE.search(s):
        return ("soft", "pragmatic_soft")
    if _PLAYFUL_RE.search(s):
        return ("playful", "pragmatic_playful")
    if _EXCITED_RE.search(s) or (has_exclaim and len(s) <= 96 and not _EXCITED_NEG_RE.search(s)):
        return ("excited", "pragmatic_excited")
    if _CURIOUS_RE.search(s) or (has_question and not re.search(r"\b(?:want me to|should i|okay\?$)\b", s, re.I)):
        return ("curious", "pragmatic_curious")
    if _THOUGHTFUL_RE.search(s):
        return ("thoughtful", "pragmatic_thoughtful")
    return None


@dataclass
class ProsodyObservation:
    observed_at: float
    calibrated: bool
    tags: list[str]
    mind_phrases: list[str]
    concise_voice_hint: str
    metrics: dict[str, Any] = field(default_factory=dict)


class HumanProsodyTracker:
    """Self-calibrating speaker-relative EMA tracker over Glitter Parakeet's CPU prosody."""

    def __init__(self, ema_alpha: float = 0.22, min_calibration_samples: int = 3) -> None:
        self.ema_alpha = ema_alpha
        self.min_calibration_samples = min_calibration_samples
        self.reset()

    def reset(self) -> None:
        self.samples: int = 0
        self.f0_median_hz: float | None = None
        self.f0_range_st: float | None = None
        self.rms_db: float | None = None
        self.brightness_db: float | None = None
        self.words_per_sec: float | None = None
        self.last_observation: ProsodyObservation | None = None

    def _ema(self, prev: float | None, val: float) -> float:
        return val if prev is None else prev * (1.0 - self.ema_alpha) + val * self.ema_alpha

    def observe(
        self,
        prosody: dict[str, Any] | None,
        *,
        text: str = "",
        update_baseline: bool = True,
        now_s: float | None = None,
    ) -> ProsodyObservation | None:
        if not isinstance(prosody, dict):
            return None
        now = time.time() if now_s is None else now_s
        try:
            rms_db = float(prosody["rms_db"])
        except (KeyError, TypeError, ValueError):
            return None
        active_secs = float(prosody.get("active_secs") or 0.0)
        if active_secs < 0.15:
            return None

        brightness_raw = prosody.get("brightness_db")
        brightness_db = float(brightness_raw) if brightness_raw is not None else None
        f0_median_hz = float(prosody.get("f0_median_hz") or 0.0)
        f0_range_st = float(prosody.get("f0_range_st") or 0.0)
        f0_end_rise_st = float(prosody.get("f0_end_rise_st") or 0.0)
        voicing_pct = float(prosody.get("voicing_pct") or 0.0)
        words_per_sec = float(prosody.get("words_per_sec") or 0.0)

        calibrated = self.samples >= self.min_calibration_samples
        rms_delta = (rms_db - self.rms_db) if (calibrated and self.rms_db is not None) else None
        pitch_delta = (
            12.0 * math.log2(f0_median_hz / self.f0_median_hz)
            if (calibrated and self.f0_median_hz and f0_median_hz >= 65.0)
            else None
        )
        range_delta = (
            (f0_range_st - self.f0_range_st)
            if (calibrated and self.f0_range_st is not None and f0_range_st > 0.0)
            else None
        )
        bright_delta = (
            (brightness_db - self.brightness_db)
            if (calibrated and self.brightness_db is not None and brightness_db is not None)
            else None
        )
        pace_ratio = (
            (words_per_sec / self.words_per_sec)
            if (calibrated and self.words_per_sec and self.words_per_sec > 0.5 and words_per_sec > 0.3)
            else None
        )

        tags: list[str] = []
        mind_phrases: list[str] = []
        if text.strip() and _LAUGH_TEXT_RE.search(text):
            tags.append("laughing")
            mind_phrases.append("laughing")

        is_whispered = (voicing_pct > 0 and voicing_pct < 30 and rms_db < -27.0) or (
            brightness_db is not None and brightness_db >= -3.5 and voicing_pct < 40 and rms_db < -27.0
        )
        if is_whispered:
            tags.append("whispered/breathy")
            mind_phrases.append("whispering")
        elif (rms_delta is not None and rms_delta >= 4.5) or (not calibrated and rms_db >= -14.5):
            tags.append("louder/emphatic")
            mind_phrases.append("noticeably louder and more emphatic")
        elif rms_delta is not None and rms_delta <= -5.0:
            tags.append("quiet/soft")
            mind_phrases.append("noticeably quieter and softer")

        if not is_whispered and f0_median_hz >= 65.0 and voicing_pct >= 40.0:
            if calibrated and active_secs >= 1.2:
                if pitch_delta is not None and pitch_delta >= 3.5:
                    tags.append("elevated pitch")
                    mind_phrases.append("higher and brighter than usual")
                elif pitch_delta is not None and pitch_delta <= -3.5:
                    tags.append("lowered pitch")
                    mind_phrases.append("lower and heavier than usual")
                if range_delta is not None and range_delta >= 4.5 and f0_range_st >= 11.5:
                    tags.append("extra animated pitch")
                    mind_phrases.append("extra animated")
                elif 0.0 < f0_range_st <= 2.4 and (range_delta is None or range_delta <= -3.0):
                    tags.append("flat/monotone pitch")
                    mind_phrases.append("unusually flat")
            if f0_end_rise_st >= 3.8 and active_secs >= 0.7:
                tags.append("rising question inflection")
            elif f0_end_rise_st <= -5.5 and active_secs >= 1.1:
                tags.append("falling/trailing pitch")

        if not is_whispered and calibrated and active_secs >= 1.0 and voicing_pct >= 45.0 and bright_delta is not None:
            if bright_delta >= 3.0:
                tags.append("bright/smiling voice tone")
            elif bright_delta <= -3.2:
                tags.append("muted/low-energy voice")

        if calibrated and words_per_sec > 0.4 and active_secs >= 1.2 and pace_ratio is not None:
            if pace_ratio >= 1.45:
                tags.append("fast pace")
                mind_phrases.append("speaking noticeably faster")
            elif pace_ratio <= 0.65 and active_secs >= 1.4:
                tags.append("slow/measured pace")
                mind_phrases.append("speaking slowly")

        if (
            update_baseline
            and not is_whispered
            and active_secs >= 0.6
            and voicing_pct >= 35.0
            and 65.0 <= f0_median_hz <= 420.0
            and rms_db > -45.0
        ):
            self.samples += 1
            self.f0_median_hz = self._ema(self.f0_median_hz, f0_median_hz)
            self.rms_db = self._ema(self.rms_db, rms_db)
            if f0_range_st > 0.0 and active_secs >= 0.8:
                self.f0_range_st = self._ema(self.f0_range_st, f0_range_st)
            if brightness_db is not None:
                self.brightness_db = self._ema(self.brightness_db, brightness_db)
            if 0.8 <= words_per_sec <= 9.0 and active_secs >= 0.9:
                self.words_per_sec = self._ema(self.words_per_sec, words_per_sec)

        concise_tags = tags[:4]
        obs = ProsodyObservation(
            observed_at=now,
            calibrated=calibrated,
            tags=concise_tags,
            mind_phrases=mind_phrases[:2],
            concise_voice_hint=", ".join(concise_tags),
            metrics={
                "rms_db": rms_db,
                "rms_delta_db": rms_delta,
                "f0_median_hz": f0_median_hz,
                "pitch_delta_st": pitch_delta,
                "f0_range_st": f0_range_st,
                "f0_end_rise_st": f0_end_rise_st,
                "voicing_pct": voicing_pct,
                "words_per_sec": words_per_sec,
            },
        )
        self.last_observation = obs
        return obs

    def latest(self, max_age_s: float = 15.0, now_s: float | None = None) -> ProsodyObservation | None:
        if self.last_observation is None:
            return None
        now = time.time() if now_s is None else now_s
        if max(0.0, now - self.last_observation.observed_at) > max_age_s:
            return None
        return self.last_observation


class EmbodimentDirector:
    """Turns plain streamed bot text + optional Parakeet/Vision signals into expressive speech plans."""

    def __init__(self) -> None:
        self.prosody = HumanProsodyTracker()
        self.reset()

    def reset(self) -> None:
        self.prosody.reset()
        self.last_vision: dict[str, Any] | None = None
        self._last_mirror_at: float = 0.0
        self._last_mirror_mood: str = ""
        self.energy: float = 0.5  # how lively the moment is, 0 to 1
        self._engine_energy: float = 0.5  # what the engine was last told

    def observe_energy(self, answer: dict[str, Any] | None, *, level: float | None = None) -> float | None:
        """Take the scorer's answer to `ENERGY_QUESTION` (or a `level` known without asking): the
        energy moves halfway to each reading. Returns it when it has moved enough for the engine
        to be told."""
        if level is None:
            score = (answer or {}).get("score")
            if not isinstance(score, (int, float)):
                return None
            level = float(score) / (len(ENERGY_QUESTION["criteria"]) - 1)
        self.energy += 0.5 * (min(1.0, max(0.0, level)) - self.energy)
        if abs(self.energy - self._engine_energy) < 0.1:
            return None
        self._engine_energy = self.energy
        return self.energy

    def record_vision(self, percept: dict[str, Any], now_s: float | None = None) -> str | None:
        """Store latest vision percept and return an optional rate-limited FlashHead mirror mood."""
        now = time.time() if now_s is None else now_s
        percept = dict(percept)
        percept.setdefault("observed_at", now)
        self.last_vision = percept
        if not percept.get("person_present"):
            return None
        emo = str(percept.get("emotion") or "").strip().lower()
        conf = float(percept.get("emotion_confidence") or 0.0)
        if conf < 0.58:
            return None
        mirror_mood = VISUAL_MIRROR_MOOD.get(emo)
        if not mirror_mood:
            return None
        if (now - self._last_mirror_at) < 10.0:
            return None
        if mirror_mood == self._last_mirror_mood and (now - self._last_mirror_at) < 22.0:
            return None
        self._last_mirror_at = now
        self._last_mirror_mood = mirror_mood
        return mirror_mood

    def fresh_vision_emotion(self, max_age_s: float = 15.0, min_conf: float = 0.55, now_s: float | None = None) -> str | None:
        v = self.last_vision
        if not v or not v.get("person_present"):
            return None
        now = time.time() if now_s is None else now_s
        if max(0.0, now - float(v.get("observed_at") or 0.0)) > max_age_s:
            return None
        emo = str(v.get("emotion") or "").strip().lower()
        conf = float(v.get("emotion_confidence") or 0.0)
        if not emo or emo in ("none", "relaxed") or conf < min_conf:
            return None
        return emo

    def format_delivery_hint(self, prosody_obs: ProsodyObservation | None = None, now_s: float | None = None) -> str:
        """Compact `(voice: ...; face: ...)` hint for SparkScore tone classification."""
        parts: list[str] = []
        obs = prosody_obs or self.prosody.latest(now_s=now_s)
        if obs and obs.concise_voice_hint:
            parts.append(f"voice: {obs.concise_voice_hint}")
        emo = self.fresh_vision_emotion(now_s=now_s)
        if emo:
            parts.append(f"face: {emo}")
        return "; ".join(parts)

    def format_bot_context_note(self, prosody_obs: ProsodyObservation | None = None, now_s: float | None = None) -> str:
        """Sparse, natural background feel for external bots (never robotic telemetry)."""
        cues: list[str] = []
        emo = self.fresh_vision_emotion(now_s=now_s)
        if emo:
            emo_map = {
                "laughing": "seems to be laughing",
                "smiling": "seems smiling",
                "animated": "looks animated",
                "focused": "looks focused",
                "skeptical": "looks skeptical",
                "tired": "looks tired",
                "frustrated": "looks frustrated",
                "surprised": "looks surprised",
            }
            cues.append(f"the user {emo_map.get(emo, f'seems {emo}')}")
        obs = prosody_obs or self.prosody.latest(now_s=now_s)
        if obs and obs.mind_phrases:
            voice_str = " and ".join(obs.mind_phrases[:2])
            cues.append(f"their voice sounded {voice_str}")
        if not cues:
            return ""
        return (
            "Background social feel (let this subtly color your tone without announcing "
            f"or narrating their voice or facial expression out loud): {'; '.join(cues)}."
        )

    def mirror_register_bias(self, prosody_obs: ProsodyObservation | None = None, now_s: float | None = None) -> str | None:
        obs = prosody_obs or self.prosody.latest(now_s=now_s)
        tags = set(obs.tags if obs else [])
        emo = self.fresh_vision_emotion(min_conf=0.58, now_s=now_s) or ""
        if emo == "laughing" or "laughing" in tags:
            return "playful"
        if "whispered/breathy" in tags or emo in ("tired", "frustrated"):
            return "soft"
        if emo in ("animated", "surprised") or (
            "louder/emphatic" in tags and bool(tags & {"extra animated pitch", "elevated pitch", "fast pace"})
        ):
            return "excited"
        if emo == "smiling":
            return "playful" if bool(tags & {"bright/smiling voice tone", "extra animated pitch", "elevated pitch"}) else "warm"
        if emo == "skeptical":
            return "curious"
        if "quiet/soft" in tags and bool(tags & {"slow/measured pace", "falling/trailing pitch", "muted/low-energy voice"}):
            return "soft"
        return None

    def plan_segment(
        self,
        text: str,
        *,
        explicit_tone: str = "",
        knee_tone: str = "",
        mirror_register: str | None = None,
        previous: SpeechSegmentPlan | None = None,
    ) -> SpeechSegmentPlan:
        """How to say one segment of a reply. `previous` is the plan of the segment before it in the
        same reply. A reply keeps one tone: the voice it began in, and any cue its bot wrote, hold
        from sentence to sentence until the bot writes another cue or `[normal]`. Giving each
        sentence a tone of its own made the voice lurch, and dropped a whisper after one sentence."""
        cleaned = clean_speakable_text(text)
        held = previous.holds if previous else None
        if _NORMAL_CUE_RE.match(cleaned):  # back to the main voice, with no cue
            held = ("warm", "")
        cleaned = _NORMAL_CUE_RE.sub("", cleaned).strip()

        def plan(register: str, source: str, *, cue: str = "", holds: str = "") -> SpeechSegmentPlan:
            p = REGISTER_PROFILES[register]
            return SpeechSegmentPlan(
                text=f"{cue} {cleaned}".strip(),
                voice_register=register,
                mood=p["mood"],
                temperature=p["temperature"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                tower_temperature=p["tower_temperature"],
                tower_top_p=p["tower_top_p"],
                cfg_gamma=p["cfg_gamma"],
                source=source,
                holds=(register, holds),
            )

        tone, sound, to_say = _written_tone(cleaned)
        if not re.search(r"\w", to_say):  # nothing to say; a tone written alone still holds
            cleaned, held = "", (_register_of_cue(tone.lower()) or (held or ("warm",))[0], tone) if tone else held
            nothing = plan("warm", "empty")
            nothing.holds = held
            return nothing

        # What the wording of the segment and the person's own tone suggest: the bot's own clause
        # (exclamations, questions, warmth, banter), then the SparkScore knee-jerk tone (the user's
        # words, voice and face), then the soft mirror of how they sound, else warm.
        def unprompted() -> tuple[str, str, str]:
            prag = infer_segment_register(cleaned)
            knee_key = knee_tone.strip().lower()
            knee_dir = TONE_TO_DIRECTIVE.get(knee_key) if knee_key and knee_key != "neutral" else None
            if prag and (knee_dir is None or prag[0] in ("soft", "playful", "excited")):
                return prag[0], prag[1], REGISTER_PROFILES[prag[0]]["cue"]
            if knee_dir:
                return knee_dir["voice_register"], "sparkscore-tone", knee_dir["cue"]
            reg = mirror_register if mirror_register in REGISTER_PROFILES else "warm"
            if reg == "warm":
                return reg, "default-warm", ""
            return reg, f"mirror-{reg}", REGISTER_PROFILES[reg]["cue"]

        # 1. A tone the bot writes here (`[whispering]`, `[excited]`): it holds from now on. One that
        #    names no register of ours is spoken in the voice the reply is in (after a whisper, the
        #    main voice under its own name).
        if tone:
            voice = held[0].replace("whisper", "warm") if held else unprompted()[0]
            return plan(_register_of_cue(tone.lower()) or voice, "inline-cue", holds=tone)

        # 2. The tone it wrote earlier in this reply
        if held and held[1]:
            return plan(held[0], "held-cue", cue=held[1], holds=held[1])

        # 3. Explicit tone passed by caller (`avatar_speak(tone=...)` or WS `assistant.direct`)
        d = TONE_TO_DIRECTIVE.get(explicit_tone.strip().lower())
        if d:
            return plan(d["voice_register"], "explicit-tone", cue=d["followup_cue"] if previous else d["cue"])

        # 4. The voice the reply began in
        if held:
            return plan(held[0], "held-register")

        # 5. A reply that begins with a sound (`[laughs]`, `[sighs]`), then what its wording suggests
        if sound:
            return plan(sound, "inline-cue")
        register, source, cue = unprompted()
        return plan(register, source, cue=cue)
