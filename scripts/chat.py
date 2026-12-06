#!/usr/bin/env python3
"""Interactive Terminal Chat CLI for nplus1-moe (Custom 2+1-bit & 4+1-bit Fused Metal + Required-Pattern SSD).

Prerequisites:
  Run `scripts/convert.py` ONCE for your model before launching chat.

Usage:
  python3 scripts/chat.py --model-dir ./models/qwen3-next-80b --bits 2p1 --max-um-gb 12
  python3 scripts/chat.py --model-dir ./models/qwen3-next-80b --bits 4p1 --max-um-gb 16
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import select
import sys
import termios
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx_lm.generate import stream_generate

from nplus1_moe import configure_dynamic_slab, load_nplus1_model


class TerminalChatInput:
    """Reliable interactive TTY prompt with multi-line/bracketed paste, history, and clean restore."""

    def __init__(self):
        self._is_tty = sys.stdin.isatty() and sys.stdout.isatty()
        self._saved_termios = None
        self._session = None

        if self._is_tty:
            try:
                self._saved_termios = termios.tcgetattr(sys.stdin.fileno())
            except termios.error:
                pass
            os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")
            try:
                from prompt_toolkit import PromptSession
                from prompt_toolkit.history import InMemoryHistory
                from prompt_toolkit.key_binding import KeyBindings

                kb = KeyBindings()

                @kb.add("c-m")
                @kb.add("c-j")
                def _enter(event):
                    buf = event.current_buffer
                    # Coalesce rapid unbracketed multi-line paste
                    kp = event.app.key_processor
                    if kp.input_queue or select.select([sys.stdin], [], [], 0.015)[0]:
                        buf.insert_text("\n")
                    else:
                        buf.validate_and_handle()

                @kb.add("escape", "enter")
                def _alt_enter(event):
                    event.current_buffer.insert_text("\n")

                self._session = PromptSession(
                    history=InMemoryHistory(),
                    key_bindings=kb,
                    multiline=False,
                    enable_open_in_editor=False,
                )
            except Exception:
                self._session = None

    def read_prompt(self) -> str | None:
        if not self._is_tty:
            line = sys.stdin.readline()
            return None if line == "" else line.rstrip("\n")

        if self._session is not None:
            try:
                text = self._session.prompt("You > ")
                return text.replace("\r\n", "\n").replace("\r", "\n")
            except EOFError:
                return None

        # Stdlib fallback
        try:
            first = input("You > ")
        except EOFError:
            return None
        lines = [first]
        while select.select([sys.stdin], [], [], 0.05)[0]:
            extra = sys.stdin.readline()
            if not extra:
                break
            lines.append(extra.rstrip("\n"))
        return "\n".join(lines)

    def close(self):
        if self._is_tty:
            try:
                sys.stdout.write("\x1b[?2004l")
                sys.stdout.flush()
            except Exception:
                pass
            if self._saved_termios is not None:
                try:
                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved_termios)
                except termios.error:
                    pass


_FOLLOWUP_CUES = frozenset({
    "it", "this", "that", "these", "those", "above", "previous", "earlier",
    "fix", "update", "modify", "change", "add", "now", "also", "continue",
    "more", "explain", "why", "again", "same", "test", "run", "refactor",
})
_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "is", "are", "be", "from", "by", "as", "at", "can", "you", "me", "my",
    "write", "create", "make", "build", "implement", "design", "give", "show",
    "using", "use", "python", "code", "script", "only", "single", "complete",
})


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]{3,}", text.lower()) if w not in _STOPWORDS}


def _manage_history(
    history: list[dict[str, str]],
    new_prompt: str,
    tokenizer,
    max_history_tokens: int,
) -> tuple[list[dict[str, str]], str | None]:
    """Universally prevent multi-turn context bloat & OOM on unrelated task switches."""
    has_sys = bool(history and history[0]["role"] == "system")
    sys_prefix = history[:1] if has_sys else []
    turns = history[1:] if has_sys else list(history)
    if not turns:
        return history, None

    # Estimate current history token length
    hist_text = "\n".join(m["content"] for m in turns)
    hist_tokens = len(tokenizer.encode(hist_text)) if hasattr(tokenizer, "encode") else len(hist_text) // 4

    # 1. Detect clear switch to an unrelated standalone task when prior context is large
    if hist_tokens > 512:
        new_words_all = set(re.findall(r"[a-z0-9_]+", new_prompt.lower()))
        has_followup = bool(new_words_all & _FOLLOWUP_CUES)
        new_content = _content_words(new_prompt)
        prev_user = next((m["content"] for m in reversed(turns) if m["role"] == "user"), "")
        prev_content = _content_words(prev_user)
        if not has_followup and len(new_content) >= 4 and len(new_content & prev_content) == 0:
            return sys_prefix, "Auto-context: detected new unrelated task — cleared old history (GPU slab stays warm)"

    # 2. Enforce sliding max_history_tokens budget by dropping oldest turn pairs
    dropped = 0
    while len(turns) >= 2 and hist_tokens > max_history_tokens:
        turns = turns[2:]
        dropped += 1
        hist_text = "\n".join(m["content"] for m in turns)
        hist_tokens = len(tokenizer.encode(hist_text)) if hasattr(tokenizer, "encode") else len(hist_text) // 4

    if dropped:
        return sys_prefix + turns, f"Auto-context: trimmed {dropped} oldest turn(s) to stay within {max_history_tokens}-token budget"
    return sys_prefix + turns, None


def main():
    parser = argparse.ArgumentParser(description="Interactive Chat for nplus1-moe (2+1-bit & 4+1-bit)")
    parser.add_argument("--model-dir", required=True, help="Directory created by one-time scripts/convert.py")
    parser.add_argument("--bits", default="2p1", choices=["2p1", "4p1", "16p1"], help="2p1 (2.0 bpw), 4p1 (3.0 bpw), or 16p1 (9.0 bpw FP16)")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--top-p", type=float, default=0.85, help="Dynamic router probability pruning threshold")
    parser.add_argument("--min-k", type=int, default=4, help="Minimum active experts per layer")
    parser.add_argument("--max-um-gb", type=float, default=12.0, help="Hard Unified Memory cap for expert slab (GB)")
    parser.add_argument("--max-history-tokens", type=int, default=2048, help="Auto-trim old turns beyond this token budget")
    parser.add_argument("--system", default="You are a helpful, concise AI assistant.")
    args = parser.parse_args()

    # Keep MLX dead Metal buffer cache small so macOS Activity Monitor stays green!
    mx.set_cache_limit(256 * 1024 * 1024)

    print(f"Loading nplus1-moe ({args.bits}, max_um_gb={args.max_um_gb:.1f} GB) from {args.model_dir}...")
    t0 = time.perf_counter()
    model, tokenizer, store, moes, total_experts = load_nplus1_model(
        args.model_dir, mode=args.bits, top_p=args.top_p, min_k=args.min_k
    )
    max_per_layer, flush_n = configure_dynamic_slab(moes, store, args.max_um_gb, model=model)
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s! "
        f"(RAM cap: {max_per_layer} experts/layer ~{args.max_um_gb:.1f} GB | dynamic flush every {flush_n} misses/layer). "
        f"Type /clear, /stats, or /quit.\n"
    )

    history: list[dict[str, str]] = [{"role": "system", "content": args.system}] if args.system else []
    term = TerminalChatInput()

    try:
        while True:
            try:
                user_input = term.read_prompt()
            except KeyboardInterrupt:
                print()
                break
            if user_input is None:
                break
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("/quit", "/exit", "exit", "quit"):
                break
            if user_input.lower() == "/clear":
                history = [{"role": "system", "content": args.system}] if args.system else []
                print("[Conversation cleared — GPU expert slab stays warm!]\n")
                continue
            if user_input.lower() == "/stats":
                loaded = sum(m.num_loaded for m in moes)
                um_gb = loaded * store.layout.raw_bytes / (1024**3)
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
                print(
                    f"[Stats: {loaded:,}/{total_experts:,} experts in UM ({loaded/total_experts*100:.1f}% = {um_gb:.2f} GB) | "
                    f"Peak RSS: {rss:.2f} GB]\n"
                )
                continue

            history, ctx_note = _manage_history(history, user_input, tokenizer, args.max_history_tokens)
            if ctx_note:
                print(f"[{ctx_note}]")
            history.append({"role": "user", "content": user_input})
            prompt_text = (
                tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
                if getattr(tokenizer, "chat_template", None)
                else "\n".join(f"{m['role']}: {m['content']}" for m in history) + "\nassistant: "
            )

            print("\nModel > ", end="", flush=True)
            reply_chunks: list[str] = []
            gen = 0
            t_start = None
            cancelled = False
            try:
                for resp in stream_generate(
                    model, tokenizer, prompt=prompt_text, max_tokens=args.max_tokens, prefill_step_size=256
                ):
                    if t_start is None:
                        t_start = time.perf_counter()
                        store.reset_stats()
                        for m in moes:
                            m.reset_stats()
                    print(resp.text, end="", flush=True)
                    reply_chunks.append(resp.text)
                    gen += 1
            except KeyboardInterrupt:
                cancelled = True
                print("\n[Generation cancelled]")

            for m in moes:
                m.flush_pending_to_slab(max_slab_experts=max_per_layer)
            mx.clear_cache()

            reply_text = "".join(reply_chunks)
            if cancelled and not reply_text:
                history.pop()
                continue
            history.append({"role": "assistant", "content": reply_text})

            dt = (time.perf_counter() - t_start) if t_start else 1.0
            n_dec = max(gen - 1, 1)
            tok_s = n_dec / dt
            ssd_mb = (store.stats.ssd_bytes_read / (1024 * 1024)) / n_dec
            hits = sum(m.decode_hits for m in moes)
            misses = sum(m.decode_misses for m in moes)
            reuse = hits / max(hits + misses, 1) * 100.0
            loaded = sum(m.num_loaded for m in moes)
            um_gb = loaded * store.layout.raw_bytes / (1024**3)
            print(
                f"\n\n[{gen} toks | {tok_s:.1f} tok/s | {reuse:.1f}% reuse | "
                f"{ssd_mb:.1f} MB/tok SSD | {um_gb:.2f} GB UM ({loaded/total_experts*100:.1f}%)]\n"
            )
    finally:
        term.close()
        store.close()


if __name__ == "__main__":
    main()
