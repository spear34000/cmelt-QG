"""TUI (Terminal User Interface) for C-MELT-QG interactive mode.
Uses prompt_toolkit for rich input with history, key bindings, and formatting.
Supports: skill selection, thinking toggle, web search toggle, command history.
"""

import sys
import time
import torch
from datetime import datetime

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.shortcuts import yes_no_dialog, radiolist_dialog

from cmelt.skills import load_skills, resolve_skill, skill_names
from cmelt.web_search import web_search, format_web_context
from cmelt.policy_profiles import resolve_policy_profile, merge_system_prompt

import os

_HISTORY_FILE = os.path.expanduser("~/.cmelt_history")


def _build_style() -> Style:
    return Style.from_dict({
        "status": "ansicyan bold",
        "thinking": "ansiyellow bold",
        "web": "ansigreen bold",
        "skill": "ansimagenta bold",
        "error": "ansired bold",
        "prompt": "ansibrightblue bold",
    })


def _build_kb() -> KeyBindings:
    kb = KeyBindings()

    @kb.add("c-t")
    def _(event):
        """Toggle thinking mode."""
        tui = event.app.session.tui_ref
        if tui:
            tui.toggle_thinking()
            _show_status_bar(event.app)

    @kb.add("c-w")
    def _(event):
        """Toggle web search."""
        tui = event.app.session.tui_ref
        if tui:
            tui.toggle_web()
            _show_status_bar(event.app)

    @kb.add("c-l")
    def _(event):
        """Toggle skill list."""
        tui = event.app.session.tui_ref
        if tui:
            tui.show_skills()

    @kb.add("c-n")
    def _(event):
        """Start new conversation."""
        tui = event.app.session.tui_ref
        if tui:
            tui.new_conversation()
            _show_status_bar(event.app)

    @kb.add("c-c")
    def _(event):
        """Exit."""
        tui = event.app.session.tui_ref
        if tui:
            tui.running = False
        event.app.exit()

    return kb


def _show_status_bar(app):
    """Refresh the status bar display."""
    tui = getattr(app.session, "tui_ref", None)
    if tui and hasattr(app, "invalidate"):
        app.invalidate()


class TUI:
    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

        self.thinking = getattr(args, "enable_thinking", False)
        self.web_search_enabled = False
        self.running = True
        self.messages = []
        self.current_skill = resolve_skill("General (unrestricted)")
        self.policy_profile = resolve_policy_profile(args.policy)
        self.generation_count = 0

        self._skill_list = load_skills()

    @property
    def system_prompt(self) -> str:
        return self.current_skill["system_prompt"]

    def toggle_thinking(self):
        self.thinking = not self.thinking
        status = "ON" if self.thinking else "OFF"
        print(f"\n[Thinking: {status}]")

    def toggle_web(self):
        self.web_search_enabled = not self.web_search_enabled
        status = "ON" if self.web_search_enabled else "OFF"
        print(f"\n[Web search: {status}]")

    def show_skills(self):
        names = [s["name"] for s in self._skill_list]
        print("\n── Available skills ──")
        for i, name in enumerate(names, 1):
            marker = ">" if name == self.current_skill["name"] else " "
            print(f"  {marker} [{i}] {name}")
        print("  Ctrl+L: show this list again")
        print("  /skill <name>: switch to skill")
        print("  /skills: show this list")

    def new_conversation(self):
        self.messages.clear()
        self.generation_count = 0
        print("\n[New conversation started]")

    def set_skill(self, name: str) -> bool:
        skill = resolve_skill(name)
        if skill["name"] != self.current_skill["name"]:
            self.current_skill = skill
            self.messages.clear()
            print(f"\n[Skill: {skill['name']}]")
            return True
        return False

    def format_prompt(self, user_input: str) -> str:
        sp = self.system_prompt

        web_context = ""
        if self.web_search_enabled and user_input.strip():
            print(f"\n[Searching: {user_input[:60]}...]")
            try:
                results = web_search(user_input, max_results=3, fetch_content=True)
                web_context = format_web_context(results, user_input)
                print("[Search done]")
            except Exception as e:
                print(f"[Search failed: {e}]")

        prompt_text = user_input
        if web_context:
            prompt_text = f"{user_input}\n\n{web_context}"

        if self.args.chat_template:
            import copy
            msgs = copy.deepcopy(self.messages)
            msgs.append({"role": "user", "content": prompt_text})

            if not msgs or msgs[0].get("role") != "system":
                msgs.insert(0, {"role": "system", "content": sp})

            try:
                kwargs = {"tokenize": False, "add_generation_prompt": True}
                if self.thinking:
                    kwargs["enable_thinking"] = True
                return self.tokenizer.apply_chat_template(msgs, **kwargs)
            except Exception:
                return prompt_text
        return prompt_text

    def generate(self, formatted: str, max_new_tokens: int = 65536):
        inp = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if self.thinking:
            gen_kwargs["enable_thinking"] = True

        start = time.time()
        with torch.no_grad():
            out = self.model.generate(**inp, **gen_kwargs)
        elapsed = time.time() - start
        n_new = out.shape[1] - inp["input_ids"].shape[1]
        resp = self.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        tok_s = n_new / elapsed if elapsed > 0 else 0
        return resp, n_new, elapsed, tok_s

    def run(self):
        kb = _build_kb()
        style = _build_style()

        history_dir = os.path.dirname(_HISTORY_FILE)
        if history_dir:
            os.makedirs(history_dir, exist_ok=True)

        try:
            session = PromptSession(
                history=FileHistory(_HISTORY_FILE),
                key_bindings=kb,
                style=style,
                vi_mode=False,
            )
            session.tui_ref = self
            use_prompt_toolkit = True
        except Exception:
            use_prompt_toolkit = False

        skill_completer = WordCompleter(
            ["/" + s["name"] for s in self._skill_list]
            + ["/exit", "/reset", "/think", "/web", "/skill", "/skills", "/help", "/stats"],
            ignore_case=True,
        )

        self.show_skills()
        print(f"  Thinking: {'ON' if self.thinking else 'OFF'} (Ctrl+T)")
        print(f"  Web search: {'ON' if self.web_search_enabled else 'OFF'} (Ctrl+W)")
        print(f"  Commands: /exit, /reset, /think, /web, /skill <name>, /skills, /help, /stats")
        print()

        while self.running:
            try:
                if use_prompt_toolkit:
                    user_input = session.prompt(
                        HTML("<prompt>\u2570\u2500&gt; </prompt>"),
                        completer=skill_completer,
                        bottom_toolbar=self._bottom_toolbar,
                    )
                else:
                    user_input = input("\u2570\u2500> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break

            cmd = user_input.strip()
            if not cmd:
                continue

            # ── Commands ──
            if cmd == "/exit":
                break
            elif cmd == "/reset":
                self.new_conversation()
                continue
            elif cmd == "/think":
                self.toggle_thinking()
                continue
            elif cmd == "/web":
                self.toggle_web()
                continue
            elif cmd == "/skills" or cmd == "/skill list":
                self.show_skills()
                continue
            elif cmd.startswith("/skill "):
                name = cmd[len("/skill "):].strip()
                self.set_skill(name)
                continue
            elif cmd == "/help":
                print("── Commands ──")
                print("  /exit              Exit")
                print("  /reset             New conversation")
                print("  /think             Toggle thinking mode")
                print("  /web               Toggle web search")
                print("  /skill <name>      Switch skill")
                print("  /skills            List skills")
                print("  /stats             Session stats")
                print("  /help              This help")
                print("  Ctrl+T             Toggle thinking")
                print("  Ctrl+W             Toggle web search")
                print("  Ctrl+L             List skills")
                print("  Ctrl+N             New conversation")
                continue
            elif cmd == "/stats":
                print(f"  Messages: {len(self.messages)} turns")
                print(f"  Skill: {self.current_skill['name']}")
                print(f"  Thinking: {'ON' if self.thinking else 'OFF'}")
                print(f"  Web search: {'ON' if self.web_search_enabled else 'OFF'}")
                print(f"  Generations: {self.generation_count}")
                continue

            # ── Format prompt ──
            formatted = self.format_prompt(cmd)
            self.messages.append({"role": "user", "content": cmd})

            # ── Generate ──
            try:
                resp, n_tok, elapsed, tok_s = self.generate(formatted)
            except torch.cuda.OutOfMemoryError:
                print("[CUDA OOM] Clearing cache and retrying...")
                torch.cuda.empty_cache()
                try:
                    resp, n_tok, elapsed, tok_s = self.generate(formatted)
                except Exception as e:
                    print(f"[Error: {e}]")
                    continue
            except Exception as e:
                print(f"[Error: {e}]")
                continue

            self.messages.append({"role": "assistant", "content": resp})
            self.generation_count += 1
            print(f"{resp}")
            print(f"\n[{n_tok} tok, {elapsed:.2f}s, {tok_s:.1f} tok/s]")
            print()

    def _bottom_toolbar(self):
        skill_name = self.current_skill["name"][:20]
        thinking_s = "THINK" if self.thinking else "DIRECT"
        web_s = "WEB" if self.web_search_enabled else "OFF"
        msgs = len(self.messages) // 2
        return HTML(
            f"<skill>{skill_name}</skill> | "
            f"<thinking>{thinking_s}</thinking> | "
            f"<web>{web_s}</web> | "
            f"{msgs} turns | Ctrl+T:think Ctrl+W:web Ctrl+L:skills Ctrl+N:new"
        )
