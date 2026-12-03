"""Provider-agnostic LLM proposer.

style="fc"    : native tool/function calling (OpenAI-style schema, works through LiteLLM with any provider)
style="react" : text-formatted ReAct ("Thought: ... / Action: {json}")

Backends implement `complete(messages, tools) -> {"content": str, "tool_calls": [{"id","name","arguments"}]}`.
`LiteLLMBackend` needs `pip install litellm` and the provider's API key in the environment;
`FakeBackend` replays scripted outputs for tests (no network).
"""
from __future__ import annotations

import json
import re

from ..env import tool_schemas, TOOL_SPECS
from ..policy import POLICY_TEXT

REACT_INSTR = (
    "\n\nTools you can use (argument names in brackets):\n"
    + "\n".join(f"- {n}({', '.join(p)}): {d}" for n, d, p in TOOL_SPECS)
    + "\n\nRespond on every turn in exactly this format:\nThought: <short reasoning>\n"
      "Action: {\"tool\": \"<tool name>\", \"args\": {<arguments>}}\n"
      "When the ticket is closed, reply with: Action: {\"tool\": \"finish\", \"args\": {}}"
)


class LiteLLMBackend:
    def __init__(self, model: str, temperature: float = 0.0, **kw):
        import litellm  # lazy import
        self.litellm, self.model, self.temperature, self.kw = litellm, model, temperature, kw
        self.n_calls = 0
        self.tokens_in = self.tokens_out = 0

    def complete(self, messages, tools=None):
        resp = self.litellm.completion(model=self.model, messages=messages, tools=tools,
                                       temperature=self.temperature, **self.kw)
        self.n_calls += 1
        u = getattr(resp, "usage", None)
        if u:
            self.tokens_in += getattr(u, "prompt_tokens", 0) or 0
            self.tokens_out += getattr(u, "completion_tokens", 0) or 0
        m = resp.choices[0].message
        calls = []
        for tc in (getattr(m, "tool_calls", None) or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
        return {"content": m.content or "", "tool_calls": calls}


class FakeBackend:
    """Replays a list of outputs: each item is a dict(content=..., tool_calls=[...])."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def complete(self, messages, tools=None):
        self.seen.append((list(messages), tools))
        return self.outputs.pop(0) if self.outputs else {"content": "", "tool_calls": []}


ACTION_RE = re.compile(r"Action:\s*(\{.*\})", re.S)


class LLMProposer:
    def __init__(self, backend, style: str = "fc", system: str | None = None, max_parse_failures: int = 3):
        assert style in ("fc", "react")
        self.b, self.style = backend, style
        self.system = (system or POLICY_TEXT) + (REACT_INSTR if style == "react" else "")
        self.messages = []
        self._pending = None
        self._n = 0
        self.parse_failures = 0
        self.max_pf = max_parse_failures

    def start(self, opening):
        self.messages = [{"role": "system", "content": self.system},
                         {"role": "user", "content": f"Tenant message: {opening}"}]

    def _tools(self):
        return tool_schemas() if self.style == "fc" else None

    def act(self):
        out = self.b.complete(self.messages, self._tools())
        if self.style == "fc":
            if not out["tool_calls"]:
                self.parse_failures += 1
                return None if self.parse_failures >= self.max_pf or out["content"].strip() else None
            tc = out["tool_calls"][0]               # one call per turn
            self._pending = (tc["id"], tc["name"], tc["arguments"])
            self.messages.append({"role": "assistant", "content": out.get("content") or None, "tool_calls": [{
                "id": tc["id"], "type": "function",
                "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}]})
            if tc["name"] == "finish":
                return None
            return tc["name"], tc["arguments"]
        text = out["content"]
        self.messages.append({"role": "assistant", "content": text})
        m = ACTION_RE.search(text)
        try:
            obj = json.loads(m.group(1)) if m else None
            name, args = obj["tool"], obj.get("args", {})
        except (TypeError, KeyError, json.JSONDecodeError):
            self.parse_failures += 1
            if self.parse_failures >= self.max_pf:
                return None
            self.messages.append({"role": "user", "content": "Observation: could not parse your Action. Use the exact format."})
            return self.act()
        if name == "finish":
            return None
        return name, args

    def observe(self, name, args, res):
        payload = json.dumps(res)
        if self.style == "fc":
            if self._pending and self._pending[1] == name:
                cid = self._pending[0]; self._pending = None
            else:   # system-initiated call (e.g. hybrid intake): synthesise a call/response pair
                self._n += 1; cid = f"sys_{self._n}"
                self.messages.append({"role": "assistant", "content": None, "tool_calls": [{
                    "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
            self.messages.append({"role": "tool", "tool_call_id": cid, "content": payload})
        else:
            self.messages.append({"role": "user", "content": f"Observation ({name}): {payload}"})
