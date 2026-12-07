"""Model-agnostic chat formatting, tool schema, parsing, and multi-turn loss masking
for Coding-Agent SFT & Inference (Assignments 2 & 3).

Supports any HuggingFace Base or Instruct model/tokenizer via `ChatFormatter`:
  - style="auto"        : OLMoE models -> 'olmoe'; models with tokenizer.chat_template -> 'hf_template';
                          other base models without a chat_template -> 'chatml'
  - style="olmoe"       : Exact OLMoE-Instruct template (<|system|>/<|user|>/<|assistant|>/<|endoftext|>)
                          (bit-identical tokenization for both OLMoE-1B-7B-0924 Base & Instruct!)
  - style="hf_template" : Native tokenizer.apply_chat_template(...) (Llama-3, Qwen2.5/3, Mistral, etc.)
  - style="chatml"      : Generic ChatML (<|im_start|>role\\n...<|im_end|>) fallback for base models
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

DEFAULT_TOKENIZER_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
BASE_MODEL_ID = "allenai/OLMoE-1B-7B-0924"
INSTRUCT_MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
MAX_SEQ_LEN = 4096

# 3-tool mini coding-agent schema (used in MiniDebug training + Tier 3 live eval)
CODING_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file in the workspace with 1-based line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to read (e.g. 'solution.py').",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a file in the workspace with updated Python code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to write (e.g. 'solution.py').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete new contents of the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on the workspace test suite and return the exit code and output.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]

# Single-tool Python REPL schema (used when normalizing xingyaoww/code-act)
RUN_PYTHON_TOOL: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python code in an interactive environment and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]


def format_tool_system_prompt(
    tools: list[dict[str, Any]],
    intro: str = (
        "You are a helpful coding agent with access to tools. "
        "You are provided with function signatures within <tools></tools> XML tags."
    ),
) -> str:
    """Build a standardized system prompt declaring available tools in <tools> tags."""
    tools_json = json.dumps(tools, ensure_ascii=False)
    return (
        f"{intro}\n"
        f"<tools>\n{tools_json}\n</tools>\n"
        "To call a tool, output a JSON object with keys \"name\" and \"arguments\" "
        "wrapped in <tool_call></tool_call> tags:\n"
        "<tool_call>\n"
        "{\"name\": \"<tool_name>\", \"arguments\": {<args>}}\n"
        "</tool_call>\n"
        "Wait for the <tool_response> before continuing. When the task is complete, "
        "respond directly to the user without a <tool_call>."
    )


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def format_tool_response(name: str, content: Any) -> str:
    payload = json.dumps({"name": name, "content": content}, ensure_ascii=False)
    return f"<tool_response>\n{payload}\n</tool_response>"


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract all <tool_call> JSON objects from an assistant turn."""
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    matches = _TOOL_CALL_RE.findall(text)
    if not matches and "<tool_call>" in text:
        raw = text.split("<tool_call>", 1)[1].strip()
        matches = [raw]
    for raw in matches:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON in <tool_call>: {e}")
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            errors.append("Tool call JSON must be an object with a 'name' field.")
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                errors.append(f"Tool call 'arguments' string is not valid JSON: {args[:120]}")
                continue
        if not isinstance(args, dict):
            errors.append("Tool call 'arguments' must be a JSON object.")
            continue
        calls.append({"name": str(obj["name"]), "arguments": args})
    return calls, errors


# ---------------------------------------------------------------------------
# Model-Agnostic ChatFormatter Abstraction
# ---------------------------------------------------------------------------

def render_olmoe_chat(
    messages: list[dict[str, str]],
    eos_token: str = "<|endoftext|>",
    add_generation_prompt: bool = False,
) -> str:
    """Exact deterministic renderer matching allenai/OLMoE-1B-7B-0924-Instruct chat_template."""
    parts = [eos_token]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|system|>\n{content}\n")
        elif role == "user":
            parts.append(f"<|user|>\n{content}\n")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}{eos_token}\n")
        else:
            raise ValueError(f"Unsupported role: {role!r}")
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "".join(parts)


def render_chatml(
    messages: list[dict[str, str]],
    eos_token: str = "<|im_end|>",
    add_generation_prompt: bool = False,
) -> str:
    """Clean ChatML renderer for generic Base models without a built-in chat_template."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}{eos_token}\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


@dataclass
class ChatFormatter:
    """Model-agnostic chat renderer + multi-turn assistant-only loss masker."""

    style: str  # 'olmoe', 'hf_template', or 'chatml'
    eos_token: str = "<|endoftext|>"
    tokenizer: Any = None

    def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
        if self.style == "olmoe":
            return render_olmoe_chat(messages, eos_token=self.eos_token, add_generation_prompt=add_generation_prompt)
        if self.style == "chatml":
            return render_chatml(messages, eos_token=self.eos_token, add_generation_prompt=add_generation_prompt)
        if self.style == "hf_template":
            assert self.tokenizer is not None, "hf_template style requires a tokenizer"
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        raise ValueError(f"Unknown chat style: {self.style!r}")

    def stop_strings(self, extra: list[str] | None = None) -> list[str]:
        stops = list(extra or [])
        if self.eos_token and self.eos_token not in stops:
            stops.append(self.eos_token)
        return stops

    def tokenize_with_assistant_mask(
        self,
        messages: list[dict[str, str]],
        tokenizer: Any,
        max_seq_len: int | None = MAX_SEQ_LEN,
    ) -> tuple[list[int], list[int]] | None:
        """Tokenize any multi-turn conversation with exact assistant-only loss masking."""
        full_text = self.render(messages, add_generation_prompt=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if max_seq_len is not None and len(full_ids) > max_seq_len:
            return None

        loss_mask = [0] * len(full_ids)
        eos_id = tokenizer.eos_token_id

        if self.style == "olmoe":
            eos = self.eos_token
            prefix = eos
            for msg in messages:
                role, content = msg["role"], msg["content"]
                if role == "system":
                    prefix += f"<|system|>\n{content}\n"
                elif role == "user":
                    prefix += f"<|user|>\n{content}\n"
                elif role == "assistant":
                    p_before = prefix + "<|assistant|>\n"
                    p_after = p_before + content + eos
                    s_idx = min(len(tokenizer.encode(p_before, add_special_tokens=False)), len(full_ids))
                    e_idx = min(len(tokenizer.encode(p_after, add_special_tokens=False)), len(full_ids))
                    for idx in range(s_idx, e_idx):
                        loss_mask[idx] = 1
                    if e_idx > 0 and full_ids[e_idx - 1] == eos_id:
                        loss_mask[e_idx - 1] = 1
                    prefix = p_after + "\n"
        else:
            # Generic prefix-delta masking: works for hf_template (Llama/Qwen/Mistral) and chatml!
            for i, msg in enumerate(messages):
                if msg["role"] != "assistant":
                    continue
                p_before = self.render(messages[:i], add_generation_prompt=True)
                p_after = self.render(messages[: i + 1], add_generation_prompt=False)
                s_idx = min(len(tokenizer.encode(p_before, add_special_tokens=False)), len(full_ids))
                e_idx = min(len(tokenizer.encode(p_after, add_special_tokens=False)), len(full_ids))
                for idx in range(s_idx, e_idx):
                    loss_mask[idx] = 1

        if sum(loss_mask) == 0:
            return None
        return full_ids, loss_mask


def get_chat_formatter(tokenizer: Any = None, style: str = "auto") -> ChatFormatter:
    """Resolve the appropriate ChatFormatter for any HF tokenizer or explicit style."""
    eos = getattr(tokenizer, "eos_token", None) or "<|endoftext|>"
    name = str(getattr(tokenizer, "name_or_path", "") or "").lower()
    if style == "auto":
        if "olmoe" in name:
            resolved = "olmoe"
        elif tokenizer is not None and getattr(tokenizer, "chat_template", None):
            resolved = "hf_template"
        else:
            resolved = "chatml"
    else:
        resolved = style
    return ChatFormatter(style=resolved, eos_token=eos, tokenizer=tokenizer)


def tokenize_with_assistant_mask(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int | None = MAX_SEQ_LEN,
    chat_style: str = "auto",
) -> tuple[list[int], list[int]] | None:
    """Convenience wrapper using `get_chat_formatter(tokenizer, style=chat_style)`."""
    fmt = get_chat_formatter(tokenizer, style=chat_style)
    return fmt.tokenize_with_assistant_mask(messages, tokenizer, max_seq_len=max_seq_len)
