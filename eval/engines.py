"""Pluggable InferenceEngine abstraction for Assignment 2 & Assignment 3.

Assignment 3 students can implement a subclass of `InferenceEngine` (with custom
KV-cache, prefix reuse across turns, MoE batching, or EP inference) and pass it
directly to `eval/run_eval.py --engine custom:my_module:MyEngine`.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_format import (
    ChatFormatter,
    DEFAULT_TOKENIZER_ID,
    MAX_SEQ_LEN,
    format_tool_call,
    get_chat_formatter,
)


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    latency_sec: float
    ttft_sec: float | None = None
    stop_reason: str = "eos"


class InferenceEngine(ABC):
    """Minimal model-agnostic interface expected by the 3-tier coding-agent eval harness."""

    formatter: ChatFormatter = get_chat_formatter(None, style="olmoe")

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Generate completion text for a single rendered OLMoE chat prompt."""

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 512,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[GenerationResult]:
        """Optional batched generation (override in Assignment 3 for throughput)."""
        return [
            self.generate(p, max_new_tokens=max_new_tokens, stop=stop, temperature=temperature)
            for p in prompts
        ]

    def reset_session(self, session_id: str | None = None) -> None:
        """Hook called between independent tasks (useful for clearing prefix KV caches)."""


class HFInferenceEngine(InferenceEngine):
    """Model-agnostic PyTorch/HuggingFace BF16 inference engine (OLMoE, Qwen, Llama, etc.)."""

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str | None = None,
        chat_style: str = "auto",
        device: str = "cuda",
        dtype: str = "bfloat16",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        tok_id = tokenizer_path or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tok_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.formatter = get_chat_formatter(self.tokenizer, style=chat_style)
        torch_dtype = getattr(torch, dtype)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch_dtype,
            ).to(device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
            ).to(device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> GenerationResult:
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] > MAX_SEQ_LEN - 16:
            input_ids = input_ids[:, -(MAX_SEQ_LEN - 16) :]
        prompt_len = int(input_ids.shape[1])
        input_ids = input_ids.to(self.device)
        attention_mask = torch.ones_like(input_ids)

        stop_strs = [s for s in (stop or []) if s]
        tok = self.tokenizer

        class _StopOnStrings(StoppingCriteria):
            def __init__(self):
                self.triggered: str | None = None

            def __call__(self, cur_ids, scores, **kwargs) -> bool:
                gen = cur_ids[0, prompt_len:]
                # Decode only tail window for speed
                tail = tok.decode(
                    gen[-32:],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for s in stop_strs:
                    if s in tail:
                        self.triggered = s
                        return True
                return False

        stopper = _StopOnStrings()
        criteria = StoppingCriteriaList([stopper]) if stop_strs else None

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=criteria,
                use_cache=True,
            )
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0, prompt_len:]
        gen_len = int(gen_ids.shape[0])
        text = self.tokenizer.decode(
            gen_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        stop_reason = "length"
        if self.tokenizer.eos_token and self.tokenizer.eos_token in text:
            text = text.split(self.tokenizer.eos_token, 1)[0]
            stop_reason = "eos"
        for s in stop_strs:
            if s in text:
                # Keep closing </tool_call> tag so parser sees complete tag!
                if s == "</tool_call>":
                    text = text.split(s, 1)[0] + s
                else:
                    text = text.split(s, 1)[0]
                stop_reason = f"stop:{s}"
                break

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_len,
            generated_tokens=gen_len,
            latency_sec=dt,
            stop_reason=stop_reason,
        )

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 512,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[GenerationResult]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [
                self.generate(
                    prompts[0],
                    max_new_tokens=max_new_tokens,
                    stop=stop,
                    temperature=temperature,
                )
            ]

        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok = self.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        eos_id = tok.eos_token_id

        raw_ids: list[list[int]] = []
        prompt_lens: list[int] = []
        for p in prompts:
            ids = tok.encode(p, add_special_tokens=False)
            if len(ids) > MAX_SEQ_LEN - 16:
                ids = ids[-(MAX_SEQ_LEN - 16) :]
            raw_ids.append(ids)
            prompt_lens.append(len(ids))

        max_in_len = max(prompt_lens)
        bsz = len(prompts)
        # Proactive VRAM budget guard for 24GB GPUs (avoids allocator OOM-retry warnings on long multi-turn batches)
        max_batch_tokens = 14000
        if bsz > 1 and bsz * (max_in_len + max_new_tokens) > max_batch_tokens:
            mid = bsz // 2
            left = self.generate_batch(prompts[:mid], max_new_tokens=max_new_tokens, stop=stop, temperature=temperature)
            right = self.generate_batch(prompts[mid:], max_new_tokens=max_new_tokens, stop=stop, temperature=temperature)
            return left + right

        input_ids = torch.full((bsz, max_in_len), pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_in_len), dtype=torch.long, device=self.device)
        for i, ids in enumerate(raw_ids):
            n = len(ids)
            if n > 0:
                input_ids[i, max_in_len - n :] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attention_mask[i, max_in_len - n :] = 1

        stop_strs = [s for s in (stop or []) if s]

        class _BatchStopOnStrings(StoppingCriteria):
            def __init__(self):
                self.done: list[bool] = [False] * bsz
                self.stop_len: list[int | None] = [None] * bsz

            def __call__(self, cur_ids, scores, **kwargs) -> bool:
                gen_len = int(cur_ids.shape[1] - max_in_len)
                if gen_len <= 0:
                    return False
                all_done = True
                for i in range(bsz):
                    if self.done[i]:
                        continue
                    last_tok = int(cur_ids[i, -1].item())
                    if eos_id is not None and last_tok == eos_id:
                        self.done[i] = True
                        self.stop_len[i] = gen_len
                        continue
                    tail_start = max(max_in_len, int(cur_ids.shape[1]) - 32)
                    tail = tok.decode(
                        cur_ids[i, tail_start:],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    hit = False
                    for s in stop_strs:
                        if s in tail:
                            self.done[i] = True
                            self.stop_len[i] = gen_len
                            hit = True
                            break
                    if not hit:
                        all_done = False
                return all_done

        stopper = _BatchStopOnStrings() if stop_strs else None
        criteria = StoppingCriteriaList([stopper]) if stopper is not None else None

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    stopping_criteria=criteria,
                    use_cache=True,
                )
        except torch.cuda.OutOfMemoryError:
            del input_ids, attention_mask
            torch.cuda.empty_cache()
            if bsz <= 1:
                raise
            mid = bsz // 2
            left = self.generate_batch(prompts[:mid], max_new_tokens=max_new_tokens, stop=stop, temperature=temperature)
            right = self.generate_batch(prompts[mid:], max_new_tokens=max_new_tokens, stop=stop, temperature=temperature)
            return left + right
        dt = time.perf_counter() - t0
        out_cpu = out_ids.cpu()
        del input_ids, attention_mask, out_ids
        amortized_dt = dt / bsz

        results: list[GenerationResult] = []
        for i in range(bsz):
            gen_ids = out_cpu[i, max_in_len:]
            if stopper is not None and stopper.stop_len[i] is not None:
                gen_ids = gen_ids[: stopper.stop_len[i]]
            elif eos_id is not None:
                eos_pos = (gen_ids == eos_id).nonzero(as_tuple=False)
                if eos_pos.numel() > 0:
                    gen_ids = gen_ids[: int(eos_pos[0].item()) + 1]

            gen_len = int(gen_ids.shape[0])
            text = tok.decode(
                gen_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )

            stop_reason = "length"
            if tok.eos_token and tok.eos_token in text:
                text = text.split(tok.eos_token, 1)[0]
                stop_reason = "eos"
            for s in stop_strs:
                if s in text:
                    if s == "</tool_call>":
                        text = text.split(s, 1)[0] + s
                    else:
                        text = text.split(s, 1)[0]
                    stop_reason = f"stop:{s}"
                    break

            results.append(
                GenerationResult(
                    text=text,
                    prompt_tokens=prompt_lens[i],
                    generated_tokens=gen_len,
                    latency_sec=amortized_dt,
                    stop_reason=stop_reason,
                )
            )
        return results


class MockOracleEngine(InferenceEngine):
    """CPU-only oracle engine for verifying the entire eval harness end-to-end.

    Expects optional task context injected via `set_oracle_task(...)` by run_eval.py.
    """

    def __init__(self):
        self._task: dict[str, Any] = {}
        self._turn: int = 0

    def set_oracle_task(self, task: dict[str, Any]) -> None:
        self._task = task
        self._turn = 0

    def reset_session(self, session_id: str | None = None) -> None:
        self._turn = 0

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        kind = self._task.get("_oracle_kind")
        if kind == "tier1":
            text = self._task["reference_assistant"]
        elif kind == "tier2_humaneval":
            text = f"```python\n{self._task['prompt']}{self._task['canonical_solution']}\n```"
        elif kind == "tier2_mbpp":
            text = f"```python\n{self._task['code']}\n```"
        elif kind == "tier3":
            buggy_file = self._task["buggy_file"]
            ref_code = self._task["reference_solution_file"][buggy_file]
            if self._turn == 0:
                text = f"Let me run the tests first.\n{format_tool_call('run_tests', {})}"
            elif self._turn == 1:
                text = f"Let me inspect `{buggy_file}`.\n{format_tool_call('read_file', {'path': buggy_file})}"
            elif self._turn == 2:
                text = f"Writing the fixed implementation.\n{format_tool_call('write_file', {'path': buggy_file, 'content': ref_code})}"
            elif self._turn == 3:
                text = f"Re-running tests to verify.\n{format_tool_call('run_tests', {})}"
            else:
                text = f"All tests now pass after fixing `{buggy_file}`."
            self._turn += 1
        else:
            text = "Done."
        dt = max(1e-6, time.perf_counter() - t0)
        return GenerationResult(
            text=text,
            prompt_tokens=max(1, len(prompt) // 4),
            generated_tokens=max(1, len(text) // 4),
            latency_sec=dt,
            stop_reason="eos",
        )


def load_engine(engine_spec: str, model_path: str | None = None, **kwargs: Any) -> InferenceEngine:
    """Instantiate an InferenceEngine from 'hf', 'mock_oracle', or 'custom:module:ClassName'."""
    if engine_spec == "mock_oracle":
        return MockOracleEngine()
    if engine_spec == "hf":
        if not model_path:
            raise ValueError("--model is required for --engine hf")
        return HFInferenceEngine(model_path=model_path, **kwargs)
    if engine_spec.startswith("custom:"):
        _, mod_name, cls_name = engine_spec.split(":", 2)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        return cls(model_path=model_path, **kwargs)
    raise ValueError(f"Unknown engine spec: {engine_spec!r}")
