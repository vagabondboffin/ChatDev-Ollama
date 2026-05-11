# demos/chatdev-ollama/ChatDev-Ollama/camel/model_backend.py
from __future__ import annotations

import abc
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import requests

from camel.typing import ModelType

logger = logging.getLogger("OllamaModelBackend")
logging.basicConfig(level=logging.INFO)

# ---- Optional llmmas-otel integration (safe import) -------------------------
try:
    from llmmas_otel.span_factory import default_span_factory as _llmmas_sf
    from llmmas_otel.injection.types import DecisionKind, InjectionDecision
except Exception:  # pragma: no cover
    _llmmas_sf = None
    DecisionKind = None  # type: ignore
    InjectionDecision = None  # type: ignore


# ---- Base interface ---------------------------------------------------------
class ModelBackend(abc.ABC):
    @abc.abstractmethod
    def run(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        raise NotImplementedError


# ---- Model factory (ChatAgent imports this) --------------------------------
class ModelFactory:
    """
    CAMEL's ChatAgent expects:
        ModelFactory.create(model, model_config_dict) -> ModelBackend
    In this repo we always route to Ollama (OpenAI-compatible endpoint).
    """

    @staticmethod
    def create(
        model: Union[ModelType, str, None],
        model_config_dict: Optional[Dict[str, Any]] = None,
    ) -> ModelBackend:
        return OllamaModelBackend(model=model, model_config_dict=model_config_dict or {})


# ---- Ollama backend ---------------------------------------------------------
@dataclass
class OllamaModelBackend(ModelBackend):
    """
    Uses Ollama's OpenAI-compatible endpoint:
      POST {OPENAI_BASE_URL}/v1/chat/completions
    """

    model: Union[ModelType, str, None] = None
    model_config_dict: Dict[str, Any] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.model_config_dict is None:
            self.model_config_dict = {}

        # This message is what you keep seeing; harmless, but useful to confirm
        logger.info("OpenAI new API available but forcing old format for Ollama compatibility")

    @staticmethod
    def _resolve_base_url() -> str:
        base = (
            os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or "http://127.0.0.1:11434"
        )
        base = base.strip().rstrip("/")
        return base

    @classmethod
    def _openai_chat_url(cls) -> str:
        base = cls._resolve_base_url()
        # user sometimes sets OPENAI_BASE_URL=http://127.0.0.1:11434 (root)
        # sometimes /v1; handle both safely
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    @staticmethod
    def _messages_to_input_text(messages: List[Dict[str, str]]) -> str:
        # deterministic, readable payload for trace + injection matching
        return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _try_parse_messages_from_text(text: str) -> Optional[List[Dict[str, str]]]:
        try:
            obj = json.loads(text)
            if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
                # very light validation
                if all(("role" in x and "content" in x) for x in obj):
                    return obj  # type: ignore
        except Exception:
            pass
        return None

    def _resolve_model_name(self) -> str:
        # highest priority: env OLLAMA_MODEL
        env_model = os.environ.get("OLLAMA_MODEL")
        if env_model:
            return env_model

        # if CAMEL passed a ModelType, ignore it and still use a sensible default
        if isinstance(self.model, str) and self.model.strip():
            return self.model.strip()

        return "llama2:latest"

    def _apply_decision_pre_request(
        self,
        decision: Optional["InjectionDecision"],
        messages: List[Dict[str, str]],
        input_text: str,
    ) -> tuple[List[Dict[str, str]], str]:
        """
        Apply *pre-request* decisions (DELAY, DROP, RAISE, RETURN, MUTATE).
        For RETURN we return a special marker by raising a private exception.
        """
        if decision is None or DecisionKind is None:
            return messages, input_text

        kind = decision.kind

        if kind == DecisionKind.DELAY:
            delay_ms = decision.delay_ms or 0
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            return messages, input_text

        if kind == DecisionKind.DROP:
            raise RuntimeError("LLM call dropped by fault injection decision")

        if kind == DecisionKind.RAISE:
            exc = decision.raise_exception or RuntimeError("Injected exception (no payload)")
            raise exc

        if kind == DecisionKind.RETURN:
            # The engine may give you a full OpenAI-like response or just text.
            # We'll normalize below in run().
            raise _InjectedReturn(decision.return_value)

        if kind == DecisionKind.MUTATE:
            mutated = decision.mutated_payload
            if mutated:
                # mutated payload is usually a string; try interpret as full messages JSON
                parsed = self._try_parse_messages_from_text(mutated)
                if parsed is not None:
                    return parsed, mutated
                # otherwise treat it as a new user prompt
                new_msgs = [{"role": "user", "content": mutated}]
                return new_msgs, self._messages_to_input_text(new_msgs)

        return messages, input_text

    def run(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        model_name = self._resolve_model_name()
        url = self._openai_chat_url()

        # model config from ChatDev/CAMEL
        temperature = self.model_config_dict.get("temperature", None)
        top_p = self.model_config_dict.get("top_p", None)
        max_tokens = self.model_config_dict.get("max_tokens", None)
        stream = False

        request_id = str(uuid.uuid4())
        input_text = self._messages_to_input_text(messages)

        # ---- Trace + injection decision comes from llmmas_otel span_factory ----
        if _llmmas_sf is not None:
            with _llmmas_sf.llm_call(
                provider_name="ollama",
                model=model_name,
                operation_name="chat.completions",
                request_id=request_id,
                input_text=input_text,
                record_input=True,
            ) as ctx:
                decision = getattr(ctx, "decision", None)

                # Apply pre-request decisions (may raise _InjectedReturn)
                try:
                    messages2, input_text2 = self._apply_decision_pre_request(
                        decision=decision,
                        messages=messages,
                        input_text=input_text,
                    )
                except _InjectedReturn as ir:
                    return _normalize_return_value(ir.value)

                payload: Dict[str, Any] = {
                    "model": model_name,
                    "messages": messages2,
                    "stream": stream,
                }
                if temperature is not None:
                    payload["temperature"] = temperature
                if top_p is not None:
                    payload["top_p"] = top_p
                if max_tokens is not None:
                    payload["max_tokens"] = max_tokens

                logger.info(f"Sending request to Ollama OpenAI-compat: {url}")
                r = requests.post(url, json=payload, timeout=(30, 600))
                r.raise_for_status()
                return r.json()

        # ---- No llmmas_otel available: just call Ollama normally ----
        payload2: Dict[str, Any] = {"model": model_name, "messages": messages, "stream": stream}
        if temperature is not None:
            payload2["temperature"] = temperature
        if top_p is not None:
            payload2["top_p"] = top_p
        if max_tokens is not None:
            payload2["max_tokens"] = max_tokens

        logger.info(f"Sending request to Ollama OpenAI-compat: {url}")
        r2 = requests.post(url, json=payload2, timeout=60)
        r2.raise_for_status()
        return r2.json()


# ---- helpers ----------------------------------------------------------------
class _InjectedReturn(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


def _normalize_return_value(value: Any) -> Dict[str, Any]:
    """
    Normalize injected RETURN value into OpenAI chat.completions-like response.
    Accepts:
      - already-structured dict => returned directly
      - plain string => wrapped into choices[0].message.content
      - None => empty content
    """
    if isinstance(value, dict):
        return value

    content = ""
    if value is None:
        content = ""
    elif isinstance(value, str):
        content = value
    else:
        content = str(value)

    return {
        "id": f"chatcmpl-injected",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": os.environ.get("OLLAMA_MODEL", "unknown"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }