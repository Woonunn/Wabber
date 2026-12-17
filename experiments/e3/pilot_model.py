"""Preserve native customer-service messages alongside native tool calls."""

import asyncio
import json
import time
from datetime import datetime, timezone

from openai import APIStatusError

from benchmarks.DataSciBench.langgraph_agent.model_client import DeepSeekClient


def retail_decision(response: dict) -> dict:
    """Route ordinary assistant text to the customer without inventing another model call."""
    choice = response["choices"][0]
    message = choice["message"]
    calls = message.get("tool_calls")
    if calls and choice["finish_reason"] == "tool_calls":
        parsed = [{"tool": c["function"]["name"], "args": json.loads(c["function"]["arguments"])} for c in calls]
        if any(c["tool"] == "submit_result" for c in parsed):
            if len(parsed) != 1:
                raise ValueError("Final answer cannot accompany tools")
            return parsed[0]["args"]
        return parsed[0] if len(parsed) == 1 else {"calls": parsed}
    if choice["finish_reason"] == "stop" and isinstance(message.get("content"), str) and message["content"].strip():
        try:
            parsed = json.loads(message["content"])
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            if set(parsed) == {"answer"} and isinstance(parsed["answer"], dict):
                return parsed
            if set(parsed) == {"tool", "args"} and isinstance(parsed["args"], dict):
                return parsed["args"] if parsed["tool"] == "submit_result" else parsed
        return {"tool": "speak_to_user", "args": {"message": message["content"]}}
    raise ValueError("Incomplete or empty model response")


class RetailModel(DeepSeekClient):
    """Reuse the baseline endpoint and parameters, accepting the dialogue required by Retail."""

    async def decide(self, phase, iteration, messages):
        """Record the unchanged API response; customer simulation is outside this duration."""
        request = {"model": self.config["name"], "messages": messages, **self.model_parameters(),
                   "tools": [{"type": "function", "function": d} for d in self.tool_definitions] + [
                       {"type": "function", "function": {"name": "submit_result", "description": "Finish after the customer stops.",
                        "parameters": {"type": "object", "properties": {"answer": {"type": "object"}}, "required": ["answer"]}}}],
                   "parallel_tool_calls": False}
        self.recorder.emit("llm_start", phase=phase, iteration=iteration, request=request)
        started = datetime.now(timezone.utc).isoformat()
        start = time.perf_counter()
        for attempt in range(self.config.get("retries", 1) + 1):
            attempt_start, raw = time.perf_counter(), None
            try:
                response = await self.client.chat.completions.create(**request)
                raw = response.model_dump(mode="json")
                decision = retail_decision(raw)
                self.recorder.emit("llm", phase=phase, iteration=iteration, request=request, response=raw,
                    decision=decision, requested_model=request["model"], actual_model=response.model,
                    response_id=response.id, usage=raw.get("usage"), started_utc=started,
                    ended_utc=datetime.now(timezone.utc).isoformat(), duration_s=time.perf_counter() - start,
                    attempts=attempt + 1, source="live_official_api")
                return decision
            except Exception as exc:
                status = exc.status_code if isinstance(exc, APIStatusError) else None
                retry = attempt < self.config.get("retries", 1) and (status in (429, 500, 502, 503, 504) or status is None)
                delay = 2**attempt + self.random.random() * .1 if retry else None
                self.recorder.emit("llm_error", phase=phase, iteration=iteration, attempt=attempt + 1,
                    status_code=status, error_type=type(exc).__name__,
                    error=str(exc).replace(self.client.api_key, "[redacted]")[:2000], request=request,
                    response=raw, usage=raw.get("usage") if raw else None,
                    duration_s=time.perf_counter() - attempt_start, retry_delay_s=delay)
                if not retry:
                    raise
                await asyncio.sleep(delay)
