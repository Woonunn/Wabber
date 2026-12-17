"""Regrade frozen Gaia2 event logs while preserving the judge's verdict tokens."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from experiments.e3.gaia2_pilot import OUTPUT, ROOT, api_messages, append, encoded, load_scenario, verified_plan, write


def regrade(model: str, identity: str, profile: str = "qwen") -> None:
    """Use the original graph checker on saved events; never rerun candidate tools/models."""
    from dotenv import load_dotenv
    from openai import OpenAI
    from are.simulation.agents.llm.llm_engine import LLMEngine
    from are.simulation.environment import Environment
    from are.simulation.scenarios.scenario_imported_from_json.utils import preprocess_scenario
    from are.simulation.types import CompletedEvent, EventLog
    from are.simulation.validation.configs import GraphPerEventJudgeConfig

    plan = verified_plan()
    if model not in plan["models"]:
        raise ValueError("Model is not part of the sealed pilot")
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    folder = OUTPUT / "runs" / model / identity
    destination = folder / ("regrade-verbatim-judge" if profile == "qwen" else "regrade-default-judge")
    destination.mkdir(exist_ok=False)
    load_dotenv(ROOT / ".env")
    judge_model = plan["judge_model"] if profile == "qwen" else "meta-llama/llama-3.3-70b-instruct"
    endpoint = plan["api_base_url"] if profile == "qwen" else "https://openrouter.ai/api/v1"
    key_env = plan["api_key_env"] if profile == "qwen" else "OPENROUTER_API_KEY"
    client = OpenAI(api_key=os.environ[key_env], base_url=endpoint, timeout=240, max_retries=0)
    records = []

    class Judge(LLMEngine):
        def chat_completion(self, messages, stop_sequences=None, **kwargs):
            record = {"role": "judge", "model": self.model_name, "started_ns": time.time_ns(), "complete": False,
                      "prompt_sha256": hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()}
            text, reasoning, finish = "", "", None
            try:
                with client.chat.completions.create(
                    model=self.model_name, messages=api_messages(messages), stream=True,
                    stream_options={"include_usage": True}, max_tokens=plan["model_settings"]["max_tokens"],
                    temperature=plan["model_settings"]["temperature"],
                    extra_body={"enable_thinking": plan["model_settings"]["enable_thinking"]} if profile == "qwen" else {},
                ) as stream:
                    for chunk in stream:
                        if chunk.usage:
                            record["usage"] = chunk.usage.model_dump()
                        if chunk.choices:
                            choice = chunk.choices[0]
                            text += choice.delta.content or ""
                            reasoning += getattr(choice.delta, "reasoning_content", None) or ""
                            finish = choice.finish_reason or finish
                record["complete"] = finish == "stop"
                assert record["complete"], finish
                # Verdict tokens are case-sensitive; pass the response through verbatim.
                return text, None
            finally:
                record.update(ended_ns=time.time_ns(), text=text, reasoning=reasoning)
                records.append(record)
                append(destination / "judge-calls.jsonl", record)

    scenario = load_scenario(Path(task["path"]))
    preprocess_scenario(scenario, GraphPerEventJudgeConfig(engine=Judge(judge_model)),
                        offline_validation=True, max_scenario_duration=plan["timeout_s"])
    apps = {app.name: app for app in scenario.apps}
    raw = json.loads((folder / "official-event-log.json").read_text())["past_events"]
    events, skipped = [], []
    for row in raw:
        action = row.get("action", {})
        if not action or action.get("class_name") == "ConditionCheckAction":
            assert row["event_type"] not in {"AGENT", "USER"}, row
            skipped.append({"event_id": row["event_id"], "event_type": row["event_type"]})
            continue
        event = CompletedEvent.from_dict(row)
        app = apps[action["app_name"]]
        event.action.app = app
        event.action.function = getattr(app, action["function_name"])
        assert event.tool_name == action["class_name"] + "__" + action["function_name"]
        events.append(event)
    env = Environment()
    env.event_log = EventLog.from_list_view(events)
    result = scenario.validate(env)
    assert all(record["complete"] for record in records)
    write(destination / "validation.json", json.loads(encoded(result)))
    write(destination / "protocol.json", {
        "reason": "Global True/False replacement corrupted official case-sensitive [[True]] verdict tokens",
        "judge_response_transform": "none; verbatim", "candidate_model_calls": 0, "candidate_tool_calls": 0,
        "judge_calls": len(records), "reconstructed_completed_events": len(events), "skipped_internal_events": skipped,
        "input_event_log_sha256": hashlib.sha256((folder / "official-event-log.json").read_bytes()).hexdigest(),
        "original_result_preserved": True, "grading_implementation": "Unmodified upstream offline GraphPerEventJudge",
        "judge_model": judge_model, "judge_profile": profile, "judge_endpoint": endpoint,
        "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    client.close()
    print(json.dumps({"model": model, "id": identity, "success": result.success, "judge_calls": len(records)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--judge-profile", choices=("qwen", "official"), default="qwen")
    args = parser.parse_args()
    regrade(args.model, args.identity, args.judge_profile)
