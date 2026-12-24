#!/usr/bin/env python3
"""Run Stage 2 independently; save raw outputs without requiring WSI/Stage 3."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adenoma_agent.agentflow.stages.stage2_planning.service import PlanningAgent  # noqa: E402
from adenoma_agent.agentflow.stages.stage2_planning.transport import (  # noqa: E402
    DeepSeekAPIPlanningBackend,
    HttpPlanningBackend,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--round-id", type=int, default=0)
    parser.add_argument("--input-state-id", default=None)
    parser.add_argument("--backend", choices=("deepseek_api", "http"), default="deepseek_api")
    parser.add_argument("--endpoint", default="https://api.deepseek.com/chat/completions")
    parser.add_argument(
        "--api-key-file", default=str(ROOT / "configs/agentflow/deepseek_api_key.txt"),
        help="File containing the DeepSeek API key",
    )
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking-type", choices=("disabled", "enabled"), default="enabled")
    parser.add_argument("--reasoning-effort", choices=("low", "high", "max"), default=None)
    parser.add_argument("--no-json-mode", action="store_true", help="Do not request JSON response mode")
    parser.add_argument("--prompt", default=str(ROOT / "projects/agentflow/prompts/differential_diagnosis_planner_direct_11class.md"))
    parser.add_argument("--timeout-seconds", type=float, default=180)
    parser.add_argument("--max-new-tokens", type=int, default=12000)
    parser.add_argument("--max-attempts", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)

    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate input JSON key: " + key)
            value[key] = item
        return value

    data = json.loads(Path(args.input_json).read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if args.backend == "deepseek_api":
        backend = DeepSeekAPIPlanningBackend(
            api_key_file=args.api_key_file or None, endpoint=args.endpoint, model=args.model,
            timeout_seconds=args.timeout_seconds, temperature=args.temperature,
            json_mode=not args.no_json_mode, thinking_type=args.thinking_type,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        backend = HttpPlanningBackend(args.endpoint, args.timeout_seconds)
    planner = PlanningAgent(backend, args.prompt, args.max_attempts, args.max_new_tokens,
                            magnification_contract="single_value_v2", morphology_clue_count=3)
    result = planner.plan(
        data, case_id=args.case_id, output_dir=args.output_dir,
        round_id=args.round_id, input_state_id=args.input_state_id,
    )
    print(json.dumps({
        "status": result.status, "invocation_id": result.invocation_id,
        "attempts": list(result.attempts), "validation": dict(result.validation),
    }, ensure_ascii=False, indent=2))
    return 0 if result.status == "ready_for_retrieval" else 1


if __name__ == "__main__":
    raise SystemExit(main())
