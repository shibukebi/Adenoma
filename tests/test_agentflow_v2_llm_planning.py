import copy
import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import patch
from types import SimpleNamespace

import requests

from adenoma_agent.agentflow.planner import (
    PlanningAgent, LegacyPlanningAgent, build_planning_input, validate_morphology_plan, validate_planning_input,
)
from adenoma_agent.agentflow.planning_transport import (
    DeepSeekAPIPlanningBackend, HttpPlanningBackend, RawPlanningCompletion,
)
from adenoma_agent.agentflow.planning_generation import generate_planning_raw, explicit_answer_span
from adenoma_agent.agentflow.orchestrator_v2 import AgentFlowV2Orchestrator, VirtualROICropper
from adenoma_agent.agentflow.reviewer import ScriptedReviewerBackend
from adenoma_agent.agentflow.contracts import PlanDecision, ReviewerAction
from adenoma_agent.agentflow.contracts.stages import Stage2PlanningResult
from adenoma_agent.agentflow.stages.stage3_retrieval.requests import EvidenceRequestAdapter
from test_agentflow_v2_runtime import _available_seed, _manifest_row, _write_jsonl


def planning_input():
    return {
        "hypotheses": [{"id": "H1", "diagnosis": "SSL"}, {"id": "H2", "diagnosis": "HP"}, {"id": "H3", "diagnosis": "TSA"}],
        "observed_evidence": [{"feature": "basal_crypt_dilation", "status": "uncertain", "source": "vlm_description", "roi_id": "ROI_001", "magnification": "10x", "review_status": "pending"}],
        "previous_plans": [{"clue_id": "C01", "feature_name": "basal crypt dilation", "execution_status": "retrieved"}],
        "unresolved_questions": ["Whether basal crypt distortion is present"],
    }


def valid_plan(data=None):
    hypotheses = (data or planning_input())["hypotheses"]
    names = [row["diagnosis"] for row in hypotheses]
    refs = [row.get("id", "H" + str(index)) for index, row in enumerate(hypotheses, 1)]
    modern = all("id" in row for row in hypotheses)
    descriptions = (
        "H&E colorectal mucosa with dilated crypt bases.",
        "H&E colorectal mucosa with surface-limited serration and straight crypt bases.",
        "H&E colorectal mucosa with ectopic crypt formation.",
        "H&E colorectal epithelium with preserved surface maturation.",
    )
    feature_names = ("basal crypt dilation", "surface crypt pattern", "ectopic crypt structure", "epithelial maturation")
    clues = []
    for index in range(4):
        clues.append({
            "clue_id": "C0" + str(index + 1), "feature_name": feature_names[index],
            "morphological_definition": "Observe the visible feature in adequate tissue.",
            "discriminates": (["H1_H2"] if index == 0 else ["H1_H3"] if index == 1 else ["H2_H3"]) if modern else (names[:2] if index < 2 else names[1:]),
            "supports_if_present": [refs[0]] if index in (0, 3) else [refs[index]] if modern else ([names[0]] if index in (0, 3) else [names[index]]),
            "opposes_if_present": [refs[0]] if index in (1, 2) else [refs[1]] if modern else ([names[0]] if index in (1, 2) else [names[1]]),
            "retrieval_description": descriptions[index],
            "observation_requirements": {
                "recommended_magnification": [5], "required_anatomical_context": "Intact mucosal crypts",
                "requires_intact_architecture": True, "local_roi_assessability": "limited",
            },
            "priority": "P1" if index < 3 else "P2", "planning_rationale": "Compare competing candidates using actual observations.",
        })
    return {
        "planning_summary": {"leading_hypothesis": refs[0] if modern else names[0], "main_differential_challenge": "Distinguish the supplied candidates.", "planning_rationale": "Acquire both supporting evidence and counterevidence."},
        "differential_pairs": ([
            {"pair_id": pair, "key_diagnostic_difference": "Compare observable crypt and epithelial features."}
            for pair in ("H1_H2", "H1_H3", "H2_H3")
        ] if modern else [
            {"hypothesis_a": names[a], "hypothesis_b": names[b], "key_diagnostic_difference": "Compare observable crypt and epithelial features."}
            for a, b in ((0, 1), (0, 2), (1, 2))
        ]),
        "morphology_clues": clues,
        "additional_differentials": [{"diagnosis": "Other lesion", "reason": "Consider only if actual observations warrant it."}],
        "planning_limitations": ["No high-resolution observation is assumed."],
        "plan_status": "ready_for_retrieval",
    }


class ScriptedPlanningBackend:
    synthetic_stub = True

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def generate(self, messages, request_id, artifact_dir, generation_config):
        self.calls.append(copy.deepcopy(messages))
        value = self.responses.pop(0) if self.responses else valid_plan(json.loads(messages[1]["content"]))
        if isinstance(value, Exception):
            raise value
        if isinstance(value, RawPlanningCompletion):
            return value
        raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return RawPlanningCompletion(raw, model_id="fixture-deepseek", model_version="fixture-v1", finish_reason="stop")


class LLMPlanningTest(unittest.TestCase):
    def run_plan(self, root, responses=(), data=None, attempts=2):
        backend = ScriptedPlanningBackend(responses)
        result = PlanningAgent(backend, max_attempts=attempts).plan(
            data or planning_input(), case_id="case", output_dir=root, input_state_id="STATE_0",
        )
        return result, backend

    def test_llm_only_agent_does_not_load_kb_or_bind_rois(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "adenoma_agent.agentflow.legacy_planner.default_knowledge_base", side_effect=AssertionError("KB must not be read"),
        ):
            result, backend = self.run_plan(Path(directory))
            self.assertEqual(result.status, "ready_for_retrieval", result.validation)
            data = json.loads(backend.calls[0][1]["content"])
            self.assertEqual(data, planning_input())
            self.assertEqual(result.parsed_plan, valid_plan())
            self.assertFalse(hasattr(PlanningAgent(), "knowledge_base"))
            self.assertFalse(hasattr(PlanningAgent(), "action_binder"))

    def test_current_round_hypothesis_refs_are_validated_and_mapped_for_stage3(self):
        plan = valid_plan()
        result = Stage2PlanningResult(
            "case", 0, "STATE", "INVOCATION", "ready_for_retrieval", plan,
            {"valid": True}, (),
            {"H1": {"stable_hypothesis_id": "H_SSL", "diagnosis": "SSL"},
             "H2": {"stable_hypothesis_id": "H_HP", "diagnosis": "HP"},
             "H3": {"stable_hypothesis_id": "H_TSA", "diagnosis": "TSA"}},
        )
        request = EvidenceRequestAdapter().from_stage2(result)[0]
        self.assertEqual(request.supports_if_present, ("H_SSL",))
        self.assertEqual(request.opposes_if_present, ("H_HP",))

    def test_reject_scores_and_mixed_context_before_invocation(self):
        for section, extra in (("hypotheses", {"score": 0.9}), ("observed_evidence", {"ranking_score": 0.9}), ("previous_plans", {"status": "present"})):
            data = planning_input()
            data[section][0].update(extra)
            with self.subTest(section=section), tempfile.TemporaryDirectory() as directory:
                backend = ScriptedPlanningBackend()
                with self.assertRaises(ValueError):
                    PlanningAgent(backend).plan(data, case_id="case", output_dir=directory)
                self.assertEqual(backend.calls, [])

    def test_state_projection_uses_active_observations_without_kb_or_numeric_scores(self):
        hypotheses = {key: SimpleNamespace(hypothesis_id=key, ranking_score=score)
                      for key, score in [('H_SSL', 0.8), ('H_HP', 0.15), ('H_TSA', 0.05)]}
        state = SimpleNamespace(
            case_id='case', ledger_snapshot_id='SNAPSHOT',
            candidate_hypothesis_ids=tuple(hypotheses), hypothesis=hypotheses.__getitem__,
            active_evidence_ids=('NEW',), dysplasia_assessment=None, review_history=(),
            evidence_relations=(), discriminators=['KB_ONLY_FEATURE_MUST_NOT_BE_SENT'],
        )
        def record(evidence_id):
            return SimpleNamespace(
                evidence_id=evidence_id, evidence_type='reviewer_evidence', status='uncertain',
                feature='basal_crypt_dilation', source='vlm_description', roi_id='ROI_001', scale=10,
                metadata={'observation_id': 'OBS_' + evidence_id}, confidence=0.99,
            )
        snapshot = SimpleNamespace(case_id='case', snapshot_id='SNAPSHOT', records=[record('OLD'), record('NEW')])
        payload = build_planning_input(state, snapshot)
        self.assertEqual(len(payload['observed_evidence']), 1)
        self.assertEqual(payload['observed_evidence'][0]['observation_id'], 'OBS_NEW')
        self.assertEqual(payload['hypotheses'], [
            {'id': 'H1', 'diagnosis': 'Sessile serrated lesion without high-grade dysplasia'},
            {'id': 'H2', 'diagnosis': 'Hyperplastic polyp'},
            {'id': 'H3', 'diagnosis': 'Traditional serrated adenoma without high-grade dysplasia'},
        ])
        serialized = json.dumps(payload)
        for forbidden in ('confidence', 'ranking_score', 'KB_ONLY_FEATURE', 'OBS_OLD'):
            self.assertNotIn(forbidden, serialized)

    def test_raw_outputs_retry_and_original_plan_are_preserved(self):
        raw = '```json\n' + json.dumps(valid_plan()) + '\n```\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, backend = self.run_plan(root, [raw, valid_plan()])
            self.assertEqual(result.status, "ready_for_retrieval")
            self.assertEqual(len(result.attempts), 2)
            first, second = [Path(row["artifact_dir"]) for row in result.attempts]
            self.assertEqual((first / "model_output.txt").read_bytes(), raw.encode("utf-8"))
            self.assertFalse((first / "parsed_plan.json").exists())
            self.assertEqual(json.loads((second / "parsed_plan.json").read_text()), valid_plan())
            self.assertEqual(backend.calls[0], backend.calls[1][:2])
            self.assertIn("Expecting value", backend.calls[1][2]["content"])
            self.assertNotEqual(json.loads((first / "request.json").read_text())["request_id"], json.loads((second / "request.json").read_text())["request_id"])

    def test_invalid_plan_is_not_repaired_or_filtered(self):
        plan = valid_plan()
        plan["morphology_clues"][0]["priority"] = "P9"
        plan["dysplasia_assessment"] = {"required": False}
        plan["plan_status"] = "not_ready"
        original = copy.deepcopy(plan)
        with tempfile.TemporaryDirectory() as directory:
            result, _ = self.run_plan(Path(directory), [plan, plan])
            self.assertEqual(result.status, "ready_for_retrieval")
            self.assertEqual(len(result.attempts), 1)
            self.assertEqual(result.parsed_plan, original)
            for attempt in result.attempts:
                parsed = json.loads((Path(attempt["artifact_dir"]) / "parsed_plan.json").read_text())
                self.assertEqual(parsed, original)
            self.assertEqual(plan, original)

    def test_plan_metadata_is_preserved_verbatim(self):
        mutations = (
            lambda p: p["differential_pairs"].pop(),
            lambda p: p["morphology_clues"][1].update(opposes_if_present=[]),
            lambda p: p["morphology_clues"][0].update(retrieval_description="SSL"),
            lambda p: p.pop("planning_summary"),
            lambda p: p["morphology_clues"][1].update(clue_id="C01"),
        )
        for index, mutate in enumerate(mutations):
            plan = valid_plan()
            if index == 1:
                for clue in plan["morphology_clues"]:
                    clue["opposes_if_present"] = []
            mutate(plan)
            original = copy.deepcopy(plan)
            report = validate_morphology_plan(plan, planning_input())
            self.assertFalse(report["validation_performed"])
            self.assertEqual(plan, original)

    def test_clue_count_is_not_a_padding_rule(self):
        plan = valid_plan()
        plan["morphology_clues"].pop()
        report = validate_morphology_plan(plan, planning_input())
        self.assertTrue(report["valid"], report)
        self.assertFalse(report["validation_performed"])
        self.assertEqual(len(plan["morphology_clues"]), 3)

    def test_duplicate_keys_nan_and_truncation_are_not_repaired(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"planning_summary":'):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as directory:
                result, _ = self.run_plan(Path(directory), [raw], attempts=1)
                self.assertEqual(result.status, "failed")
                attempt = Path(result.attempts[0]["artifact_dir"])
                self.assertEqual((attempt / "model_output.txt").read_text(), raw)
                self.assertFalse((attempt / "parsed_plan.json").exists())

    def test_explicit_answer_span_keeps_entire_reasoning_output(self):
        answer = '\n' + json.dumps(valid_plan())
        raw = '<think>Visible service reasoning channel.</think>' + answer
        completion = RawPlanningCompletion(raw, (len(raw) - len(answer), len(raw)))
        with tempfile.TemporaryDirectory() as directory:
            result, _ = self.run_plan(Path(directory), [completion])
            self.assertEqual(result.status, "ready_for_retrieval")
            self.assertEqual((Path(result.attempts[0]["artifact_dir"]) / "model_output.txt").read_text(), raw)

    def test_generation_limit_is_reported_even_if_prefix_is_valid_json(self):
        completion = RawPlanningCompletion(json.dumps(valid_plan()), finish_reason="length")
        with tempfile.TemporaryDirectory() as directory:
            result, _ = self.run_plan(Path(directory), [completion], attempts=1)
            self.assertEqual(result.status, "failed")
            self.assertIn("length", result.validation["errors"][0])

    def test_missing_backend_fails_explicitly_without_fabricating_raw_text(self):
        with tempfile.TemporaryDirectory() as directory:
            result = PlanningAgent().plan(planning_input(), case_id="case", output_dir=directory)
            self.assertEqual(result.status, "failed")
            self.assertEqual(len(result.attempts), 2)
            self.assertFalse(any(Path(row["artifact_dir"]).joinpath("model_output.txt").exists() for row in result.attempts))

    def test_persistence_failure_stops_before_another_generation(self):
        original_open = Path.open
        def fail_raw(path, *args, **kwargs):
            if path.name == "model_output.txt":
                raise OSError("storage full")
            return original_open(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            backend = ScriptedPlanningBackend()
            with patch.object(Path, "open", fail_raw), self.assertRaises(OSError):
                PlanningAgent(backend).plan(planning_input(), case_id="case", output_dir=directory)
            self.assertEqual(len(backend.calls), 1)


class PlanningHTTPTest(unittest.TestCase):
    def test_deepseek_api_backend_maps_openai_completion_to_raw_contract(self):
        raw = json.dumps(valid_plan())
        body = json.dumps({
            "id": "chatcmpl_fixture", "model": "deepseek-chat",
            "choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }).encode()
        class Response:
            closed = False
            def iter_content(self, chunk_size):
                yield body[:17]
                yield body[17:]
            def raise_for_status(self):
                pass
            def close(self):
                self.closed = True
        response = Response()
        class Session:
            def __init__(self):
                self.calls = []
            def post(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return response
        session = Session()
        backend = DeepSeekAPIPlanningBackend(
            api_key="sk-fixture", session=session, endpoint="https://api.deepseek.com/chat/completions",
        )
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory)
            completion = backend.generate(
                [{"role": "system", "content": "prompt"}], "REQ-1", artifact,
                {"max_new_tokens": 128},
            )
            self.assertEqual(completion.raw_text, raw)
            self.assertEqual(completion.answer(), raw)
            self.assertEqual(completion.model_id, "deepseek-chat")
            self.assertEqual(completion.finish_reason, "stop")
            self.assertEqual((artifact / "response.body").read_bytes(), body)
        self.assertEqual(session.calls[0][1]["headers"]["Authorization"], "Bearer sk-fixture")
        self.assertEqual(session.calls[0][1]["json"]["response_format"], {"type": "json_object"})
        self.assertEqual(session.calls[0][1]["json"]["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", session.calls[0][1]["json"])
        self.assertTrue(response.closed)

    def test_deepseek_api_backend_requires_key_without_making_request(self):
        class Session:
            def post(self, *args, **kwargs):
                raise AssertionError("request must not be sent")
        backend = DeepSeekAPIPlanningBackend(api_key="", session=Session())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(Exception, "API key is missing"):
                backend.generate([], "REQ-1", Path(directory), {"max_new_tokens": 32})

    def test_deepseek_api_backend_reads_key_from_file(self):
        class Session:
            def post(self, *args, **kwargs):
                raise AssertionError("request must not be sent in this file-loading test")
        with tempfile.TemporaryDirectory() as directory:
            key_path = Path(directory) / "deepseek.key"
            key_path.write_text("  sk-file-fixture\n", encoding="utf-8")
            backend = DeepSeekAPIPlanningBackend(api_key_file=key_path, session=Session())
            self.assertEqual(backend.api_key, "sk-file-fixture")

    def test_raw_http_success_preserves_body_text_and_model_identity(self):
        raw = json.dumps(valid_plan()) + '\n'
        envelope = {
            "service_contract": "planning_raw_v1", "raw_text": raw,
            "answer_span": [0, len(raw)], "answer_text": raw,
            "normalization_applied": False, "fallback_used": False,
            "model_id": "deepseek-fixture", "model_version": "revision-fixture",
            "finish_reason": "stop",
        }
        body = json.dumps(envelope).encode()
        class Response:
            closed = False
            def iter_content(self, chunk_size):
                yield body[:20]
                yield body[20:]
            def raise_for_status(self):
                pass
            def close(self):
                self.closed = True
        response = Response()
        class Session:
            def post(self, *args, **kwargs):
                return response
        with tempfile.TemporaryDirectory() as directory:
            result = PlanningAgent(HttpPlanningBackend("http://fixture/planning", session=Session())).plan(planning_input(), case_id="case", output_dir=directory)
            self.assertEqual(result.status, "ready_for_retrieval")
            attempt = Path(result.attempts[0]['artifact_dir'])
            self.assertEqual((attempt / 'response.body').read_bytes(), body)
            self.assertEqual((attempt / 'model_output.txt').read_bytes(), raw.encode())
            self.assertEqual(json.loads((attempt / 'metadata.json').read_text())['model_version'], 'revision-fixture')
            self.assertTrue(response.closed)

    def test_network_timeout_uses_two_attempts_not_a_storage_failure(self):
        class Session:
            calls = 0
            def post(self, *args, **kwargs):
                self.calls += 1
                raise requests.Timeout('local service timed out')
        session = Session()
        with tempfile.TemporaryDirectory() as directory:
            result = PlanningAgent(HttpPlanningBackend('http://fixture/planning', session=session)).plan(planning_input(), case_id='case', output_dir=directory)
            self.assertEqual(session.calls, 2)
            self.assertEqual(result.status, 'failed')
            self.assertTrue(all(row['status'] == 'parse_or_backend_failed' for row in result.attempts))

    def test_partial_body_and_timeout_are_saved_or_reported_without_fake_output(self):
        class Response:
            def iter_content(self, chunk_size):
                yield b'{"raw_text":"partial'
                raise requests.ConnectionError("connection closed")
        class Session:
            def post(self, *args, **kwargs):
                return Response()
        with tempfile.TemporaryDirectory() as directory:
            result = PlanningAgent(HttpPlanningBackend("http://fixture/planning", session=Session()), max_attempts=1).plan(planning_input(), case_id="case", output_dir=directory)
            attempt = Path(result.attempts[0]["artifact_dir"])
            self.assertEqual((attempt / "response.body").read_bytes(), b'{"raw_text":"partial')
            self.assertEqual(result.status, "failed")
            self.assertFalse((attempt / "model_output.txt").exists())

    def test_old_chief_protocol_is_never_accepted_as_raw_planning(self):
        class Response:
            def iter_content(self, chunk_size):
                yield json.dumps({"raw_generated_text": json.dumps(valid_plan()), "review_source": "fallback_rule_based"}).encode()
            def raise_for_status(self):
                pass
        class Session:
            def post(self, *args, **kwargs):
                return Response()
        with tempfile.TemporaryDirectory() as directory:
            result = PlanningAgent(HttpPlanningBackend("http://fixture/predict", session=Session()), max_attempts=1).plan(planning_input(), case_id="case", output_dir=directory)
            self.assertEqual(result.status, "failed")
            self.assertIn("raw-only", result.validation["errors"][0])


class PlanningGenerationTest(unittest.TestCase):
    class Encoded(dict):
        def to(self, device):
            return self
    class Tokenizer:
        eos_token_id = 2
        def apply_chat_template(self, messages, **kwargs):
            return 'UNCHANGED PROMPT\n<think>\n'
        def __call__(self, prompt, **kwargs):
            if kwargs.get("truncation") is not False:
                raise AssertionError("Prompt must not be silently truncated")
            tensor = type('Tokens', (), {'shape': (1, 3)})()
            return PlanningGenerationTest.Encoded(input_ids=tensor)
    class Streamer:
        def __init__(self, tokenizer, **kwargs):
            assert kwargs['skip_prompt']
            self.queue = Queue()
        def emit(self, chunk):
            self.queue.put(chunk)
        def end(self):
            self.queue.put(None)
        def __iter__(self):
            while True:
                value = self.queue.get()
                if value is None:
                    return
                yield value

    def test_local_service_keeps_raw_before_answer_separation(self):
        class Model:
            device = 'cpu'
            def generate(self, **kwargs):
                kwargs['streamer'].emit('reasoning  </think>\n')
                kwargs['streamer'].emit('  {"unmodified": true}\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'request'
            result = generate_planning_raw(self.Tokenizer(), Model(), [], 10, 100, root, self.Streamer)
            raw = 'reasoning  </think>\n  {"unmodified": true}\n'
            self.assertEqual((root / 'model_output.txt').read_bytes(), raw.encode())
            self.assertEqual(result['raw_text'], raw)
            self.assertEqual(result['answer_text'], '\n  {"unmodified": true}\n')
            self.assertFalse(result['normalization_applied'])
            self.assertFalse(result['fallback_used'])

    def test_generation_error_preserves_partial_text(self):
        class Model:
            device = 'cpu'
            def generate(self, **kwargs):
                kwargs['streamer'].emit('partial model output')
                raise RuntimeError('generation interrupted')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'request'
            result = generate_planning_raw(self.Tokenizer(), Model(), [], 10, 100, root, self.Streamer)
            self.assertEqual((root / 'model_output.txt').read_text(), 'partial model output')
            self.assertEqual(result['generation_error'], 'generation interrupted')

    def test_missing_reasoning_boundary_is_not_heuristically_repaired(self):
        self.assertEqual(explicit_answer_span('<think>unfinished', 'prompt')[0], None)
        raw = '```json\n{}\n```'
        span, _ = explicit_answer_span(raw, 'prompt')
        self.assertEqual(raw[span[0]:span[1]], raw)


class Stage2RuntimeIntegrationTest(unittest.TestCase):
    def run_flow(self, root, stage2, selector=None, max_actions=2, reviewer=None):
        from agentflow.fixtures import RasterFixtureCropper
        manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
        reviewer = reviewer or ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}]})
        runtime = AgentFlowV2Orchestrator(
            planner=stage2, stage3_selector=selector, reviewer_backend=reviewer,
            cropper=RasterFixtureCropper(), max_actions=max_actions,
        )
        # Exercise the explicit selector boundary; production now supplies a
        # CompiledTaskSelector by default and requires real focal ranking.
        runtime.stage3.selector = selector
        if selector is not None:
            from agentflow.fixtures import install_mock_focal_retrieval
            install_mock_focal_retrieval(runtime)
        with patch.object(LegacyPlanningAgent, 'plan', side_effect=AssertionError('No rule fallback')):
            result = runtime.run('case_001', manifest, dsmil_result=_available_seed(),
                                 slide_dimensions=(4096, 4096), output_dir=root / 'run')
        return result, runtime, reviewer

    def test_valid_stage2_plan_is_saved_without_implicit_rule_based_stage3(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = ScriptedPlanningBackend()
            result, runtime, reviewer = self.run_flow(Path(directory), PlanningAgent(backend))
            self.assertEqual(result.plans[-1].priority_trace['reason'], 'stage3_selector_not_configured')
            self.assertEqual(runtime.last_stage2_result.status, 'ready_for_retrieval')
            self.assertEqual(len(reviewer.requests), 0)
            data = json.loads(backend.calls[0][1]['content'])
            self.assertFalse(data['observed_evidence'])
            self.assertFalse(data['verified_observations'])
            self.assertEqual(data['previous_plans'], [])
            self.assertEqual(result.chief_decision.status, 'uncertain')

    def test_direct_stage2_parse_failure_stops_without_separate_screening(self):
        with tempfile.TemporaryDirectory() as directory:
            result, runtime, reviewer = self.run_flow(Path(directory), PlanningAgent(ScriptedPlanningBackend(['bad', 'bad'])))
            self.assertEqual(result.plans[-1].termination_status, 'failure_stop')
            self.assertIsNone(result.chief_decision.dysplasia_assessment)
            self.assertEqual(len(reviewer.requests), 0)

    def test_stage3_cannot_rewrite_the_original_planning_result(self):
        class MutatingSelector:
            def select(self, result, **context):
                result.parsed_plan['morphology_clues'][0]['priority'] = 'P3'
                return PlanDecision('STOP', context['snapshot'].snapshot_id, 'stop', (), None, None, True,
                                    'no_useful_action', input_state_id=context['agent_state'].state_id, termination_status='unresolved_stop')
        with tempfile.TemporaryDirectory() as directory:
            result, runtime, _ = self.run_flow(Path(directory), PlanningAgent(ScriptedPlanningBackend()), MutatingSelector())
            self.assertEqual(result.plans[-1].termination_status, 'failure_stop')
            self.assertIn('modified', result.plans[-1].priority_trace['planner_error'])
            self.assertEqual(runtime.last_stage2_result.parsed_plan['morphology_clues'][0]['priority'], 'P1')

    def test_budget_stop_does_not_call_the_llm(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = ScriptedPlanningBackend()
            result, runtime, _ = self.run_flow(Path(directory), PlanningAgent(backend), max_actions=0)
            self.assertEqual(backend.calls, [])
            self.assertEqual(result.plans[-1].termination_status, 'budget_stop')

    def test_stage3_action_history_and_observations_remain_separate_next_round(self):
        class Selector:
            calls = 0
            def select(self, result, **context):
                self.calls += 1
                state, snapshot = context['agent_state'], context['snapshot']
                if self.calls > 1:
                    return PlanDecision('SELECT_STOP', snapshot.snapshot_id, 'stop', (), None, None, True,
                                        'no_useful_action', input_state_id=state.state_id, termination_status='unresolved_stop')
                roi = next(roi for roi in context['roi_candidates'] if roi.scale == 5)
                action = ReviewerAction('CLUE_ACTION', 'Q_CLUE_C01', 'SerratedArchitectureReviewer', 'ssl_hp_discrimination', roi.roi_id, 5,
                                        ('basal_crypt_dilation',), 'Observe selected clue', 1, {})
                return PlanDecision('SELECT_CLUE', snapshot.snapshot_id, 'invoke_reviewer', (), None, action, False, None,
                                    input_state_id=state.state_id, priority_trace={'stage2_clue_id': 'C01'})
        with tempfile.TemporaryDirectory() as directory:
            backend = ScriptedPlanningBackend()
            reviewer = ScriptedReviewerBackend({'Q_MANDATORY_DYSPLASIA': [{'default': 'uncertain'}], 'Q_CLUE_C01': [{'clue:C01': 'present'}]})
            result, runtime, _ = self.run_flow(Path(directory), PlanningAgent(backend), Selector(), max_actions=3, reviewer=reviewer)
            self.assertEqual(len(backend.calls), 2)
            second = json.loads(backend.calls[1][1]['content'])
            previous = [row for row in second['previous_plans'] if row['clue_id'] == 'C01']
            self.assertEqual(previous[0]['feature_name'], 'basal crypt dilation')
            self.assertEqual(previous[0]['execution_status'], 'observed')
            self.assertTrue(any(row['feature'] == 'clue:C01' and row['status'] == 'present' and row['review_status'] == 'accepted' for row in second['observed_evidence']))


if __name__ == '__main__':
    unittest.main()
