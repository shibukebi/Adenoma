import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from adenoma_agent.agentflow.contracts import EvidenceRecord, ROICandidate
from adenoma_agent.agentflow.orchestrator_v2 import (
    AgentFlowV2Orchestrator,
    VirtualROICropper,
    WSIROICropperV2,
)
from adenoma_agent.agentflow.dsmil import normalized_entropy
from adenoma_agent.agentflow.reviewer import ScriptedReviewerBackend
from adenoma_agent.agentflow.roi_candidates import ManifestROICandidateBuilder


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def _manifest_row():
    return {
        "slide_id": "slide_001",
        "patch_id": "patch_001",
        "level0_bbox": [0, 0, 2048, 2048],
        "clipped_level0_bbox": [0, 0, 2048, 2048],
        "target_magnification": "5x",
        "mucosa_coverage": 0.90,
        "mean_uncertainty": 0.20,
        "status": "retained",
        "physical_provenance": {
            "base_magnification": 40.0,
            "base_magnification_source": "fixture",
            "mpp_x": 0.25,
            "mpp_y": 0.25,
            "mpp_source": "fixture",
            "requested_magnification": 5.0,
            "fov_microns": [512.0, 512.0],
            "output_pixel_dimensions": [256, 256],
        },
    }


def _available_seed():
    probabilities = {
        "H_SSL": 0.38,
        "H_HP": 0.42,
        "H_TSA": 0.08,
        "H_USA": 0.04,
        "H_TA": 0.04,
        "H_TVA": 0.02,
        "H_INFLAMMATORY": 0.02,
    }
    top3 = [
        {
            "seed_id": "DSMIL_case_001_H_HP",
            "source_model": "external-dsmil",
            "model_version": "fixture-v2",
            "hypothesis_id": "H_HP",
            "score": 0.42,
            "rank": 1,
            "dysplasia_candidate_score": 0.0,
            "evidence_ref": "prediction://case_001",
            "calibration_status": "uncalibrated",
        },
        {
            "seed_id": "DSMIL_case_001_H_SSL",
            "source_model": "external-dsmil",
            "model_version": "fixture-v2",
            "hypothesis_id": "H_SSL",
            "score": 0.38,
            "rank": 2,
            "dysplasia_candidate_score": 0.12,
            "evidence_ref": "prediction://case_001",
            "calibration_status": "uncalibrated",
        },
        {
            "seed_id": "DSMIL_case_001_H_TSA",
            "source_model": "external-dsmil",
            "model_version": "fixture-v2",
            "hypothesis_id": "H_TSA",
            "score": 0.08,
            "rank": 3,
            "dysplasia_candidate_score": 0.0,
            "evidence_ref": "prediction://case_001",
            "calibration_status": "uncalibrated",
        },
    ]
    return {
        "status": "available",
        "case_id": "case_001",
        "dsmil_prediction": {
            "SSL": 0.26,
            "SSLD": 0.12,
            "HP": 0.42,
            "TSA": 0.08,
            "TSAD": 0.0,
            "Unclassified serrated adenoma": 0.04,
            "Tubular adenoma": 0.04,
            "TAD": 0.0,
            "Tubulovillous adenoma": 0.02,
            "TVAD": 0.0,
            "Inflammatory": 0.02,
        },
        "morphology_probabilities": probabilities,
        "top3_morphology_hypotheses": top3,
        "dysplasia_candidate_scores": {
            "H_SSL": 0.12,
            "H_HP": 0.0,
            "H_TSA": 0.0,
            "H_USA": 0.0,
            "H_TA": 0.0,
            "H_TVA": 0.0,
            "H_INFLAMMATORY": 0.0,
        },
        "normalized_entropy": normalized_entropy(probabilities),
        "checkpoint": {
            "id": "fixture-checkpoint",
            "sha256": "c" * 64,
            "model_version": "fixture-v2",
        },
        "provenance": {
            "source_model": "external-dsmil",
            "model_version": "fixture-v2",
            "manifest_sha256": "a" * 64,
            "uni_feature_cache_sha256": "b" * 64,
        },
        "calibration_status": "uncalibrated",
    }


def _unavailable_seed():
    return {
        "status": "model_unavailable",
        "case_id": "case_001",
        "morphology_probabilities": {},
        "top3_morphology_hypotheses": [],
        "dysplasia_candidate_scores": {},
        "normalized_entropy": None,
        "provenance": {
            "reason": "prediction JSONL, checkpoint, and plugin are not configured"
        },
        "calibration_status": "unavailable",
        "unavailable_reason": "no_dsmil_prediction_or_plugin_configured",
    }


class AgentFlowV2RuntimeTest(unittest.TestCase):
    def test_runtime_sources_do_not_import_v1_architecture_or_spatial_modules(self):
        for relative_path in (
            "src/adenoma_agent/agentflow/orchestrator_v2.py",
            "scripts/run_agentflow_v2.py",
        ):
            source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
            self.assertNotIn("agentflow.architecture_runtime", source)
            self.assertNotIn("agentflow.spatial import", source)
            self.assertNotIn("agentflow.orchestrator import", source)

        config = yaml.safe_load(
            (REPO_ROOT / "configs/agentflow/runtime_v2.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertNotIn("architecture", config)
        self.assertNotIn("spatial_evidence", config)
        self.assertTrue(config["disabled_in_v2"]["mucosal_architecture_classifier"])
        self.assertTrue(config["disabled_in_v2"]["spatial_evidence_evaluator"])

        environment = dict(os.environ)
        python_path = str(REPO_ROOT / "src")
        if environment.get("PYTHONPATH"):
            python_path = python_path + os.pathsep + environment["PYTHONPATH"]
        environment["PYTHONPATH"] = python_path
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json, sys; import adenoma_agent.agentflow; "
                    "print(json.dumps(sorted(sys.modules)))"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=environment,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        imported_modules = set(json.loads(completed.stdout))
        self.assertNotIn(
            "adenoma_agent.agentflow.architecture_runtime",
            imported_modules,
        )
        self.assertNotIn("adenoma_agent.agentflow.spatial", imported_modules)
        self.assertNotIn("adenoma_agent.agentflow.orchestrator", imported_modules)

    def test_default_chief_requires_reviewer_evidence_and_disables_management(self):
        orchestrator = AgentFlowV2Orchestrator()
        self.assertTrue(orchestrator.chief_agent.require_reviewer_evidence)
        self.assertFalse(orchestrator.chief_agent.enable_management_recommendation)

    def test_dsmil_probability_ids_and_disabled_initial_evidence_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = _write_jsonl(
                Path(tmpdir) / "five_x_patch_manifest.jsonl",
                [_manifest_row()],
            )
            invalid_seed = _available_seed()
            invalid_seed["morphology_probabilities"] = dict(
                invalid_seed["morphology_probabilities"]
            )
            invalid_seed["morphology_probabilities"]["H_UNKNOWN"] = invalid_seed[
                "morphology_probabilities"
            ].pop("H_INFLAMMATORY")
            with self.assertRaisesRegex(ValueError, "exactly match"):
                AgentFlowV2Orchestrator(max_actions=0).run(
                    case_id="case_001",
                    five_x_manifest_path=manifest,
                    dsmil_result=invalid_seed,
                )

            missing_case = _available_seed()
            missing_case.pop("case_id")
            with self.assertRaisesRegex(ValueError, "case_id does not match"):
                AgentFlowV2Orchestrator(max_actions=0).run(
                    case_id="case_001",
                    five_x_manifest_path=manifest,
                    dsmil_result=missing_case,
                )

            with self.assertRaisesRegex(ValueError, "disabled Architecture/Spatial"):
                AgentFlowV2Orchestrator(max_actions=0).run(
                    case_id="case_001",
                    five_x_manifest_path=manifest,
                    dsmil_result=_unavailable_seed(),
                    initial_evidence=(
                        {
                            "evidence_type": "spatial_derived_evidence",
                        },
                    ),
                )

            with self.assertRaisesRegex(ValueError, "only Mucosa"):
                AgentFlowV2Orchestrator(max_actions=0).run(
                    case_id="case_001",
                    five_x_manifest_path=manifest,
                    dsmil_result=_unavailable_seed(),
                    initial_evidence=(
                        {
                            "evidence_type": "reviewer_evidence",
                        },
                    ),
                )

    def test_seed_ranking_and_morphology_do_not_bypass_mandatory_review(self):
        reviewer = ScriptedReviewerBackend(
            {
                "Q_SSL_HP_CRYPT_BASE": [
                    {
                        "serration_to_crypt_base": "present",
                        "basal_crypt_dilation": "present",
                        "surface_limited_serration": "absent",
                        "straight_crypt_bases": "absent",
                    }
                ],
                "Q_MANDATORY_DYSPLASIA": [
                    {
                        "dysplastic_epithelial_morphology": "absent",
                        "low_grade_dysplastic_morphology": "absent",
                        "high_grade_focus": "absent",
                        "reactive_regenerative_change": "absent",
                    }
                ],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest = _write_jsonl(root / "five_x_patch_manifest.jsonl", [_manifest_row()])
            output = root / "run"
            result = AgentFlowV2Orchestrator(
                roi_builder=ManifestROICandidateBuilder(),
                reviewer_backend=reviewer,
                cropper=VirtualROICropper(),
                max_actions=2,
            ).run(
                case_id="case_001",
                five_x_manifest_path=manifest,
                initial_evidence=(
                    EvidenceRecord(
                        evidence_id="TISSUE_CONTEXT_001",
                        case_id="case_001",
                        evidence_type="tissue_context_evidence",
                        feature="normal_epi_context",
                        status="measurement",
                        confidence=0.9,
                        source="uni_prismnet",
                        source_version="mucosa-v1",
                        value=0.8,
                        quality=0.9,
                        feature_evaluability="adequate",
                        scale=20.0,
                        level0_bbox=(0, 0, 512, 512),
                    ),
                ),
                dsmil_result=_available_seed(),
                slide_dimensions=(4096, 4096),
                output_dir=output,
            )

            self.assertEqual(
                [
                    plan.selected_question.question_id
                    if plan.selected_question and not plan.stop
                    else None
                    for plan in result.plans
                ],
                ["Q_SSL_HP_CRYPT_BASE", None],
            )
            self.assertEqual(
                result.plans[0].priority_trace["reason"],
                "dsmil_seeded_discriminator",
            )
            self.assertEqual(
                result.plans[0].ranked_hypotheses[0].hypothesis_id,
                "H_HP",
            )
            self.assertEqual(
                result.plans[1].ranked_hypotheses[0].hypothesis_id,
                "H_SSL",
            )
            self.assertEqual(result.chief_decision.status, "uncertain")
            self.assertIsNone(result.chief_decision.final_label)
            self.assertEqual(reviewer.requests[0].question_id, "Q_MANDATORY_DYSPLASIA")
            self.assertEqual(result.chief_decision.dysplasia_assessment["assessment_status"], "resolved")
            self.assertIsNone(result.chief_decision.management_recommendation)
            self.assertNotEqual(
                result.chief_decision.morphology_hypothesis_id,
                _available_seed()["top3_morphology_hypotheses"][0]["hypothesis_id"],
            )

            result_payload = result.to_dict()
            self.assertEqual(
                set(result_payload),
                {
                    "case_id",
                    "final_snapshot_id",
                    "plans",
                    "chief_decision",
                    "dsmil_hypothesis_seed",
                    "roi_candidates",
                    "ledger_path",
                    "final_state_id",
                    "state_path",
                    "trace_path",
                },
            )
            self.assertEqual(result_payload["dsmil_hypothesis_seed"]["status"], "available")
            self.assertFalse((output / "architecture").exists())
            self.assertFalse((output / "spatial").exists())
            self.assertTrue((output / "dsmil" / "hypothesis_seed.json").is_file())
            self.assertTrue((output / "roi" / "roi_candidates.jsonl").is_file())
            self.assertFalse((output / "chief" / "guideline_retrieval.json").exists())

            ledger_lines = (output / "ledger" / "evidence.jsonl").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("DSMIL", ledger_lines)
            self.assertNotIn("dsmil", ledger_lines.lower())
            self.assertIn("reviewer_evidence", ledger_lines)

            request_lines = (output / "reviewers" / "requests.jsonl").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("morphology_probabilities", request_lines)
            self.assertNotIn("DSMIL_case_001", request_lines)

            state_payload = json.loads(
                (output / "state" / "latest.json").read_text(encoding="utf-8")
            )["state"]
            self.assertEqual(state_payload["schema_version"], "agent_state_v3")
            self.assertEqual(state_payload["hypothesis_seed_status"], "available")
            self.assertEqual(len(state_payload["hypotheses"]), 7)
            self.assertEqual(len(state_payload["hypothesis_seeds"]), 3)

            events = [
                json.loads(line)
                for line in (output / "trace" / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(events[0]["actor"], "DSMILHypothesisAdapter")
            self.assertFalse(events[0]["seed_is_evidence_effect"])
            self.assertIn("TISSUE_CONTEXT_001", events[0]["evidence_ids"])
            self.assertTrue(
                any(event.get("belief_update_id") for event in events),
                events,
            )
            task_path = output / "assessments" / "dysplasia" / "latest.json"
            self.assertEqual(json.loads(task_path.read_text())["workflow_status"], "completed")
            chief_trace = json.loads(
                (output / "chief" / "decision_trace.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(chief_trace["dsmil_top1_is_not_final_label"])
            self.assertTrue(chief_trace["reviewer_ledger_record_ids"])
            self.assertFalse(chief_trace["management_recommendation_generated"])

    def test_missing_dsmil_is_explicit_and_does_not_fabricate_evidence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest = _write_jsonl(root / "five_x_patch_manifest.jsonl", [_manifest_row()])
            output = root / "run"
            result = AgentFlowV2Orchestrator(
                roi_builder=ManifestROICandidateBuilder(), max_actions=2,
            ).run(
                case_id="slide_001", five_x_manifest_path=manifest,
                slide_dimensions=(4096, 4096), output_dir=output,
            )
            failure = json.loads((output / "initialization_result.json").read_text())
            self.assertEqual(failure["status"], "failed")
            self.assertIsNone(failure["state"])
            self.assertEqual(failure["top3_morphology_hypotheses"], [])
            self.assertTrue((output / "state" / "latest.json").exists())
            self.assertFalse((output / "ledger" / "evidence.jsonl").exists())
            self.assertEqual(result.chief_decision.status, "uncertain")
            self.assertEqual(result.chief_decision.dysplasia_assessment["workflow_status"], "blocked")

    def test_replay_rejects_changed_seed_and_manifest_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest = _write_jsonl(root / "five_x_patch_manifest.jsonl", [_manifest_row()])
            output = root / "run"
            AgentFlowV2Orchestrator(max_actions=0).run(
                case_id="case_001",
                five_x_manifest_path=manifest,
                dsmil_result=_available_seed(),
                slide_dimensions=(4096, 4096),
                output_dir=output,
            )

            changed_status = _unavailable_seed()
            with self.assertRaisesRegex(ValueError, "status does not match"):
                AgentFlowV2Orchestrator(max_actions=0).run(
                    case_id="case_001",
                    five_x_manifest_path=manifest,
                    dsmil_result=changed_status,
                    slide_dimensions=(4096, 4096),
                    output_dir=output,
                )

            changed_provenance = _available_seed()
            changed_provenance["provenance"] = dict(changed_provenance["provenance"])
            changed_provenance["provenance"]["manifest_sha256"] = "c" * 64
            with self.assertRaisesRegex(ValueError, "provenance field manifest_sha256"):
                AgentFlowV2Orchestrator(max_actions=0).run(
                    case_id="case_001",
                    five_x_manifest_path=manifest,
                    dsmil_result=changed_provenance,
                    slide_dimensions=(4096, 4096),
                    output_dir=output,
                )

    def test_v2_wsi_cropper_materializes_roi_and_closes_reader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            slide = root / "slide.png"
            Image.new("RGB", (64, 64), (180, 90, 140)).save(slide)
            roi = ROICandidate(
                roi_id="ROI_5X_fixture",
                slide_id="slide_001",
                level0_bbox=(0, 0, 64, 64),
                scale=5.0,
                roi_semantics="manifest_morphology_review_field",
                candidate_features=("reviewable_mucosa",),
                allowed_reviewers=("QualityMucosaReviewer",),
                suitability=1.0,
                spatial_coverage=1.0,
                estimated_cost=0.25,
            )
            with WSIROICropperV2(
                slide,
                "case_001",
                base_magnification=40.0,
            ) as cropper:
                self.assertEqual(cropper.slide_dimensions, (64, 64))
                artifact = cropper.crop(roi, root / "crops")
                self.assertTrue(Path(artifact.image_ref).is_file())
                self.assertEqual(artifact.pixel_dimensions, (8, 8))
                self.assertEqual(len(artifact.image_sha256), 64)
                self.assertEqual(len(cropper.crop_events), 1)
                self.assertTrue(
                    Path(cropper.crop_events[0]["provenance_ref"]).is_file()
                )


if __name__ == "__main__":
    unittest.main()

# Current runtime fixtures use the independent eleven-class contract.
_legacy_available_seed = _available_seed

def _available_seed():
    from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import (
        direct_11class_probabilities, deterministic_top3, normalized_entropy)
    value = _legacy_available_seed()
    scores = direct_11class_probabilities(value['dsmil_prediction'])
    exemplar = value['top3_morphology_hypotheses'][0]
    value['morphology_probabilities'] = scores
    value.pop('dysplasia_candidate_scores', None)
    value['normalized_entropy'] = normalized_entropy(scores)
    value['top3_morphology_hypotheses'] = [
        dict(seed_id='fixture_'+hid, source_model=exemplar['source_model'],
             model_version=exemplar['model_version'], hypothesis_id=hid,
             score=score, rank=rank, evidence_ref=exemplar['evidence_ref'],
             calibration_status='uncalibrated')
        for rank, (hid, score) in enumerate(deterministic_top3(scores), 1)]
    return value
