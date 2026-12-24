"""Offline case fixture shared by stage boundary tests."""
from dataclasses import replace
from adenoma_agent.agentflow.runtime.orchestrator import AgentFlowV2Orchestrator
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import VirtualROICropper
from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
from test_agentflow_v2_runtime import _available_seed, _legacy_available_seed, _manifest_row, _write_jsonl


def stage_case(root, origin='llm_plan', backend=None):
    runtime = AgentFlowV2Orchestrator(cropper=VirtualROICropper(), reviewer_backend=backend, workflow_mode="separate_dysplasia_pipeline")
    manifest = _write_jsonl(root / 'manifest.jsonl', [_manifest_row()])
    candidates = runtime.roi_builder.build(manifest, slide_dimensions=(4096, 4096), case_id='case_001')
    ledger = EvidenceLedger('case_001')
    # Legacy feature-boundary tests deliberately exercise the frozen static kernel.
    # Direct workflow coverage uses test_direct_11class.py and never this fixture.
    seed = _legacy_available_seed()
    state = runtime.evidence_engine.initialize_state(
        'case_001', hypothesis_seed_scores=seed['morphology_probabilities'],
        hypothesis_seeds=seed['top3_morphology_hypotheses'], hypothesis_seed_status='available')
    state = replace(state, ledger_snapshot_id=ledger.snapshot().snapshot_id)
    plan = runtime.planner.plan(ledger.snapshot(), candidates, agent_state=state, max_actions=8)
    retrieval = runtime.stage3.run(plan, case_id=state.case_id, round_id=0, candidates=candidates, origin=origin)
    return runtime, state, ledger, plan, candidates, retrieval


class RasterFixtureCropper:
    """Synthetic raster files for tests that exercise actual-image contracts."""
    synthetic_stub = False

    def crop(self, roi, output_dir):
        import hashlib
        import tempfile
        from pathlib import Path
        from PIL import Image
        from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import CropArtifact
        if output_dir is None:
            if not hasattr(self, '_directory'):
                self._directory = tempfile.TemporaryDirectory()
            output_dir = self._directory.name
        directory = Path(output_dir); directory.mkdir(parents=True, exist_ok=True)
        path = directory / (hashlib.sha256(roi.roi_id.encode()).hexdigest() + '.png')
        Image.new('RGB', (256,256), (165,85,140)).save(path)
        return CropArtifact(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), (256,256), roi.mpp, 'image_content')


def install_mock_focal_retrieval(runtime):
    """Explicit offline ranker and mask-QC fixture for control-flow tests."""
    from dataclasses import replace
    from types import SimpleNamespace
    runtime.stage3.conch_client = SimpleNamespace(model_version='MOCK_ONLY', rank_focal_presence=
        lambda rows, **kwargs: tuple(dict(roi_id=r['roi_id'], conch_similarity=.5) for r in rows))
    augment = runtime.stage3._augment_image_qc
    runtime.stage3._augment_image_qc = lambda rows: augment(tuple(replace(r,
        metadata=dict(r.metadata, roi_qc_status='pass')) for r in rows))
