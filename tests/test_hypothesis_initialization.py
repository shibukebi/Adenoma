"""Initialization contracts and real checkpoint input parity (fixtures have no real ROI identity)."""
import copy
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from adenoma_agent.agentflow.dsmil import (
    DSMILHypothesisAdapter, DSMILValidationError, collapse_11class_probabilities, normalized_entropy,
)
from adenoma_agent.agentflow.hypothesis_initializer import HypothesisInitializer
from test_agentflow_v2_runtime import _available_seed, _unavailable_seed, _manifest_row
from adenoma_agent.agentflow.orchestrator_v2 import AgentFlowV2Orchestrator
from test_agentflow_v2_dsmil import _write_json, _write_jsonl, _sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/agentflow/dsmil_pretrained_10x_fold0.json'
spec = importlib.util.spec_from_file_location('initialization_cli', ROOT / 'scripts/run_hypothesis_initialization.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def cache_fixture(root, case_id, features):
    """Artificial patch identities solely for input-contract testing, not real ROI coordinates."""
    manifest = root / 'fixture_manifest.jsonl'
    cache = root / 'cache'
    cache.mkdir()
    _write_jsonl(manifest, [dict(case_id=case_id, patch_id=f'fixture_{i}',
                               level0_bbox=[i * 2048, 0, (i + 1) * 2048, 2048],
                               target_magnification='10x', mucosa_coverage=0.8)
                            for i in range(len(features))])
    np.save(cache / 'features.npy', features.numpy())
    _write_jsonl(cache / 'index.jsonl', [dict(case_id=case_id, patch_id=f'fixture_{i}',
                                            feature_row=i, manifest_sha256=_sha256(manifest))
                                         for i in range(len(features))])
    _write_json(cache / 'metadata.json', dict(
        schema_version='uni_feature_cache_v1', case_id=case_id, item_count=len(features),
        feature_dim=1024, manifest_sha256=_sha256(manifest),
        features_sha256=_sha256(cache / 'features.npy'), index_sha256=_sha256(cache / 'index.jsonl'),
        labels_in_cache=False))
    return manifest, cache


class InitializationTests(unittest.TestCase):
    def test_success_has_seven_uncertain_hypotheses_and_no_evidence(self):
        result = HypothesisInitializer().initialize('case_001', _available_seed())
        self.assertEqual(result.status, 'initialized', result.failure_reason)
        state = result.state
        self.assertEqual(len(state.hypotheses), 7)
        self.assertEqual([s['hypothesis_id'] for s in state.hypothesis_seeds], ['H_HP', 'H_SSL', 'H_TSA'])
        self.assertTrue(all(h.evidence_score == 0 and h.status == 'uncertain' for h in state.hypotheses))
        self.assertFalse(state.evidence_history or state.observation_history or state.belief_history)
        self.assertEqual(state.hypothesis('H_SSL').ranking_score, 0.38)
        self.assertEqual(result.mil_result['dysplasia_candidate_scores']['H_SSL'], 0.12)
        self.assertEqual(len(result.mil_result['dsmil_prediction']), 11)
        self.assertEqual(state.diagnostic_scope_status, 'incomplete')

    def test_invalid_or_missing_mil_never_produces_state(self):
        invalid = []
        row = _available_seed(); row['case_id'] = 'other'; invalid.append(row)
        row = _available_seed(); row['dsmil_prediction']['SSL'] = float('nan'); invalid.append(row)
        row = _available_seed(); row['dsmil_prediction']['SSL'] -= 0.01; row['dsmil_prediction']['HP'] += 0.01; invalid.append(row)
        row = _available_seed(); row['dsmil_prediction']['SSL'] -= 0.01; row['dsmil_prediction']['SSLD'] += 0.01; invalid.append(row)
        for row in invalid + [_unavailable_seed(), {}, None]:
            with self.subTest(row=row):
                result = HypothesisInitializer().initialize('case_001', row).to_dict()
                self.assertEqual(result['status'], 'failed')
                self.assertIsNone(result['state'])
                self.assertEqual(result['top3_morphology_hypotheses'], [])
                self.assertTrue(result['failure_reason'])

    def test_ties_have_canonical_top3(self):
        row = copy.deepcopy(_available_seed())
        row['dsmil_prediction'] = dict.fromkeys(row['dsmil_prediction'], 0.0)
        for label in ['SSL', 'HP', 'TSA', 'Unclassified serrated adenoma',
                      'Tubular adenoma', 'Tubulovillous adenoma', 'Inflammatory']:
            row['dsmil_prediction'][label] = 1 / 7
        morphology, dysplasia = collapse_11class_probabilities(row['dsmil_prediction'])
        row.update(morphology_probabilities=morphology, dysplasia_candidate_scores=dysplasia,
                   normalized_entropy=normalized_entropy(morphology))
        for seed, hid in zip(row['top3_morphology_hypotheses'], ['H_TVA', 'H_HP', 'H_SSL']):
            seed.update(hypothesis_id=hid, score=1/7, dysplasia_candidate_score=0.0)
        result = HypothesisInitializer().initialize('case_001', row)
        self.assertEqual(result.status, 'initialized', result.failure_reason)
        self.assertEqual([s['hypothesis_id'] for s in result.state.hypothesis_seeds], ['H_SSL', 'H_HP', 'H_TSA'])
        # A producer's noncanonical tie order must also survive a full-agent resume.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'manifest.jsonl'
            _write_jsonl(manifest, [_manifest_row()])
            kwargs = dict(case_id='case_001', five_x_manifest_path=manifest,
                          dsmil_result=row, output_dir=root / 'run', slide_dimensions=(4096, 4096))
            AgentFlowV2Orchestrator(max_actions=0).run(**kwargs)
            before = json.loads((root / 'run/state/latest.json').read_text())['state']['hypothesis_seeds']
            AgentFlowV2Orchestrator(max_actions=0).run(**kwargs)
            after = json.loads((root / 'run/state/latest.json').read_text())['state']['hypothesis_seeds']
            self.assertEqual(before, after)

    def test_cli_failure_is_persisted_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ['--case-id', 'missing', '--uni-features', '/missing/features.pt',
                    '--output-dir', directory, '--dsmil-config', '/missing/config.json']
            self.assertEqual(cli.main(args), 1)
            path = Path(directory) / 'initialization_result.json'
            before = path.read_bytes()
            result = json.loads(before)
            self.assertEqual(result['status'], 'failed')
            self.assertIsNone(result['state'])
            self.assertFalse((Path(directory) / 'initial_agent_state.json').exists())
            self.assertEqual(cli.main(args), 2)
            self.assertEqual(path.read_bytes(), before)

    def test_pt_invalid_shapes_values_and_missing_checkpoint(self):
        adapter = DSMILHypothesisAdapter.from_json(CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.pt'
            missing = HypothesisInitializer().initialize('case', adapter.run_pt('case', path, feature_magnification='10x'))
            self.assertEqual(missing.status, 'failed')
            self.assertIn('uni_features_missing', missing.failure_reason)
            for features in [torch.empty(0, 1024), torch.zeros(3, 4), torch.zeros(1024),
                             torch.full((1, 1024), float('nan')), torch.full((1, 1024), float('inf'))]:
                torch.save(features, path)
                with self.assertRaises(DSMILValidationError):
                    adapter.run_pt('case', path, feature_magnification='10x')
            adapter.config['checkpoint_path'] = str(Path(directory) / 'missing.pt')
            result = HypothesisInitializer().initialize('case', adapter.run_pt('case', path, feature_magnification='10x'))
            self.assertEqual(result.status, 'failed')
            self.assertIn('checkpoint_missing', result.failure_reason)

    def test_real_bag_pt_cache_and_cli_agree(self):
        adapter = DSMILHypothesisAdapter.from_json(CONFIG)
        checkpoint = Path(adapter.config['checkpoint_path'])
        if not checkpoint.is_file():
            self.skipTest('Local pretrained assets unavailable')
        torch.set_num_threads(2)
        with (checkpoint.parent / 'predictions.csv').open() as handle:
            row = next(csv.DictReader(handle))
        case_id = row['slide_id']
        feature_path = Path('/mnt/zhengke_usb2/yuexin_data/adenoma_feature/UNI/joint_hp_yx/features/10x/pt_files') / f'{case_id}.pt'
        pt = adapter.run_pt(case_id, feature_path)
        features = torch.load(pt.provenance['resolved_feature_path'], map_location='cpu', weights_only=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, cache = cache_fixture(root, case_id, features)
            cached = adapter.run(case_id, manifest, uni_cache_dir=cache)
            first = HypothesisInitializer().initialize(case_id, pt)
            second = HypothesisInitializer().initialize(case_id, cached)
            self.assertEqual(first.status, 'initialized', first.failure_reason)
            self.assertEqual(second.status, 'initialized', second.failure_reason)
            self.assertEqual(pt.dsmil_prediction, cached.dsmil_prediction)
            self.assertEqual(first.state.hypotheses, second.state.hypotheses)
            self.assertEqual([s['hypothesis_id'] for s in first.state.hypothesis_seeds],
                             [s['hypothesis_id'] for s in second.state.hypothesis_seeds])
            # Full flow retains its 5x ROI grid, while MIL uses an independent 10x input.
            roi_manifest = root / 'five_x_roi_manifest.jsonl'
            roi_row = _manifest_row()
            roi_row.update(case_id=case_id, slide_id=case_id)
            _write_jsonl(roi_manifest, [roi_row])
            for mil_inputs in [dict(dsmil_features_path=feature_path),
                               dict(dsmil_manifest_path=manifest, uni_cache_dir=cache)]:
                flow = AgentFlowV2Orchestrator(dsmil_adapter=adapter, max_actions=0).run(
                    case_id=case_id, five_x_manifest_path=roi_manifest,
                    slide_dimensions=(4096, 4096), **mil_inputs)
                self.assertEqual(flow.dsmil_hypothesis_seed['dsmil_prediction'], pt.dsmil_prediction)
            common = ['--case-id', case_id, '--dsmil-config', str(CONFIG)]
            for name, source in [('pt', ['--uni-features', str(feature_path)]),
                                 ('cache', ['--uni-feature-cache', str(cache), '--five-x-manifest', str(manifest)])]:
                self.assertEqual(cli.main(common + source + ['--output-dir', str(root / name)]), 0)
                output = json.loads((root / name / 'initial_agent_state.json').read_text())
                self.assertEqual(len(output['hypotheses']), 7)
            # Known tensor fields and relative path-reference files share the loader.
            torch.save({'case_id': case_id, 'x': features}, root / 'bag.pt')
            (root / 'reference.pt').write_text('bag.pt')
            self.assertEqual(adapter.run_pt(case_id, root / 'reference.pt', feature_magnification='10x').dsmil_prediction, pt.dsmil_prediction)
            with self.assertRaisesRegex(DSMILValidationError, 'magnification is required'):
                adapter.run_pt(case_id, root / 'bag.pt')
            with self.assertRaisesRegex(DSMILValidationError, 'magnification mismatch'):
                adapter.run_pt(case_id, feature_path, feature_magnification='5x')
            with self.assertRaisesRegex(DSMILValidationError, 'magnification mismatch'):
                adapter.run_pt(case_id, Path(str(feature_path).replace('/10x/', '/5x/')))
            # A valid 5x cache must not be accepted as the 10x MIL input.
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            for item in rows:
                item['target_magnification'] = '5x'
            _write_jsonl(manifest, rows)
            index_rows = [json.loads(line) for line in (cache / 'index.jsonl').read_text().splitlines()]
            for item in index_rows:
                item['manifest_sha256'] = _sha256(manifest)
            _write_jsonl(cache / 'index.jsonl', index_rows)
            metadata = json.loads((cache / 'metadata.json').read_text())
            metadata.update(manifest_sha256=_sha256(manifest), index_sha256=_sha256(cache / 'index.jsonl'))
            _write_json(cache / 'metadata.json', metadata)
            with self.assertRaisesRegex(DSMILValidationError, 'magnification mismatch'):
                adapter.run(case_id, manifest, uni_cache_dir=cache)
            with self.assertRaisesRegex(DSMILValidationError, 'case_id mismatch'):
                adapter.run_pt('wrong', root / 'bag.pt', feature_magnification='10x')
