"""Pretrained boundary regression: logit fusion, label order and adapter wiring."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from adenoma_agent.agentflow.dsmil import (
    DSMILHypothesisAdapter, DSMILValidationError, _module_from_path, predict_pretrained,
)
from test_agentflow_v2_dsmil import _fixture, _adapter

SOURCE = Path('/data1/yuexin/Adenoma-baselines-v1/dsmil/model.py')
LABELS = ['ssl', 'hp', 'TSA', 'USA', 'TA', 'TVA', 'IP',
          'ssl with highgrade dysplasia', 'TSA with highgrade dysplasia',
          'TA with highgrade dysplasia', 'TVA with highgrade dysplasia']


@unittest.skipUnless(SOURCE.is_file(), 'External baseline source is required')
class PretrainedTests(unittest.TestCase):
    def test_checkpoint_adapter_matches_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = _fixture(root)
            config = dict(_adapter().config)
            model = _module_from_path(str(SOURCE)).SingleStreamDSMIL(
                embed_dim=4, hidden_dim=8, n_classes=11, attn_dim=3, dropout=0.25)
            model.eval()
            checkpoint = root / 's_0_checkpoint.pt'
            torch.save(model.state_dict(), checkpoint)
            (root / 'dsmil_model_config.json').write_text(json.dumps(dict(
                embed_dim=4, hidden_dim=8, n_classes=11, attn_dim=3, drop_out=0.25, fold=0)))
            experiment = root / 'experiment_config.json'
            experiment.write_text(json.dumps({'task_spec': {'class_names': LABELS}}))
            config.update(input_mode='checkpoint_plugin', checkpoint_path=str(checkpoint),
                          plugin_path='adenoma_agent.agentflow.dsmil', plugin_callable='predict_pretrained',
                          model_version='test', pretrained={'model_source': str(SOURCE)})
            features = np.load(root / 'uni_cache/CASE_001/features.npy')
            with torch.inference_mode():
                result = model(torch.tensor(features))
                expected = torch.softmax((result['bag_logits'] + result['max_instance_logits']) / 2, 1)[0]
            adapter = DSMILHypothesisAdapter(config)
            actual = adapter.run('CASE_001', root / 'five_x_patch_manifest.jsonl',
                                 uni_cache_dir=root / 'uni_cache/CASE_001')
            self.assertEqual(actual.status, 'available', actual.unavailable_reason)
            np.testing.assert_allclose(list(actual.dsmil_prediction.values()),
                                       expected[[0,7,1,2,8,3,4,9,5,10,6]].numpy(), atol=1e-7)
            experiment.write_text(json.dumps({'task_spec': {'class_names': LABELS[::-1]}}))
            with self.assertRaises(DSMILValidationError):
                adapter.run('CASE_001', root / 'five_x_patch_manifest.jsonl',
                            uni_cache_dir=root / 'uni_cache/CASE_001')
