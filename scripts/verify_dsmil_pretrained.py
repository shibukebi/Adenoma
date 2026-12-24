#!/usr/bin/env python3
"""Compare one real test bag per fold with the baseline's saved probabilities."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adenoma_agent.agentflow.dsmil import DSMILHypothesisAdapter
from adenoma_agent.agentflow.hypothesis_initializer import HypothesisInitializer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--magnification', choices=['5x', '10x'], default='10x')
    parser.add_argument('--data-root', type=Path, default=Path('/mnt/zhengke_usb2/yuexin_data'))
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / f'configs/agentflow/splits/dsmil_11class/verification_{args.magnification}.json'
    torch.set_num_threads(2)
    report = []
    columns = ['prob_ssl', 'prob_ssl_with_highgrade_dysplasia', 'prob_hp', 'prob_tsa',
               'prob_tsa_with_highgrade_dysplasia', 'prob_usa', 'prob_ta',
               'prob_ta_with_highgrade_dysplasia', 'prob_tva',
               'prob_tva_with_highgrade_dysplasia', 'prob_ip']
    for fold in (0, 1, 2, 3, 5):
        config = json.loads((ROOT / f'configs/agentflow/dsmil_pretrained_{args.magnification}_fold{fold}.json').read_text())
        checkpoint = Path(config['checkpoint_path'])
        with (checkpoint.parent / 'predictions.csv').open() as handle:
            row = next(csv.DictReader(handle))
        feature_path = args.data_root / f"adenoma_feature/UNI/joint_hp_yx/features/{args.magnification}/pt_files/{row['slide_id']}.pt"
        mil = DSMILHypothesisAdapter(config).run_pt(row['slide_id'], feature_path)
        initialization = HypothesisInitializer().initialize(row['slide_id'], mil)
        if initialization.state is None:
            raise AssertionError(initialization.failure_reason)
        expected = np.array([float(row[column]) for column in columns])
        error = float(np.max(np.abs(expected - list(mil.dsmil_prediction.values()))))
        if error >= 1e-5:
            raise AssertionError(f'fold {fold}: probability error {error}')
        report.append({'checkpoint_fold': fold, 'slide_id': row['slide_id'],
                       'patch_count': mil.provenance['patch_count'], 'max_absolute_probability_error': error,
                       'initialization_status': initialization.status,
                       'hypothesis_count': len(initialization.state.hypotheses),
                       'top3': [seed['hypothesis_id'] for seed in initialization.state.hypothesis_seeds]})
        print(json.dumps(report[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'comparison': 'CPU inference vs saved baseline test predictions; one real slide per fold', 'cases': report}, indent=2) + '\n')


if __name__ == '__main__':
    main()
