#!/usr/bin/env python3
"""Initialize seven hypotheses from frozen UNI-DSMIL (default: 10x); no Reviewer calls."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMILHypothesisAdapter
from adenoma_agent.agentflow.stages.stage1_hypothesis.initializer import (
    HypothesisInitializer, HypothesisInitializationResult,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-id', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--uni-features', type=Path)
    source.add_argument('--uni-feature-cache', type=Path)
    parser.add_argument('--dsmil-manifest', '--five-x-manifest', dest='dsmil_manifest', type=Path)
    parser.add_argument('--feature-magnification', choices=['5x', '10x'], help='Declare the scale of a PT bag without scale metadata or a scale directory.')
    parser.add_argument('--dsmil-config', type=Path,
                        default=ROOT / 'configs/agentflow/dsmil_pretrained_10x_fold0.json')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / 'initialization_result.json'
    state_path = args.output_dir / 'initial_agent_state.json'
    if result_path.exists() or state_path.exists():
        print('Refusing to overwrite existing initialization artifacts', file=sys.stderr)
        return 2
    # Exclusive creation also prevents concurrent runs from overwriting each other.
    try:
        handle = result_path.open('x', encoding='utf-8')
    except FileExistsError:
        print('Initialization output is already in use', file=sys.stderr)
        return 2
    with handle:
        try:
            if args.uni_features is not None and args.dsmil_manifest is not None:
                raise ValueError('--dsmil-manifest is only supported with --uni-feature-cache')
            if args.uni_feature_cache is not None and args.dsmil_manifest is None:
                raise ValueError('--uni-feature-cache requires --dsmil-manifest')
            adapter = DSMILHypothesisAdapter.from_json(args.dsmil_config)
            if args.uni_features is not None:
                mil = adapter.run_pt(args.case_id, args.uni_features, feature_magnification=args.feature_magnification)
            else:
                mil = adapter.run(args.case_id, args.dsmil_manifest,
                                  uni_cache_dir=args.uni_feature_cache)
            result = HypothesisInitializer().initialize(args.case_id, mil)
            if result.state is not None:
                with state_path.open('x', encoding='utf-8') as state_handle:
                    json.dump(result.state.to_dict(), state_handle, ensure_ascii=False, indent=2)
                    state_handle.write('\n')
        except Exception as exc:
            result = HypothesisInitializationResult(
                args.case_id, 'failed', failure_reason=f'{type(exc).__name__}: {exc}')
        json.dump(result.to_dict(), handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    if result.status != 'initialized':
        print(result.failure_reason, file=sys.stderr)
        return 1
    print(str(result_path))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
