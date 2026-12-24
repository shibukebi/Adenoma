"""Independent original-test first10 scoring. Truth opens only after full sealed inference verification."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
MORPH = ['H_SSL', 'H_HP', 'H_TSA', 'H_USA', 'H_TA', 'H_TVA', 'H_INFLAMMATORY']
TRAIN_TO_SEVEN = [0, 1, 2, 3, 4, 5, 6, 0, 2, 4, 5]
TRAIN_TO_DISPLAY = [0, 2, 3, 5, 6, 8, 10, 1, 4, 7, 9]


def metrics(y, p, k):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=int)
    if y.ndim != 1 or p.shape != y.shape or not np.all((0 <= y) & (y < k)) or not np.all((0 <= p) & (p <= k)):
        raise ValueError('invalid truth/prediction class indices')
    cm = np.bincount(y * (k + 1) + p, minlength=k * (k + 1)).reshape(k, k + 1)
    tp, support, predicted = np.diag(cm[:, :k]), cm.sum(1), cm[:, :k].sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support != 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(k), where=(support + predicted) != 0)
    return dict(denominator=len(y), accuracy=float(tp.sum() / len(y)) if len(y) else None,
                macro_f1=float(f1.mean()) if len(y) else None,
                per_class=[dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]), support=int(support[i])) for i in range(k)],
                confusion_matrix=cm.tolist(), unavailable_column=k,
                macro_definition='mean over frozen class space; zero division is0; unavailable is a true-class false negative')


def compare(y, mil, agent, k, resamples=10000):
    y, mil, agent = np.asarray(y), np.asarray(mil), np.asarray(agent)
    result = dict(mil=metrics(y, mil, k), agentflow=metrics(y, agent, k))
    mc, ac = mil == y, agent == y
    result['paired_counts'] = dict(mil_wrong_agent_correct=int((~mc & ac).sum()), mil_correct_agent_wrong=int((mc & ~ac).sum()),
                                  both_correct=int((mc & ac).sum()), both_wrong=int((~mc & ~ac).sum()))
    if not len(y):
        result['paired_delta'] = None
        return result
    rng = np.random.default_rng(20261210)
    differences = []
    for _ in range(resamples):
        ix = rng.integers(0, len(y), len(y))
        mm, aa = metrics(y[ix], mil[ix], k), metrics(y[ix], agent[ix], k)
        differences.append([aa['accuracy'] - mm['accuracy'], aa['macro_f1'] - mm['macro_f1']])
    ci = np.quantile(differences, [.025, .975], axis=0)
    result['paired_delta'] = {name: dict(value=result['agentflow'][name] - result['mil'][name], ci95=ci[:, i].tolist())
                              for i, name in enumerate(['accuracy', 'macro_f1'])}
    result['ci_method'] = dict(method='paired slide percentile bootstrap', resamples=resamples, seed=20261210,
                               limitation='only slide identities are established; patient clustering/independence cannot be assessed')
    return result


def inference_seal_gate(out):
    from run_agentflow_fixed_test import read, sha, committed_records, assert_freeze
    out = Path(out)
    population = (out / 'test.csv').read_text().splitlines()
    if len(population) != 811 or len(set(population)) != 811:
        raise ValueError('fixed811 required')
    freeze = read(out / 'execution_freeze.json')
    assert_freeze(freeze)
    if sha(out / 'test.csv') != freeze['test_sha256'] or sha(out / 'stage1_inputs.json') != freeze['stage1_sha256']:
        raise ValueError('frozen inference inputs changed')
    for file, field in [('development_exposure.json','exposure_sha256'),('protocol.json','protocol_sha256')]:
        if sha(out / file) != freeze[field]:raise ValueError('frozen scoring rule/exposure changed')
    ids=(out / 'selected_test.csv').read_text().splitlines()
    if ids!=population[:10] or freeze['scope']['selected_count']!=10 or sha(out / 'selected_test.csv')!=freeze['scope']['selected_test_sha256']:raise ValueError('first10 selection changed')
    records = committed_records(out, ids, freeze['execution_version'])
    if set(records) != set(ids):
        raise ValueError('all10 selected inference outcomes must be sealed before truth is opened')
    return ids, records, freeze


def score_run(out, truth_path):
    from run_agentflow_fixed_test import read, sha, saved_prior, write
    from audit_agentflow_fixed_test import summarize
    out = Path(out)
    ids, records, freeze = inference_seal_gate(out)
    population=(out / 'test.csv').read_text().splitlines()
    if (out / 'scoring').exists():
        raise ValueError('scoring artifacts already exist; preserve prior scoring')
    split = read(out / 'split_manifest.json')
    truth_path = Path(truth_path).resolve()
    truth_identity = next((e for e in split['evidence'] if e['path'] == str(truth_path) and 'ready' in truth_path.name), None)
    # This first truth read occurs strictly after the10 selected record/content/version gate above.
    if truth_identity is None or sha(truth_path) != truth_identity['sha256']:
        raise ValueError('truth source differs from audited fixed-split ready CSV')
    truth = {}
    with truth_path.open() as stream:
        for row in csv.DictReader(stream):
            if row['slide_id'] not in ids:continue
            if row['slide_id'] in truth:
                raise ValueError('duplicate truth identity')
            label = int(row['label_value'])
            if not 0 <= label < 11:
                raise ValueError('truth class outside fixed mapping')
            truth[row['slide_id']] = label
    if not set(ids).issubset(truth):
        raise ValueError('truth lacks fixed test identities')
    from adenoma_agent.agentflow.stages.stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
    eleven = list(DSMIL_CLASS_LABELS)
    y11 = np.array([TRAIN_TO_DISPLAY[truth[c]] for c in ids])
    y7 = np.array([TRAIN_TO_SEVEN[truth[c]] for c in ids])
    source = read(out / 'stage1_inputs.json')
    base = {r['case_id']: r for r in source['items']}
    mil7, mil11, baseline_failures = [], [], []
    for case in ids:
        try:
            prior = saved_prior(case, base[case], source)
            mil7.append(MORPH.index(max(MORPH, key=lambda k: prior.morphology_probabilities[k])))
            mil11.append(eleven.index(max(eleven, key=lambda k: prior.dsmil_prediction[k])))
        except Exception as exc:
            mil7.append(7); mil11.append(11)
            baseline_failures.append(dict(case_id=case, error=str(exc)))
    mil7, mil11 = np.array(mil7), np.array(mil11)
    agent7 = np.array([MORPH.index(records[c]['seven_label']) if records[c]['prediction_availability'] == 'available' else 7 for c in ids])
    agent11 = np.array([eleven.index(records[c]['eleven_label']) if records[c]['prediction_availability'] == 'available' else 11 for c in ids])
    exposure = read(out / 'development_exposure.json')
    exposed_population = set(exposure['known_development_or_audit_exposed_ids'])
    if not exposed_population.issubset(set(population)):raise ValueError('exposure list has non-population identities')
    exposed=exposed_population & set(ids)
    keep = np.array([c not in exposed for c in ids])
    report = dict(primary_seven=compare(y7, mil7, agent7, 7), secondary_eleven=compare(y11, mil11, agent11, 11),
                  sensitivity_seven=compare(y7[keep], mil7[keep], agent7[keep], 7),
                  sensitivity_eleven=compare(y11[keep], mil11[keep], agent11[keep], 11),
                  seven_class_order=MORPH, eleven_class_order=eleven,
                  population_count=811,requested_count=10,not_requested_count=801,scope='original frozen test prefix10 only; no811-case performance claim',
                  exposure_exhaustive=False, sensitivity_denominator=int(keep.sum()),
                  exposure_definition=exposure.get('scope'), remaining_fully_unexposed_claim=False,
                  identity_level='slide; no established patient isolation', probabilities='uncalibrated',
                  baseline_failures=baseline_failures, operational_metrics=summarize(records),
                  execution_version=freeze['execution_version'], scored_at=time.time(),
                  truth_source=truth_identity, inferential_limitations=['historical test/development exposure is not exhaustively reconstructed', 'slide-level paired intervals do not account for unknown patient clustering'])
    dest = out / 'scoring'
    dest.mkdir(exist_ok=False)
    write(dest / 'paired_metrics.json', report)
    for name in ('primary_seven', 'secondary_eleven', 'sensitivity_seven', 'sensitivity_eleven'):
        labels = MORPH if name.endswith('seven') else eleven
        for model in ('mil', 'agentflow'):
            with (dest / (name + '_' + model + '_confusion.csv')).open('w', newline='') as stream:
                writer = csv.writer(stream); writer.writerow(['truth'] + labels + ['unavailable'])
                for label, row in zip(labels, report[name][model]['confusion_matrix']):writer.writerow([label] + row)
    with (dest / 'paired_cases.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case_id', 'truth_seven', 'mil_seven', 'agent_seven', 'mil_correct', 'agent_correct', 'known_exposure_excluded_from_sensitivity'])
        for i, case in enumerate(ids):
            writer.writerow([case, MORPH[y7[i]], (MORPH + ['unavailable'])[mil7[i]], (MORPH + ['unavailable'])[agent7[i]], bool(mil7[i] == y7[i]), bool(agent7[i] == y7[i]), case in exposed])
    write(dest / 'scoring_manifest.json', dict(execution_version=freeze['execution_version'], truth_source=truth_identity,
        sealed_record_hashes={c: records[c]['seal_sha256'] for c in ids}, test_sha256=freeze['test_sha256'],
        scoring_script_sha256=sha(Path(__file__)), protocol_sha256=sha(out / 'protocol.json'), complete=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--truth-ready-csv', type=Path, required=True)
    args = parser.parse_args()
    result = score_run(args.output, args.truth_ready_csv)
    print(json.dumps(dict(scored=10, sensitivity_denominator=result['sensitivity_denominator']), ensure_ascii=False))


if __name__ == '__main__':
    main()
