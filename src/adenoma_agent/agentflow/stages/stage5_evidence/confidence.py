"""Calibrated prior + group evidence fusion; softmax alone is never certified confidence."""
import hashlib
import json
import math
from pathlib import Path

from adenoma_agent.agentflow.contracts.decision import TWO_CONDITION_VERSION


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def softmax(values):
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise ValueError('Calibration scores must be finite')
    offset = max(values)
    weights = [math.exp(value - offset) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value.lower())


class CalibrationError(ValueError):
    pass


class TemperatureCalibrator:
    """Load a reviewed, held-out validation artifact; never fit on the current case."""
    def __init__(self, artifact, artifact_sha256):
        if not isinstance(artifact, dict):
            raise CalibrationError('Calibration artifact must be an object')
        self.artifact = json.loads(json.dumps(artifact, allow_nan=False))
        self.sha256 = artifact_sha256
        self.stage = artifact.get('stage')
        if self.stage not in ('prior_7class', 'fused_7class') or not _sha(artifact_sha256):
            raise CalibrationError('Calibration stage/artifact hash is invalid')
        self.classes = tuple(artifact.get('class_order', ()))
        if artifact.get('schema_version') != 'agentflow_temperature_calibration_v1' or artifact.get('method') != 'temperature_scaling':
            raise CalibrationError('Unsupported calibration artifact')
        if len(self.classes) != 7 or any(not isinstance(key, str) for key in self.classes) or len(set(self.classes)) != 7:
            raise CalibrationError('Calibration must cover all seven classes')
        self.temperature = float(artifact.get('temperature', 0))
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise CalibrationError('Calibration temperature must be finite and positive')
        if not artifact.get('calibration_id') or not artifact.get('version') or artifact.get('target') != 'morphology_7class':
            raise CalibrationError('Calibration identity/target is missing')
        fit, validation, review = (artifact.get(key, {}) for key in ('fit', 'validation', 'review'))
        if not all(isinstance(section, dict) for section in (fit, validation, review)):
            raise CalibrationError('Calibration metadata must contain objects')
        for section in (fit, validation):
            if not _sha(section.get('dataset_sha256')) or not section.get('split_id') or type(section.get('sample_count')) is not int or section['sample_count'] <= 0:
                raise CalibrationError('Calibration requires traceable fit and validation datasets')
        if fit['dataset_sha256'] == validation['dataset_sha256'] or fit['split_id'] == validation['split_id'] or validation.get('case_disjoint_from_fit') is not True:
            raise CalibrationError('Calibration fit and validation must be disjoint by case')
        if review.get('status') != 'validated' or not str(review.get('reviewed_by', '')).strip() or not review.get('reviewed_at'):
            raise CalibrationError('Calibration has not been explicitly validated and reviewed')
        metrics = validation.get('metrics', {})
        if not isinstance(metrics, dict) or not metrics or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in metrics.values()):
            raise CalibrationError('Calibration validation metrics are missing or invalid')
        if not isinstance(artifact.get('input_binding'), dict):
            raise CalibrationError('Calibration input binding is missing')

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise CalibrationError('Duplicate calibration JSON key')
                result[key] = value
            return result
        data = json.loads(raw, object_pairs_hook=unique)
        return cls(data, hashlib.sha256(raw).hexdigest())

    def apply(self, scores, *, stage, binding):
        if self.stage != stage or set(scores) != set(self.classes):
            raise CalibrationError('Calibration stage/class domain mismatch')
        saved = self.artifact['input_binding']
        required = ('model_version', 'checkpoint_sha256', 'epsilon') if stage == 'prior_7class' else (
            'evidence_policy_sha256', 'prior_calibrator_sha256', 'beta', 'epsilon', 'acquisition_policy_id', 'decision_policy_version')
        for key in required:
            if key not in saved or saved[key] in (None, '') or key not in binding or saved[key] != binding[key]:
                raise CalibrationError('Calibration binding mismatch: ' + key)
        for key, value in saved.items():
            if key not in binding or binding[key] != value:
                raise CalibrationError('Calibration deployment binding mismatch: ' + key)
        if stage == 'fused_7class' and self.artifact['validation'].get('scope') != 'hypothesis_loop_decisions':
            raise CalibrationError('Fusion confidence requires validation at loop decision time')
        values = [float(scores[key]) / self.temperature for key in self.classes]
        return dict(zip(self.classes, softmax(values)))

    def metadata(self):
        result = {key: self.artifact[key] for key in ('calibration_id', 'version', 'stage', 'target', 'validation', 'review')}
        result['sha256'] = self.sha256
        return result


class DiagnosticConfidencePolicy:
    def __init__(self, config=None, *, prior_calibrator=None, confidence_calibrator=None):
        config = dict(config or {})
        self.version = config.get('version', TWO_CONDITION_VERSION)
        if self.version not in (TWO_CONDITION_VERSION, 'assessment_readiness_v1'):
            raise ValueError('Unsupported diagnostic decision policy')
        self.threshold = float(config.get('confidence_threshold', 0.85))
        self.beta = float(config.get('beta', 1.0))
        self.epsilon = float(config.get('epsilon', 1e-8))
        self.minimum_task_value = float(config.get('minimum_task_value', 0.5))
        for name, value in (('confidence_threshold', self.threshold), ('minimum_task_value', self.minimum_task_value)):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(name + ' must be in (0,1]')
        if not math.isfinite(self.beta) or self.beta < 0 or not math.isfinite(self.epsilon) or not 0 < self.epsilon < 1:
            raise ValueError('Fusion beta/epsilon is invalid')
        self.acquisition_policy_id = config.get('acquisition_policy_id')
        if self.acquisition_policy_id is not None and (not isinstance(self.acquisition_policy_id, str) or not self.acquisition_policy_id.strip()):
            raise ValueError('acquisition_policy_id must be a nonempty versioned identifier or null')
        self.errors = []
        def resolve(value, key):
            if value is not None:
                return value
            path = config.get(key)
            if not path:
                return None
            try:
                return TemperatureCalibrator.load(path)
            except (OSError, ValueError, TypeError) as exc:
                self.errors.append(key + ': ' + str(exc))
                return None
        self.prior_calibrator = resolve(prior_calibrator, 'prior_calibration_artifact')
        self.confidence_calibrator = resolve(confidence_calibrator, 'confidence_calibration_artifact')

    @property
    def fingerprint(self):
        return digest({'version': self.version, 'threshold': self.threshold, 'beta': self.beta, 'epsilon': self.epsilon,
                       'minimum_task_value': self.minimum_task_value, 'acquisition_policy_id': self.acquisition_policy_id,
                       'prior': self.prior_calibrator.sha256 if self.prior_calibrator else None,
                       'confidence': self.confidence_calibrator.sha256 if self.confidence_calibrator else None,
                       'errors': self.errors})

    def evaluate(self, state, evidence_scores, evidence_policy_sha256):
        result = {'schema_version': 'diagnostic_confidence_v1', 'target': 'morphology_7class',
                  'status': 'unavailable', 'probabilities': {}, 'calibrated_prior': {}, 'fusion_scores': {},
                  'threshold': self.threshold, 'beta': self.beta, 'epsilon': self.epsilon,
                  'decision_policy_sha256': self.fingerprint, 'evidence_scores': dict(evidence_scores),
                  'evidence_policy_sha256': evidence_policy_sha256, 'errors': list(self.errors)}
        try:
            if any(row.initial_evidence_score != 0 for row in state.hypotheses):
                raise CalibrationError('Prior-guided fusion requires zero legacy initial evidence offsets')
            if not self.prior_calibrator:
                raise CalibrationError('Validated seven-class prior calibrator is not configured')
            if state.hypothesis_seed_status != 'available':
                raise CalibrationError('A real seven-class DSMIL prior is unavailable')
            priors = {hypothesis.hypothesis_id: float(hypothesis.prior_score) for hypothesis in state.hypotheses}
            if len(priors) != 7 or any(not math.isfinite(value) or value < 0 for value in priors.values()) or abs(sum(priors.values()) - 1) > 1e-6:
                raise CalibrationError('DSMIL prior must be a normalized seven-class distribution')
            versions = {row.get('model_version') for row in state.hypothesis_seeds}
            if len(versions) != 1 or not next(iter(versions)):
                raise CalibrationError('DSMIL prior model binding is unavailable')
            binding = dict(state.case_context.get('calibration_binding', {}), model_version=next(iter(versions)), epsilon=self.epsilon)
            calibrated = self.prior_calibrator.apply(
                {key: math.log(max(value, self.epsilon)) for key, value in priors.items()}, stage='prior_7class', binding=binding)
            fusion = {key: math.log(value + self.epsilon) + self.beta * float(evidence_scores[key]) for key, value in calibrated.items()}
            if any(not math.isfinite(value) for value in fusion.values()):
                raise CalibrationError('Fusion score is non-finite')
            result.update(calibrated_prior=calibrated, fusion_scores=fusion, prior_calibration=self.prior_calibrator.metadata())
            if not self.confidence_calibrator:
                raise CalibrationError('Validated post-fusion confidence calibrator is not configured')
            probabilities = self.confidence_calibrator.apply(fusion, stage='fused_7class', binding={
                'evidence_policy_sha256': evidence_policy_sha256, 'prior_calibrator_sha256': self.prior_calibrator.sha256,
                'beta': self.beta, 'epsilon': self.epsilon, 'acquisition_policy_id': self.acquisition_policy_id,
                'decision_policy_version': self.version,
            })
            result.update(status='calibrated', probabilities=probabilities,
                          confidence_calibration=self.confidence_calibrator.metadata())
        except (ValueError, TypeError, KeyError) as exc:
            result['errors'].append(str(exc))
        result['ranking_fingerprint'] = digest({'scores': evidence_scores, 'fusion': result['fusion_scores'],
                                                'confidence': result['probabilities'], 'policy': self.fingerprint})
        return result
