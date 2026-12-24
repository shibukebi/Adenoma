"""stages stage5_evidence implementation package."""
from .service import EvidenceUpdateStage
from .engine import EvidenceEngine
from .dysplasia_interpreter import interpret_task
from .hypothesis_update import update_hypothesis_states
from .consistency import DiagnosticConsistencyChecker
from .compositional_ratio import VILLOUS_TUBULAR_THRESHOLD, compositional_ratio_to_evidence
from .normalization import EvidenceNormalizer
from .aggregation import AssessmentAggregator, FocalPresenceAggregator, CompositionalRatioAggregator
from .mapping import AssessmentEvidenceMapper
from .readiness import evaluate_readiness
