from collections import Counter, defaultdict
from adenoma_agent.agentflow.contracts.domain import EvidenceView, ReducedFeature
from adenoma_agent.agentflow.contracts.evidence_groups import evidence_group

def _clamp(value):
    return max(0.0, min(1.0, float(value)))

class EvidenceReducer(object):
    """Reduces provenance-rich records without converting missing data to negatives."""

    def reduce(self, snapshot, active_evidence_ids=None, evidence_group_filter=None):
        active_ids = None if active_evidence_ids is None else set(active_evidence_ids)
        grouped = defaultdict(list)
        limitations = []
        for record in snapshot.records:
            if evidence_group_filter and evidence_group(record.metadata, record.feature) != evidence_group_filter:
                continue
            if active_ids is not None and record.evidence_id not in active_ids:
                continue
            grouped[record.feature].append(record)
            limitations.extend(record.limitations)
        features = {}
        conflicts = []
        for feature, records in grouped.items():
            unique = []
            redundant_ids = []
            seen = set()
            for record in records:
                key = (
                    record.source,
                    record.roi_id,
                    record.scale,
                    record.status,
                    record.value,
                )
                if key in seen:
                    redundant_ids.append(record.evidence_id)
                    continue
                seen.add(key)
                unique.append(record)
            present = [record for record in unique if record.status == "present"]
            absent = [
                record
                for record in unique
                if record.status == "absent" and record.feature_evaluability == "adequate"
            ]
            uncertain = [record for record in unique if record.status in ("uncertain", "invocation_failure")]
            not_evaluable = [record for record in unique if record.status == "not_evaluable"]
            measurements = [record for record in unique if record.status == "measurement"]
            present_locations = {record.roi_id or record.cluster_id or "case" for record in present}
            absent_locations = {record.roi_id or record.cluster_id or "case" for record in absent}
            same_scope_disagreement = bool(present_locations.intersection(absent_locations))
            if same_scope_disagreement:
                resolved_status = "conflicting"
                conflicts.append(feature)
            elif present:
                resolved_status = "present"
            elif absent:
                resolved_status = "absent"
            elif measurements:
                resolved_status = "measurement"
            elif not_evaluable and not uncertain:
                resolved_status = "not_evaluable"
            else:
                resolved_status = "uncertain"
            determinate = present + absent
            if determinate:
                strength = sum(record.confidence * record.quality for record in determinate) / len(determinate)
                quality = sum(record.quality for record in determinate) / len(determinate)
                status_counts = Counter(record.status for record in determinate)
                source_agreement = max(status_counts.values()) / float(len(determinate))
            elif measurements:
                strength = sum(record.confidence for record in measurements) / len(measurements)
                quality = sum(record.quality for record in measurements) / len(measurements)
                source_agreement = 1.0
            else:
                strength = 0.0
                quality = 0.0
                source_agreement = 0.0
            spatial_keys = {
                record.cluster_id or record.roi_id or record.patch_id or record.evidence_id
                for record in determinate + measurements
            }
            coverage = min(1.0, len(spatial_keys) / 3.0) if spatial_keys else 0.0
            measurement = None
            if measurements:
                denominator = sum(max(1e-6, record.confidence * record.quality) for record in measurements)
                measurement = sum(
                    float(record.value) * max(1e-6, record.confidence * record.quality)
                    for record in measurements
                ) / denominator
            features[feature] = ReducedFeature(
                feature=feature,
                resolved_status=resolved_status,
                strength=_clamp(strength),
                quality=_clamp(quality),
                spatial_coverage=_clamp(coverage),
                source_agreement=_clamp(source_agreement),
                present_evidence_ids=tuple(record.evidence_id for record in present),
                absent_evidence_ids=tuple(record.evidence_id for record in absent),
                uncertain_evidence_ids=tuple(record.evidence_id for record in uncertain),
                not_evaluable_evidence_ids=tuple(record.evidence_id for record in not_evaluable),
                measurement=measurement,
                redundant_evidence_ids=tuple(redundant_ids),
            )
        return EvidenceView(
            snapshot_id=snapshot.snapshot_id,
            features=features,
            conflicts=tuple(sorted(conflicts)),
            limitations=tuple(sorted(set(limitations))),
        )

def dysplasia_state_from_view(view):
    feature = view.features.get("high_grade_or_definite_dysplasia")
    if feature is None:
        return "unassessed"
    if feature.resolved_status == "present":
        return "supported"
    if feature.resolved_status == "absent":
        return "not_supported"
    if feature.resolved_status == "conflicting":
        return "conflicting"
    if feature.resolved_status == "not_evaluable":
        return "not_evaluable"
    return "unassessed"
