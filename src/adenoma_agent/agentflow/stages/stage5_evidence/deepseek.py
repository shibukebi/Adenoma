"""Code-authoritative Stage 5 Direct explanation adapter."""
import hashlib
import json
import re
from pathlib import Path

class DeepSeekDirectChiefAgent:
    def __init__(self, backend, prompt_path=None, max_new_tokens=6000):
        self.backend = backend
        self.prompt_path = Path(prompt_path) if prompt_path else Path(__file__).resolve().parents[5] / "projects/agentflow/prompts/stage5_direct_chief.md"
        self.max_new_tokens = int(max_new_tokens)

    @property
    def prompt_hash(self):
        return hashlib.sha256(self.prompt_path.read_bytes()).hexdigest()

    def call(self, payload, *, case_id, output_dir):
        directory = Path(output_dir) / "stage5_chief"; directory.mkdir(parents=True, exist_ok=True)
        messages = [{"role":"system","content":self.prompt_path.read_text(encoding="utf-8")},
                    {"role":"user","content":json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
        (directory / "request.json").write_text(json.dumps({"messages":messages}, ensure_ascii=False, indent=2), encoding="utf-8")
        from .chief_assessment import strict_json
        from .generation import save_request, save_completion
        for attempt in range(1, 3):
            attempt_number = 1
            while (directory / ('explanation_attempt_%02d' % attempt_number)).exists():
                attempt_number += 1
            attempt_dir = directory / ('explanation_attempt_%02d' % attempt_number)
            attempt_dir.mkdir(parents=True, exist_ok=True)
            save_request(attempt_dir, messages, {'max_new_tokens': self.max_new_tokens})
            status, result = 'generation_failed', {}
            parse_status = 'not_attempted'
            try:
                completion = self.backend.generate(messages, 'stage5_direct_' + str(case_id) + '_a%02d' % attempt,
                                                   attempt_dir, {'max_new_tokens': self.max_new_tokens})
                save_completion(attempt_dir, completion)
                raw = completion.answer()
                (attempt_dir / 'model_output.txt').write_text(raw, encoding='utf-8')
                if getattr(completion, 'finish_reason', None) in ('length', 'max_tokens', 'content_filter'):
                    status = 'incomplete_generation'
                    raise ValueError('generation ended with ' + str(completion.finish_reason))
                status = 'json_parse_failed'
                result = strict_json(raw)
                parse_status = 'parsed'
                status = 'validation_failed'
                validated = DeepSeekChiefValidator().validate(result, payload=payload)
                (attempt_dir / 'validation.json').write_text(json.dumps(validated), encoding='utf-8')
                if validated['explanation_status'] != 'validated':
                    result = validated
                    raise ValueError('; '.join(validated['validation_failures']))
                status = 'generated'
                (attempt_dir / 'attempt_status.json').write_text(json.dumps({'status': 'validated', 'parse_status': parse_status, 'retry_reason': None, 'will_retry': False}), encoding='utf-8')
                break
            except Exception as exc:
                if status != 'validation_failed':
                    result = {'explanation_status': status, 'error': str(exc)}
                (attempt_dir / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                (attempt_dir / 'attempt_status.json').write_text(json.dumps({
                    'status': status, 'parse_status': parse_status, 'retry_reason': str(exc),
                    'will_retry': attempt < 2}, ensure_ascii=False, indent=2), encoding='utf-8')
                messages.append({'role': 'user', 'content': 'Previous attempt failed: %s. Return concise complete JSON; short rationale and no repeated claims.' % exc})
        (directory / 'parsed_decision.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        return result, status

class DeepSeekChiefValidator:
    def validate(self, model_output, *, payload):
        feature_aliases = {
            "crowded_adenomatous_glands": {"tubular_architecture"},
            "conventional_architecture_composition": {"villous_component_present", "tubular_villous_mixing"},
        }
        if not isinstance(model_output, dict) or not isinstance(model_output.get('rationale'), str) or not model_output.get('rationale', '').strip():
            return {'explanation_status': 'validation_failed', 'validation_failures': ['Nonempty rationale required'], 'claims': []}
        result = dict(model_output or {})
        candidates = {str(x["hypothesis_id"]) for x in payload.get("candidate_hypotheses", ())}
        evidence = {str(x["evidence_id"]): x for x in payload.get("active_accepted_evidence", ())}
        evidence.update({str(x["evidence_id"]): x for x in payload.get("dysplasia_evidence", {}).get("accepted_assessment_results", ()) if x.get("evidence_id")})
        effects = {(str(x.get("hypothesis_id")), str(x.get("evidence_id"))): x for x in payload.get("evidence_effects", ())}
        errors, claims = [], []
        if payload.get('dysplasia_evidence', {}).get('assessment_profile') == 'standard_colorectal_dysplasia_presence_v1':
            if any(k in result for k in ('grade', 'dysplasia_grade', 'high_grade_focus', 'extent', 'D_suffix_label')):
                errors.append('Presence protocol cannot author grade or extent')
            for claim in result.get('claims') or ():
                if isinstance(claim, dict) and (claim.get('feature') in ('high_grade_focus', 'low_grade_dysplastic_morphology', 'dysplasia_grade')
                        or claim.get('observation_scope') in ('whole_slide', 'whole_lesion', 'global_histology', 'diagnosis')):
                    errors.append('Presence explanation exceeds evaluated target/scope')
            # Recognize only bounded, documented limitation phrases. Remove the
            # matched phrase, never its sentence: a mixed assertion is still checked.
            def check_text(value, pointer):
                if isinstance(value, dict):
                    for key, child in value.items():
                        check_text(child, pointer + '/' + str(key))
                elif isinstance(value, list):
                    for index, child in enumerate(value):
                        check_text(child, pointer + '/' + str(index))
                elif isinstance(value, str):
                    bounded = re.sub(
                        r"(?:does not establish|cannot establish) (?:whole[ -]slide(?: or whole[ -]lesion)?|whole[ -]lesion) absence(?: of (?:dysplasia|high[ -]grade dysplasia)(?:(?: or (?:of )?|, including )high[ -]grade dysplasia)?)?"
                        r"|cannot determine high[ -]grade dysplasia"
                        r"|(?:low[ -]grade|high[ -]grade)(?: dysplasia| focus| designation)? (?:was |were |is )?not assessed",
                        '', value, flags=re.I)
                    if re.search(r'\b(?:low|high)[ -]grade\s+(?:dysplasia|present|identified)|whole[ -]slide\s+(?:negative|absence)|高级别异型增生|低级别异型增生|全片阴性', bounded, re.I):
                        errors.append(pointer + ': presence_narrative_target_or_scope_requires_review')
            check_text(result, '')
        for key in ('supporting_evidence_ids', 'conflicting_evidence_ids'):
            if any(str(eid) not in evidence for eid in result.get(key, ())):
                errors.append('explanation references inactive evidence')
            if any(evidence.get(str(eid), {}).get('metadata', {}).get('protocol_id') == 'conch_hierarchical_architecture_v1'
                   and not any(str(eid) == effect_eid and effect.get('metadata', {}).get('source') == 'chief_inferred'
                               for (_, effect_eid), effect in effects.items()) for eid in result.get(key, ())):
                errors.append('hierarchical measurement cannot be diagnostic support or conflict')
        if result.get("schema_version") not in (None, "stage5_direct_explanation_v3"):
            errors.append("unsupported explanation schema_version")
        if any(key in result for key in ("final_label", "final_diagnosis", "diagnostic_confidence", "confidence", "ranking", "evidence_effects", "validated_decision", "stopping_status")):
            errors.append("explanation must not author final diagnosis or confidence")
        for claim_index, claim in enumerate(result.get("claims") or ()):
            if not isinstance(claim, dict): errors.append("claim must be an object"); continue
            ids = tuple(str(x) for x in (claim.get("evidence_ids") or ()))
            hid = claim.get("hypothesis_id")
            if hid is not None and str(hid) not in candidates: errors.append("claim hypothesis is outside candidates")
            if not ids:
                if claim.get("claim_type") == "limitation":
                    claims.append(claim)
                    continue
                errors.append("claim references inactive evidence")
                continue
            if any(x not in evidence for x in ids):
                errors.append("claim references inactive evidence")
                continue
            claim_rows = [evidence[x] for x in ids if x in evidence]
            matching_feature_rows = [row for row in claim_rows
                                     if not claim.get("feature")
                                     or claim.get("feature") == row.get("feature")
                                     or row.get("feature") in feature_aliases.get(claim.get("feature"), set())]
            if claim.get("feature") and not matching_feature_rows:
                errors.append("claim feature does not match evidence")
                continue
            for eid in ids:
                row = evidence[eid]
                # A claim may cite several corroborating records while naming
                # one canonical feature; compare feature/finding semantics to
                # the matching feature rows rather than every cited witness.
                if row.get('metadata', {}).get('protocol_id') == 'conch_hierarchical_architecture_v1':
                    inferred = effects.get((str(hid), eid), {}).get('metadata', {}).get('source') == 'chief_inferred'
                    if ((hid is not None or claim.get('claim_type') in ('supporting', 'conflicting')) and not inferred) or claim.get('observation_scope') in ('diagnosis', 'global_histology', 'validated_area_percentage'):
                        errors.append('hierarchical patch measurement has no authorized diagnostic mapping')
                if claim.get('feature') and claim['feature'] != row.get('feature'):
                    continue
                finding = claim.get("observed_finding")
                status = row.get("status")
                supplied_scope = row.get('scope') or row.get('metadata', {}).get('observation_scope')
                if supplied_scope and claim.get('observation_scope') and claim['observation_scope'] != supplied_scope:
                    errors.append('/claims/%d/observation_scope: scope_mismatch evidence_id=%s expected=%s actual=%s' % (claim_index, eid, supplied_scope, claim['observation_scope']))
                allowed_findings = {status}
                if status == "absent":
                    # Stage 5 projections may render a local absent finding
                    # as not_identified without changing the raw evidence.
                    allowed_findings.update(("not_identified", "not_identified_in_reviewed_tissue", "absent_in_reviewed_tissue"))
                if finding and finding not in allowed_findings:
                    errors.append("/claims/%d/observed_finding: finding_mismatch evidence_id=%s feature=%s expected=%s actual=%s scope=%s" % (claim_index, eid, row.get('feature'), status, finding, row.get('scope')))
                if row.get("status") == "measurement" and claim.get("observation_scope") in ("validated_area_percentage","global_histology"): errors.append("screening measurement overclaimed as validated histology")
                if row.get("metadata", {}).get("evidence_group") == "dysplasia_evidence" and claim.get("claim_type") == "supporting" and not claim.get("subtype_mapping_authorized"): errors.append("dysplasia-only evidence used for subtype")
                if hid is not None and (str(hid), eid) in effects:
                    direction = effects[(str(hid), eid)].get("direction")
                    if claim.get("claim_type") in ("supporting","conflicting") and direction and ((claim["claim_type"] == "supporting") != (direction == "support")): errors.append("claim direction conflicts with code effect")
            claims.append(claim)
        flags = list(result.get("review_flags") or ())
        allowed_consistency = {str(flag.get("flag_id")) for flag in payload.get("consistency_review", {}).get("review_flags", ())}
        for flag in flags:
            if isinstance(flag, dict) and flag.get("rule_id") == "hp_high_grade_dysplasia" and flag.get("flag_id") not in allowed_consistency:
                errors.append("model invented an unsupported consistency flag")
        if result.get("leading_hypothesis_id") and result["leading_hypothesis_id"] != payload.get("authorized_hypothesis_id"):
            flags.append({"type":"diagnostic_interpretation_disagreement","description":"Explanation disagrees with code-authorized hypothesis.","evidence_ids":[]})
        if errors:
            details = [{'code': e.split(': ', 1)[-1].split(' ', 1)[0] if e.startswith('/') else re.sub(r'[^a-z0-9]+', '_', e.lower()).strip('_'),
                        'json_pointer': e.split(': ', 1)[0] if e.startswith('/') else '',
                        'message': e} for e in errors]
            return {"explanation_status":"validation_failed","rationale":None,"claims":[],"supporting_evidence_ids":[],"conflicting_evidence_ids":[],"unresolved_questions":list(result.get("unresolved_questions") or ()), "review_flags":flags, "validation_failures":errors, "validation_errors":details}
        return {"explanation_status":"validated","rationale":result.get("rationale"),"claims":claims,"supporting_evidence_ids":[str(x) for x in (result.get("supporting_evidence_ids") or ()) if str(x) in evidence],"conflicting_evidence_ids":[str(x) for x in (result.get("conflicting_evidence_ids") or ()) if str(x) in evidence],"unresolved_questions":list(result.get("unresolved_questions") or ()), "review_flags":flags, "validation_failures":[]}

class DeepSeekStage5Diagnosis:
    def __init__(self, backend, prompt_path=None, max_new_tokens=6000,
                 evidence_assessment_enabled=True, explanation_enabled=True, evidence_max_new_tokens=8000, mode="explanation"):
        self.mode = mode
        self.agent, self.validator = DeepSeekDirectChiefAgent(backend, prompt_path, max_new_tokens), DeepSeekChiefValidator()
        self.evidence_assessment_enabled = evidence_assessment_enabled
        self.explanation_enabled = explanation_enabled
        self.evidence_max_new_tokens = int(evidence_max_new_tokens)

    def diagnose(self, *, case_id, plan, state, snapshot, output_dir, code_decision=None, mil_probabilities=None):
        if self.mode in ("probability_fusion", "score_fusion"):
            from .probability_fusion import fuse
            return fuse(self.agent, case_id=case_id, state=state, snapshot=snapshot,
                        output_dir=output_dir, mil_probabilities=mil_probabilities, score_mode=self.mode == "score_fusion")
        active_ids = set(state.active_evidence_ids)
        # Tissue-context measurements are routing/source provenance, not
        # accepted morphology evidence. Excluding them is required both for
        # semantic correctness and to keep the Direct Chief payload bounded
        # on large slides (the context bundle can contain tens of thousands
        # of records).
        accepted_types = {"reviewer_evidence", "conch_compositional_ratio"}
        rows = [r.to_dict() for r in snapshot.records
                if r.evidence_id in active_ids
                and r.evidence_type in accepted_types
                and r.status in ("present", "absent", "uncertain", "not_evaluable", "measurement")
                and r.metadata.get("review_status", "accepted") in ("accepted", "accepted_automated", "accepted_unmapped")]
        # Keep validator-relevant semantics, persist full metadata only in Ledger.
        for row in rows:
            row['metadata'] = {k: v for k, v in row.get('metadata', {}).items() if k in (
                'protocol_id', 'evidence_group', 'mapping_status', 'review_status', 'evidence_policy', 'observation_scope')}
        subtype = [r for r in rows if r.get("metadata",{}).get("evidence_group","subtype_evidence") == "subtype_evidence"]
        dysplasia = [r for r in rows if r.get("metadata",{}).get("evidence_group") == "dysplasia_evidence"]
        accepted_ids = {r["evidence_id"] for r in rows}
        accepted_assessment_results = [
            {k: v for k, v in x.to_dict().items() if k in (
                'assessment_id', 'evidence_ids', 'feature', 'scope', 'aggregated_finding',
                'assessment_status', 'limitations')} for x in state.assessment_results
            if x.evidence_ids and any(evidence_id in accepted_ids for evidence_id in x.evidence_ids)
        ]
        ranked = [x.to_dict() for x in sorted(state.hypotheses, key=lambda h: (-h.ranking_score, h.hypothesis_id))
                  if x.hypothesis_id in state.candidate_hypothesis_ids]
        authorized = ranked[0] if ranked else {}
        readiness = dict(state.diagnostic_readiness)
        # Normalization provenance can contain one row per routing/context
        # measurement. It is persisted in Stage 5 artifacts but is not needed
        # by the explanation model; sending it would exceed the model context
        # window on large slides.
        readiness.pop("normalization", None)
        effects = [dict(x.to_dict(), evidence_id=eid) for x in state.evidence_effects
                   for eid in x.metadata.get('source_evidence_ids', (x.evidence_id,)) if eid in accepted_ids]
        unmapped = [item for item in accepted_assessment_results
                    if item.get("metadata", {}).get("diagnostic_mapping_status") == "unmapped"]
        payload = {"schema_version":"stage5_direct_explanation_v3","case_id":case_id,
                   "code_decision":{"selected_hypothesis_id":authorized.get("hypothesis_id"),
                                    "prediction_status":"available" if authorized else "unavailable",
                                    "validated_decision_status":("final" if readiness.get("diagnostic_ready") else "uncertain"),
                                    "calibrated_confidence":state.diagnostic_confidence.get("probabilities", {}).get(authorized.get("hypothesis_id"))},
                   "candidate_hypotheses":ranked,"diagnostic_readiness":readiness,
                   "subtype_evidence":{"accepted_assessment_results":accepted_assessment_results,
                                       "unmapped_free_clue_observations":unmapped},
                   "dysplasia_evidence":{"accepted_assessment_results":dysplasia,
                                         "assessment_profile": state.dysplasia_assessment.assessment_profile if state.dysplasia_assessment else None,
                                         "dysplasia_presence": state.dysplasia_assessment.dysplasia_presence if state.dysplasia_assessment else 'unassessed',
                                         "workflow_status": state.dysplasia_assessment.workflow_status if state.dysplasia_assessment else 'not_registered',
                                         "scope": 'reviewed_tissue', "grade": None, "grade_status": 'not_assessed', "extent_status": 'not_quantified',
                                         "assessment_status":getattr(state.dysplasia_assessment,"assessment_status","indeterminate") if state.dysplasia_assessment else "indeterminate"},
                   "research_policy":{"review_mode":("automated" if any(x.get("metadata", {}).get("evidence_policy") in ("automated", "model_only_research") for x in rows) else "human_review"),
                                      "human_reviewed":not any(x.get("metadata", {}).get("evidence_policy") in ("automated", "model_only_research") for x in rows)},
                   "active_accepted_evidence":subtype,"evidence_effects":effects}
        from .target_assessment import fusion_inputs
        target_inputs,target_limits=fusion_inputs(state)
        payload['neutral_target_assessments']=target_inputs
        payload['neutral_target_limits']=target_limits
        payload['neutral_target_consumption_policy']='Typed text assessments only; review/insufficient/conflict entries are limitations only, never scored or negative. Existing code decision remains authorized in explanation mode.'
        # Explanation mode preserves the code diagnosis; neutral assessments
        # are additional typed research context, never numeric EvidenceEffects.
        if code_decision is not None:
            payload["code_decision"] = code_decision
        from .consistency import review_consistency
        payload["consistency_review"] = review_consistency(state, snapshot, review_policy=payload["research_policy"]["review_mode"])
        payload["subtype_dysplasia_consistency"] = payload["consistency_review"]
        from .audit import build_contribution_audit
        audit = build_contribution_audit(state, snapshot, source_run_id=case_id,
                                         ranking_policy_hash=state.diagnostic_readiness.get("policy_sha256"),
                                         review_policy=payload["research_policy"]["review_mode"])
        payload["contribution_audit_ref"] = str(Path(output_dir) / "stage5" / "contribution_audit.json")
        payload["ranking_attribution"] = audit["ranking_attribution"]
        raw, generation_status = self.agent.call(payload, case_id=case_id, output_dir=output_dir)
        if generation_status == "validation_failed":
            result = raw
        elif generation_status != "generated":
            result = {"explanation_status":generation_status,"rationale":None,"claims":[],"supporting_evidence_ids":[],"conflicting_evidence_ids":[],"unresolved_questions":[raw.get("error","generation failed")],"review_flags":[],"validation_failures":[]}
        else:
            result = self.validator.validate(raw, payload=payload)
        result["consistency_review"] = payload["consistency_review"]
        result["ranking_attribution"] = payload["ranking_attribution"]
        result['input_target_assessment_ids']=[r['assessment_id'] for r in target_inputs]
        result.update({"authorized_hypothesis_id":authorized.get("hypothesis_id"),"prompt_hash":self.agent.prompt_hash,"input_evidence_ids":[x["evidence_id"] for x in rows]})
        Path(output_dir, "stage5_chief", "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

__all__ = ["DeepSeekDirectChiefAgent", "DeepSeekChiefValidator", "DeepSeekStage5Diagnosis"]

