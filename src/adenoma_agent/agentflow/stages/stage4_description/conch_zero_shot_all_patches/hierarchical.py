from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Frozen hierarchical measurement, shared by runtime and tool execution."""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from adenoma_agent.architecture_baselines.hierarchical import softmax, HIERARCHICAL_VERSION, is_compatible_ratio_components

PROTOCOL = HIERARCHICAL_VERSION
SCHEMA = "agentflow_hierarchical_composition_v1"
LABELS = ("serrated", "tubular", "villous")
TEMPLATES = ("a histopathology image of CLASSNAME.", "a hematoxylin and eosin stained colorectal tissue tile showing CLASSNAME.", "a pathology patch containing CLASSNAME.", "a cropped whole slide image region with CLASSNAME.")
SERRATED = ("Colorectal mucosa with saw-toothed epithelial infolding along glandular lumina", "Colorectal glandular architecture with serrated luminal contours and epithelial infolding", "Colorectal mucosa with complex slit-like serrated epithelial folds and villiform projections", "Colorectal serrated epithelium forming elongated filiform or villiform projections")
WEIGHTS = "40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c"
IDENTITY = dict(protocol_id=PROTOCOL, schema_version=SCHEMA, threshold=0.85, comparison=">=", weights_sha256=WEIGHTS, preprocessing="official CONCH preprocess; RGB; conch_ViT-B-16", prototype_config_sha256=hashlib.sha256(json.dumps([TEMPLATES,SERRATED],sort_keys=True).encode()).hexdigest())

def resolve_protocol(components):
    if not is_compatible_ratio_components(components):
        raise ValueError("Unsupported ratio target for frozen architecture protocol")
    return PROTOCOL

@dataclass(frozen=True)
class HierarchicalResult:
    payload: dict
    @property
    def provenance(self): return self.payload["provenance"]
    @property
    def clue_id(self): return self.payload["clue_id"]
    @property
    def predictions(self): return self.payload["predictions"]
    @property
    def counts(self): return self.payload["counts"]
    @property
    def proportions(self): return self.payload["proportions_all_classified"]
    @property
    def coverage(self): return self.payload["coverage"]
    def to_dict(self): return dict(self.payload)

def measure(patches, scorer, *, clue_id, provenance=None):
    prepared_coverage = dict(getattr(patches, "coverage", {}))
    patches = tuple(patches)
    predictions, failures = [], []
    gate_ok = conventional = sub_ok = 0
    for patch in patches:
        patch = dict(patch)
        phase = "gate"
        try:
            if patch.get('preparation_failure'):
                phase = 'preparation'
                raise ValueError(patch['preparation_failure'])
            path = Path(patch.get('image_path', ''))
            if path.is_file():
                patch['image_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            scores = scorer.gate(patch)
            p = softmax([scores["s_villous"], scores["s_tubular"], scores["s_serrated"]], scores["logit_scale"])[2]
            if not math.isfinite(p) or not 0 <= p <= 1: raise ValueError("Invalid gate score")
            gate_ok += 1
            gate = "serrated" if p >= 0.85 else "conventional"
            label = "serrated"
            if gate == "conventional":
                conventional += 1
                phase = "conventional_classifier"
                label = scorer.conventional(patch, scores)
                if label not in ("tubular", "villous"): raise ValueError("Invalid conventional prediction")
                sub_ok += 1
            predictions.append(dict(patch, classification_status="classified", p_serrated=p, gate_label=gate, architecture_label=label))
        except L1ValidationError:raise
        except Exception as exc:
            failures.append(dict(patch_id=patch["patch_id"], failure_stage=phase, reason=str(exc), source=dict(patch)))
    counts = {k: sum(r["architecture_label"] == k for r in predictions) for k in LABELS}
    n, nc = len(predictions), counts["tubular"]+counts["villous"]
    coverage = dict(source_patch_count=patches[0].get("qc_total_count",len(patches)) if patches else 0, input_patch_count=len(patches), qc_pass_count=patches[0].get("qc_pass_count",len(patches)) if patches else 0, qc_excluded_count=patches[0].get("qc_excluded_count",0) if patches else 0, gate_success_count=gate_ok, gate_failure_count=len(patches)-gate_ok, gate_conventional_count=conventional, conventional_success_count=sub_ok, conventional_failure_count=conventional-sub_ok, classified_patch_count=n, status="partial" if failures else "complete", area_weighted=False)
    coverage.update(prepared_coverage)
    provenance = dict(provenance or {}, execution_backend='local_frozen_conch')
    payload = dict(protocol_id=PROTOCOL, schema_version=SCHEMA, clue_id=clue_id, assessment_type="COMPOSITIONAL_RATIO", target_components=list(LABELS), predictions=predictions, failures=failures, counts=counts, proportions_all_classified={k:v/n for k,v in counts.items()} if n else {}, conventional_composition_status="measured" if nc else "not_applicable", conventional_denominator=nc, measurement_status="measured" if n else "no_valid_measurement", diagnostic_scoring_status="unmapped", measurement_basis="patch_count_fraction", coverage=coverage, provenance=dict(provenance or {}, **IDENTITY))
    if nc: payload["conventional_internal_proportions"]={k:counts[k]/nc for k in ("tubular","villous")}
    return HierarchicalResult(payload)

class FrozenScorer:
    """Lazy model load; checkpoint is verified before inference."""
    def __init__(self, checkpoint="shared/models/CONCH/pytorch_model.bin", device="cuda:0"):
        self.checkpoint, self.device = checkpoint, device
        self.model = None
    def gate(self, patch):
        import torch
        import torch.nn.functional as F
        from PIL import Image
        if self.model is None:
            path=Path(self.checkpoint)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != WEIGHTS: raise ValueError("Frozen CONCH checkpoint hash mismatch")
            from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
            model,preprocess=create_model_from_pretrained("conch_ViT-B-16",str(path),device=self.device)
            model.eval()
            # Reuse the experiment's exact tokenization and prototype implementation.
            tok=get_tokenizer()
            prompts=[[t.replace("CLASSNAME",label) for t in TEMPLATES] for label in ("villous_architecture","tubular_architecture")]+[SERRATED]
            prototypes=torch.stack([prototype(model,tok,texts,torch,F,self.device) for texts in prompts],dim=1)
            self.model, self.preprocess, self.prototypes = model, preprocess, prototypes
        with torch.inference_mode(), Image.open(patch["image_path"]) as image:
            x=self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            s=(self.model.encode_image(x,proj_contrast=True,normalize=True).float() @ self.prototypes)[0].tolist()
        return dict(s_villous=s[0],s_tubular=s[1],s_serrated=s[2],logit_scale=float(self.model.logit_scale.exp().detach().cpu().item()))
    def conventional(self, patch, scores):
        return "tubular" if scores["s_tubular"] > scores["s_villous"] else "villous"

def tokenize(tokenizer, texts, torch, functional):
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None and hasattr(tokenizer, "token_to_id"):
        pad = tokenizer.token_to_id("<pad>")
    if pad is None:
        pad = 0
    if callable(tokenizer):
        try:
            encoded = tokenizer(
                list(texts), max_length=127, add_special_tokens=True,
                truncation=True, padding="max_length", return_tensors="pt",
            )
            return functional.pad(encoded["input_ids"], (0, 1), value=pad)
        except Exception:
            pass
    if hasattr(tokenizer, "batch_encode_plus"):
        encoded = tokenizer.batch_encode_plus(
            list(texts), max_length=127, add_special_tokens=True,
            return_token_type_ids=False, truncation=True,
            padding="max_length", return_tensors="pt",
        )
        return functional.pad(encoded["input_ids"], (0, 1), value=pad)
    if hasattr(tokenizer, "encode_batch"):
        rows = []
        for encoding in tokenizer.encode_batch(list(texts)):
            ids = list(getattr(encoding, "ids", encoding))[:127]
            rows.append(ids + [pad] * max(0, 127 - len(ids)) + [pad])
        return torch.tensor(rows, dtype=torch.long)
    raise RuntimeError("Unsupported CONCH tokenizer")


def prototype(model, tokenizer, prompts, torch, functional, device):
    ids = tokenize(tokenizer, prompts, torch, functional).to(device)
    with torch.inference_mode():
        features = model.encode_text(ids).float()
        features = functional.normalize(features, dim=-1)
        return functional.normalize(features.mean(dim=0), dim=-1)



def validate_measurement(payload,validation_mode='strict'):
    if validation_mode=='research' or payload.get('auxiliary_research'):
        from adenoma_agent.agentflow.contracts.validation import L1ValidationError
        rows=payload.get('predictions') or []
        for row in rows:
            if not row.get('patch_id'):raise L1ValidationError('Auxiliary prediction has no patch identity')
            for key in ('p_serrated',):
                value=row.get(key)
                if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1):raise L1ValidationError('Nonfinite auxiliary measurement')
        payload['auxiliary_research']=True
        payload.setdefault('validation_warnings',[])
        if not rows:
            payload['measurement_status']='no_valid_measurement'
            payload['validation_warnings'].append(dict(code='auxiliary_measurement_skipped'))
            return
        # Missing summaries can be derived only from actual classified records.
        valid=[row for row in rows if row.get('architecture_label') in LABELS]
        if len(valid)!=len(rows):payload['validation_warnings'].append(dict(code='partial_auxiliary_measurement',omitted=len(rows)-len(valid)))
        payload['predictions']=valid
        payload.setdefault('provenance',{})
        payload['coverage']=dict(payload.get('coverage') or {},classified_patch_count=len(valid))
        counts={label:sum(row['architecture_label']==label for row in valid) for label in LABELS}
        payload['counts']=counts
        payload['proportions_all_classified']={k:v/len(valid) for k,v in counts.items()} if valid else {}
        payload['measurement_status']='measured' if valid else 'no_valid_measurement'
        return

    """Validate persisted measurements before ledger admission or cache reuse."""
    def require(condition, message):
        if not condition:
            raise ValueError('Invalid hierarchical measurement: ' + message)
    require(payload.get('protocol_id') == PROTOCOL and payload.get('schema_version') == SCHEMA, 'protocol/schema')
    require(all(payload.get('provenance', {}).get(k) == v for k,v in IDENTITY.items()), 'frozen provenance')
    require(payload.get('measurement_basis') == 'patch_count_fraction', 'measurement basis')
    require(payload.get('diagnostic_scoring_status') == 'unmapped', 'scoring status')
    rows, failures = payload.get('predictions'), payload.get('failures')
    require(isinstance(rows, (list,tuple)) and isinstance(failures, (list,tuple)), 'records')
    ids = []
    for row in rows:
        ids.append((str(row.get('slide_id') or ''), row.get('patch_id')))
        label, p = row.get('architecture_label'), row.get('p_serrated')
        require(row.get('classification_status') == 'classified' and label in LABELS, 'label/status')
        require(type(p) in (int,float) and math.isfinite(p) and 0 <= p <= 1, 'gate score')
        require((p >= .85 and row.get('gate_label') == 'serrated' and label == 'serrated') or
                (p < .85 and row.get('gate_label') == 'conventional' and label in ('tubular','villous')), 'gate routing')
    for failure in failures:
        ids.append((str(failure.get('source', {}).get('slide_id') or ''), failure.get('patch_id')))
        require(failure.get('failure_stage') in ('preparation','gate','conventional_classifier') and bool(failure.get('reason')), 'failure')
    require(all(isinstance(x[1],str) and x[1] for x in ids) and len(set(ids)) == len(ids), 'patch identity')
    counts = {k:sum(row['architecture_label']==k for row in rows) for k in LABELS}
    require(payload.get('counts') == counts and all(type(v) is int for v in payload['counts'].values()), 'counts')
    n, nc = len(rows), counts['tubular']+counts['villous']
    def fractions(actual, expected):
        require(isinstance(actual,dict) and set(actual)==set(expected), 'fraction keys')
        require(all(type(actual[k]) in (int,float) and math.isfinite(actual[k]) and abs(actual[k]-v)<1e-12 for k,v in expected.items()), 'fractions')
    fractions(payload.get('proportions_all_classified'), {k:v/n for k,v in counts.items()} if n else {})
    require(payload.get('conventional_denominator') == nc, 'conventional denominator')
    require(payload.get('conventional_composition_status') == ('measured' if nc else 'not_applicable'), 'conventional status')
    if nc:
        fractions(payload.get('conventional_internal_proportions'), {k:counts[k]/nc for k in ('tubular','villous')})
    else:
        require('conventional_internal_proportions' not in payload, 'inapplicable fraction')
    require(payload.get('measurement_status') == ('measured' if n else 'no_valid_measurement'), 'measurement status')
    c = payload.get('coverage', {})
    for key in ('source_patch_count','input_patch_count','qc_pass_count','qc_excluded_count','gate_success_count','gate_failure_count','gate_conventional_count','conventional_success_count','conventional_failure_count','classified_patch_count'):
        require(type(c.get(key)) is int and c[key]>=0, 'coverage '+key)
    sub_fail = sum(x['failure_stage']=='conventional_classifier' for x in failures)
    require(c['classified_patch_count']==n and c['input_patch_count']==len(ids), 'coverage denominator')
    require(c['qc_pass_count']==len(ids) and c['source_patch_count']==c['qc_pass_count']+c['qc_excluded_count'], 'QC coverage')
    require(c['gate_success_count']==n+sub_fail and c['gate_failure_count']==len(failures)-sub_fail, 'gate coverage')
    require(c['gate_conventional_count']==nc+sub_fail and c['conventional_success_count']==nc and c['conventional_failure_count']==sub_fail, 'subclassifier coverage')
    require(c.get('status')==('partial' if failures else 'complete'), 'coverage status')
