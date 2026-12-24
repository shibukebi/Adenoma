"""Persist generation attempts without replacing provider response artifacts."""
import hashlib
import json
from dataclasses import asdict, is_dataclass

def save_request(directory, messages, config):
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
    (directory / 'request.json').write_text(json.dumps({'messages': messages,
        'messages_sha256': hashlib.sha256(encoded).hexdigest(),
        'generation_config': config}, ensure_ascii=False, indent=2), encoding='utf-8')

def save_completion(directory, completion):
    value = asdict(completion) if is_dataclass(completion) else {
        key: getattr(completion, key, None) for key in
        ('raw_text', 'usage', 'finish_reason', 'model_id', 'model_version', 'metadata')}
    value['response_sha256'] = hashlib.sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()
    (directory / 'completion.json').write_text(json.dumps(value, default=str, indent=2), encoding='utf-8')
