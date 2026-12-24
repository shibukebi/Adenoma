"""Use the resident PathReasoner service without loading another model."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4


class ResidentSerialSectionVLM:
    def __init__(self, endpoint=None, model_id=None, adapter_path=None, max_new_tokens=1600):
        root=Path(__file__).resolve().parents[5]
        self.endpoint=endpoint or os.environ.get('AGENTFLOW_PATHREASONER_URL','http://127.0.0.1:18211')
        repository = (root / 'projects').resolve().parent
        self.model_id=str(model_id or repository/'models/Qwen2.5-VL-7B-Instruct')
        self.adapter_path=str(adapter_path or repository/'shared/models/PathReasoner-R1')
        self.max_new_tokens=max_new_tokens

    @property
    def identity(self):
        files = {}
        for root, name in ((self.model_id, 'config.json'), (self.model_id, 'model.safetensors.index.json'),
                           (self.adapter_path, 'adapter_config.json'), (self.adapter_path, 'adapter_model.safetensors')):
            path = Path(root) / name
            if path.exists():
                stat = path.stat(); files[str(path)] = [stat.st_size, stat.st_mtime_ns]
        return dict(files=files, endpoint=self.endpoint,model_id=self.model_id,adapter_path=self.adapter_path,
                    max_new_tokens=self.max_new_tokens,protocol='resident_system_prompt_v1')

    def __call__(self,image,prompt,cache):
        destination=Path(cache).resolve()/('vlm_'+uuid4().hex)
        payload=dict(model_id=self.model_id,adapter_path=self.adapter_path,
            model_version='pathreasoner-r1-qwen2.5-vl-7b-lora-v1',system_prompt=prompt,
            max_new_tokens=self.max_new_tokens,samples=[dict(image_path=str(image.resolve()),
            image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),magnification=1.0)])
        request=Request(self.endpoint.rstrip('/')+'/generate',data=json.dumps(dict(payload=payload,
            output_dir=str(destination))).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=1800) as response:
            result=json.load(response)
        if result.get('status')!='completed':
            raise RuntimeError(str(result))
        audit=json.loads((destination/'sample_000/multimodal_audit.json').read_text())
        if audit.get('status')!='verified':
            raise RuntimeError(audit.get('error','unverified VLM generation'))
        return (destination/'sample_000/model_output.txt').read_text()


class ResponsesSerialSectionVLM:
    """Image selection through a configured Responses API; credentials stay in memory."""

    def __init__(self, endpoint=None, model_id='gpt-6.1-sol', api_key_env='OPENAI_API_KEY',
                 api_key_file=None, codex_config_dir=None, max_output_tokens=6000,
                 reasoning_effort='medium', timeout_seconds=600):
        self.api_key = os.environ.get(api_key_env, '')
        if codex_config_dir:
            directory = Path(codex_config_dir).expanduser()
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib
            config = tomllib.loads((directory / 'config.toml').read_text())
            provider = config['model_providers'][config['model_provider']]
            endpoint = endpoint or provider['base_url']
            if not self.api_key:
                self.api_key = json.loads((directory / 'auth.json').read_text()).get('OPENAI_API_KEY', '')
        if api_key_file:
            self.api_key = Path(api_key_file).expanduser().read_text().strip()
        if not self.api_key:
            raise ValueError('Responses API credential is unavailable')
        if not endpoint:
            raise ValueError('Responses API endpoint is required')
        self.endpoint = endpoint.rstrip('/')
        self.model_id = model_id
        self.max_output_tokens = int(max_output_tokens)
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = timeout_seconds

    @property
    def identity(self):
        return dict(backend='responses', endpoint=self.endpoint, model_id=self.model_id,
                    max_output_tokens=self.max_output_tokens, reasoning_effort=self.reasoning_effort,
                    protocol='serial_section_responses_json_schema_v3')

    def __call__(self, image, prompt, cache):
        import base64
        import requests
        from .serial_sections import save_json
        destination = Path(cache) / ('responses_' + uuid4().hex)
        destination.mkdir(parents=True)
        schema = dict(type='object', additionalProperties=False,
            required=['has_serial_sections', 'groups', 'keep_ids', 'discard_ids', 'reason'], properties={
                'has_serial_sections': dict(type='boolean'),
                'groups': dict(type='array', items=dict(type='array', items=dict(type='integer'))),
                'keep_ids': dict(type='array', items=dict(type='integer')),
                'discard_ids': dict(type='array', items=dict(type='integer')),
                'reason': dict(type='string')})
        payload = dict(model=self.model_id, store=False, instructions=prompt,
            input=[dict(role='user', content=[
                dict(type='input_text', text='先判断整片是否真的存在连续切片。独立组织各自保留，不强凑阵列；仅面积相差不超过2倍且轮廓/内部构型高度一致的组织可以合组。非组织伪影放入discard_ids。'),
                dict(type='input_image', detail='high', image_url='data:image/png;base64,' +
                     base64.b64encode(Path(image).read_bytes()).decode('ascii'))])],
            max_output_tokens=self.max_output_tokens,
            reasoning=dict(effort=self.reasoning_effort),
            text=dict(format=dict(type='json_schema', name='serial_section_selection', strict=True, schema=schema)))
        # Record prompt and image provenance without duplicating base64 data or authorization.
        save_json(destination / 'request.json', dict(**self.identity, instructions=prompt,
            image_path=str(Path(image).resolve()), image_sha256=hashlib.sha256(Path(image).read_bytes()).hexdigest(),
            image_detail='high', output_schema=schema, store=False))
        response = requests.post(self.endpoint + '/responses', json=payload,
            headers={'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'},
            timeout=self.timeout_seconds, allow_redirects=False)
        if response.status_code != 200:
            save_json(destination / 'error.json', dict(http_status=response.status_code,
                request_id=response.headers.get('x-request-id')))
            raise RuntimeError('Responses API returned HTTP %s' % response.status_code)
        result = response.json()
        save_json(destination / 'response.json', result)
        actual_model = result.get('model', '')
        if actual_model != self.model_id and not actual_model.startswith(self.model_id + '-'):
            raise ValueError('Responses model identity mismatch: ' + str(actual_model))
        if result.get('status') != 'completed':
            raise ValueError('Responses generation not completed: ' + str(result.get('status')))
        raw = ''.join(content.get('text', '') for output in result.get('output', [])
                      if output.get('type') == 'message' for content in output.get('content', [])
                      if content.get('type') == 'output_text')
        (destination / 'model_output.txt').write_text(raw)
        if not raw.strip():
            raise ValueError('Responses API returned no output text')
        return raw


def build_serial_section_vlm(config=None):
    config = dict(config or {})
    backend = config.pop('backend', 'resident')
    try:
        if backend == 'responses':
            return ResponsesSerialSectionVLM(**config)
        if backend == 'resident':
            return ResidentSerialSectionVLM(**config)
        raise ValueError('Unsupported serial-section VLM backend: ' + str(backend))
    except (OSError, KeyError, ValueError, ImportError) as exc:
        return UnavailableSerialSectionVLM(str(exc), dict(backend=backend,
            model_id=config.get('model_id'), endpoint=config.get('endpoint')))



class UnavailableSerialSectionVLM:
    """Defer backend setup failures to deduplicate's conservative fallback."""
    def __init__(self, reason, identity):
        self.reason = reason
        self.identity = dict(identity, availability='unavailable')

    def __call__(self, *args):
        raise RuntimeError(self.reason)
