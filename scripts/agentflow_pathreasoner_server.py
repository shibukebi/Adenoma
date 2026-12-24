"""Local serialized PathReasoner service; one model load, fresh messages per image."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

from agentflow_pathreasoner_single_runner import load_engine, run_payload


def create_app(payload, output_root):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class GenerationRequest(BaseModel):
        payload: dict
        output_dir: str

    app = FastAPI()
    lock = threading.Lock()
    started = time.monotonic()
    engine = load_engine(payload)
    loading_seconds = time.monotonic() - started
    engine['backbone'].engine.model.eval()
    root = Path(output_root).resolve()
    completed = 0

    @app.get('/health')
    def health():
        return dict(status='ready', pid=os.getpid(), model_load_count=1,
                    completed_requests=completed, loading_seconds=loading_seconds,
                    device=str(engine['model'].device), model_identity=engine['identity'],
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), input_modes=['single_image','mcq_roi_context_v1'])

    @app.post('/generate')
    def generate(request: GenerationRequest):
        nonlocal completed
        destination = Path(request.output_dir).resolve()
        if not destination.is_relative_to(root):
            raise HTTPException(400, 'Output must be inside configured run root')
        if (request.payload.get('model_id') != payload['model_id']
                or request.payload.get('adapter_path') != payload['adapter_path']):
            raise HTTPException(400, 'Request model/adapter differs from resident model')
        with lock:
            try:
                run_payload(request.payload, destination, engine)
            except Exception as exc:
                raise HTTPException(500, str(exc)) from exc
            completed += 1
        return dict(status='completed', model_load_count=1, completed_requests=completed)

    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--port', type=int, default=18211)
    args = parser.parse_args()
    app = create_app(json.loads(Path(args.payload).read_text()), args.output_root)
    uvicorn.run(app, host='127.0.0.1', port=args.port, workers=1)


if __name__ == '__main__':
    main()
