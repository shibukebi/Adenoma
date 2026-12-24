"""Prepare local pure-LoRA checkpoints and verify their serving weights.

Original model assets are read-only. A checkpoint containing the in-memory
adapter name is exported to a separate PEFT-compatible cache directory.
"""

import hashlib
import json
import re
import tempfile
from pathlib import Path


DEFAULT_ADAPTER_CACHE = (
    Path(__file__).resolve().parents[2]
    / "projects/agentflow/artifacts/model_adapters"
)
_LORA_KEY = re.compile(r"^(.*\.lora_[AB])(?:\.default)?\.weight$")


class AdapterValidationError(RuntimeError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint(adapter_dir):
    root = Path(adapter_dir).expanduser().resolve()
    config_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise AdapterValidationError("Local adapter requires adapter_config.json and adapter_model.safetensors: " + str(root))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or config.get("modules_to_save"):
        raise AdapterValidationError("Serving weight verification currently supports pure LoRA adapters only")
    return root, config_path, weights_path


def normalized_lora_key(key):
    match = _LORA_KEY.fullmatch(key)
    if match is None:
        raise AdapterValidationError("Unsupported LoRA checkpoint tensor name: " + str(key))
    return match.group(1) + ".weight"


def prepare_lora_adapter(adapter_dir, cache_root=None):
    """Return (effective_directory, preparation_metadata), preserving values."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root, config_path, weights_path = _checkpoint(adapter_dir)
    source_hash, config_hash = _sha256(weights_path), _sha256(config_path)
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    if not keys:
        raise AdapterValidationError("LoRA checkpoint contains no tensors")
    key_map = {key: normalized_lora_key(key) for key in keys}
    if len(set(key_map.values())) != len(keys):
        raise AdapterValidationError("LoRA normalization would collide with an existing tensor name")
    report = {
        "schema_version": "lora_preparation_v1",
        "source_adapter_path": str(root),
        "source_checkpoint_sha256": source_hash,
        "source_config_sha256": config_hash,
        "tensor_count": len(keys),
        "renamed_tensor_count": sum(key != value for key, value in key_map.items()),
    }
    if report["renamed_tensor_count"] == 0:
        return root, dict(report, effective_adapter_path=str(root), checkpoint_sha256=source_hash)

    cache = Path(cache_root or DEFAULT_ADAPTER_CACHE).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256((source_hash + config_hash).encode("ascii")).hexdigest()
    destination = cache / (root.name + "_peft_" + identity[:20])
    manifest_path = destination / "adapter_preparation.json"
    if destination.exists():
        if not manifest_path.is_file():
            raise AdapterValidationError("Existing normalized adapter has no preparation manifest")
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (saved.get("source_checkpoint_sha256") != source_hash
                or saved.get("source_config_sha256") != config_hash
                or _sha256(destination / "adapter_model.safetensors") != saved.get("checkpoint_sha256")
                or _sha256(destination / "adapter_config.json") != config_hash):
            raise AdapterValidationError("Normalized adapter provenance or checksum differs from its manifest")
        return destination, saved

    tensors = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        for key, normalized in key_map.items():
            tensor = handle.get_tensor(key)
            if not torch.is_floating_point(tensor) or tensor.ndim != 2 or not bool(torch.isfinite(tensor).all()):
                raise AdapterValidationError("LoRA weights must be finite floating-point matrices: " + key)
            tensors[normalized] = tensor
    # Build a new directory atomically. Never rewrite the original checkpoint.
    with tempfile.TemporaryDirectory(prefix=".lora-", dir=str(cache)) as temporary:
        staging = Path(temporary) / "adapter"
        staging.mkdir()
        (staging / "adapter_config.json").write_bytes(config_path.read_bytes())
        save_file(tensors, str(staging / "adapter_model.safetensors"), metadata={"format": "pt"})
        with safe_open(str(staging / "adapter_model.safetensors"), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(tensors):
                raise AdapterValidationError("Normalized checkpoint lost or added tensor names")
            if any(not torch.equal(handle.get_tensor(key), tensor) for key, tensor in tensors.items()):
                raise AdapterValidationError("LoRA tensor values changed during export")
        report.update(
            effective_adapter_path=str(destination),
            checkpoint_sha256=_sha256(staging / "adapter_model.safetensors"),
            tensor_values_preserved=True,
        )
        (staging / "adapter_preparation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        if _sha256(weights_path) != source_hash or _sha256(config_path) != config_hash:
            raise AdapterValidationError("Source adapter changed during normalization")
        try:
            staging.rename(destination)
        except FileExistsError:
            # Another process may have prepared the same immutable cache.
            return prepare_lora_adapter(root, cache)
    return destination, report


def verify_loaded_lora(model, adapter_dir, adapter_name="default"):
    """Read back every loaded adapter tensor; fail before serving on mismatch."""
    import torch
    from safetensors import safe_open

    root, _config_path, weights_path = _checkpoint(adapter_dir)
    active = getattr(model, "active_adapters", None)
    if isinstance(active, str):
        active = [active]
    if active is None or adapter_name not in active:
        raise AdapterValidationError("Requested LoRA adapter is not active")
    parameters = dict(model.named_parameters())
    actual_keys = {key for key in parameters if ".lora_" in key and key.endswith("." + adapter_name + ".weight")}
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        expected = {}
        for key in handle.keys():
            if normalized_lora_key(key) != key:
                raise AdapterValidationError("LoRA checkpoint still contains an adapter name; normalize it before loading")
            loaded_key = key[:-len(".weight")] + "." + adapter_name + ".weight"
            expected[loaded_key] = key
        missing, unexpected = set(expected) - actual_keys, actual_keys - set(expected)
        if not expected or missing or unexpected:
            raise AdapterValidationError("LoRA tensor-name mismatch: missing={0}, unexpected={1}".format(sorted(missing), sorted(unexpected)))
        nonzero_b = 0
        for loaded_key, saved_key in expected.items():
            parameter = parameters[loaded_key]
            if parameter.is_meta:
                raise AdapterValidationError("LoRA parameter is still on meta device: " + loaded_key)
            checkpoint_tensor = handle.get_tensor(saved_key)
            actual = parameter.detach().cpu()
            if (actual.shape != checkpoint_tensor.shape or not bool(torch.isfinite(actual).all())
                    or not torch.equal(actual, checkpoint_tensor.to(dtype=actual.dtype))):
                raise AdapterValidationError("Loaded LoRA values differ from checkpoint: " + loaded_key)
            if ".lora_B." in loaded_key and bool(torch.count_nonzero(actual)):
                nonzero_b += 1
    if nonzero_b == 0:
        raise AdapterValidationError("All loaded LoRA B matrices are zero; trained adapter effect is unavailable")
    enabled_layers = 0
    for module in model.modules():
        if hasattr(module, "lora_A") and adapter_name in module.lora_A:
            if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
                raise AdapterValidationError("LoRA layer is disabled or merged outside the verified path")
            enabled_layers += 1
    if enabled_layers != len(expected) // 2:
        raise AdapterValidationError("Loaded LoRA layer count does not match checkpoint")
    return {
        "schema_version": "lora_serving_validation_v1", "status": "verified",
        "adapter_path": str(root), "adapter_name": adapter_name,
        "checkpoint_sha256": _sha256(weights_path),
        "expected_tensors": len(expected), "verified_tensors": len(expected),
        "missing_keys": [], "unexpected_keys": [], "mismatched_values": [],
        "nonzero_b_matrices": nonzero_b, "enabled_layers": enabled_layers,
        "all_tensor_values_match": True,
    }
