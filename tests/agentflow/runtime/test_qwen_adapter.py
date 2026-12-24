import tempfile
import unittest
import warnings
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from adenoma_agent.qwen_adapter import (
    AdapterValidationError, prepare_lora_adapter, verify_loaded_lora,
)


def base_model():
    return LlamaForCausalLM(LlamaConfig(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=16,
    ))


def checkpoint(directory):
    source = Path(directory) / "original"
    source.mkdir()
    model = get_peft_model(base_model(), LoraConfig(
        r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    weights = {}
    with torch.no_grad():
        for index, (key, parameter) in enumerate(model.named_parameters()):
            if ".lora_" in key:
                parameter.fill_((index + 1) / 100.0)
                weights[key] = parameter.detach().clone()
    model.peft_config["default"].save_pretrained(source)
    save_file(weights, str(source / "adapter_model.safetensors"))
    return source, weights


class QwenAdapterTest(unittest.TestCase):
    def test_real_peft_missing_weight_failure_is_fixed_without_value_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            source, original = checkpoint(directory)
            source_bytes = (source / "adapter_model.safetensors").read_bytes()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                PeftModel.from_pretrained(base_model(), source)
            self.assertTrue(any("missing adapter keys" in str(w.message) for w in caught))
            effective, report = prepare_lora_adapter(source, Path(directory) / "cache")
            self.assertNotEqual(effective, source)
            self.assertEqual(report["renamed_tensor_count"], 4)
            self.assertEqual((source / "adapter_model.safetensors").read_bytes(), source_bytes)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = PeftModel.from_pretrained(base_model(), effective)
            self.assertFalse(any("missing adapter keys" in str(w.message) for w in caught))
            validation = verify_loaded_lora(loaded, effective)
            self.assertEqual(validation["verified_tensors"], 4)
            self.assertEqual(validation["nonzero_b_matrices"], 2)
            for key, value in original.items():
                self.assertTrue(torch.equal(dict(loaded.named_parameters())[key], value))
            # This model exercises generation's real projection layers: the
            # trained LoRA path must affect logits relative to disabling it.
            loaded.eval()
            tokens = torch.tensor([[1, 2, 3]])
            with torch.no_grad():
                enabled = loaded(tokens).logits
                with loaded.disable_adapter():
                    disabled = loaded(tokens).logits
            self.assertFalse(torch.equal(enabled, disabled))

    def test_verified_cache_is_reused_and_corrupted_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, _ = checkpoint(directory)
            cache = Path(directory) / "cache"
            effective, report = prepare_lora_adapter(source, cache)
            self.assertEqual(prepare_lora_adapter(source, cache), (effective, report))
            with (effective / "adapter_model.safetensors").open("ab") as handle:
                handle.write(b"corrupt")
            with self.assertRaisesRegex(AdapterValidationError, "checksum"):
                prepare_lora_adapter(source, cache)

    def test_loaded_weight_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, _ = checkpoint(directory)
            effective, _ = prepare_lora_adapter(source, Path(directory) / "cache")
            model = PeftModel.from_pretrained(base_model(), effective)
            with torch.no_grad():
                next(parameter for key, parameter in model.named_parameters() if ".lora_B." in key).add_(1)
            with self.assertRaisesRegex(AdapterValidationError, "values differ"):
                verify_loaded_lora(model, effective)

    def test_disabled_adapter_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, _ = checkpoint(directory)
            effective, _ = prepare_lora_adapter(source, Path(directory) / "cache")
            model = PeftModel.from_pretrained(base_model(), effective)
            with model.disable_adapter(), self.assertRaisesRegex(AdapterValidationError, "disabled"):
                verify_loaded_lora(model, effective)

    def test_colliding_tensor_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, weights = checkpoint(directory)
            key = next(iter(weights))
            weights[key.replace(".default.weight", ".weight")] = weights[key]
            save_file({k: v.clone() for k, v in weights.items()}, str(source / "adapter_model.safetensors"))
            with self.assertRaisesRegex(AdapterValidationError, "collide"):
                prepare_lora_adapter(source, Path(directory) / "cache")

    def test_nonfinite_weight_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, weights = checkpoint(directory)
            weights[next(iter(weights))][0, 0] = float("nan")
            save_file(weights, str(source / "adapter_model.safetensors"))
            with self.assertRaisesRegex(AdapterValidationError, "finite"):
                prepare_lora_adapter(source, Path(directory) / "cache")

    def test_standard_checkpoint_needs_no_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            source, weights = checkpoint(directory)
            standard = {k.replace(".default.weight", ".weight"): v for k, v in weights.items()}
            save_file(standard, str(source / "adapter_model.safetensors"))
            effective, report = prepare_lora_adapter(source, Path(directory) / "cache")
            self.assertEqual(effective, source)
            self.assertEqual(report["renamed_tensor_count"], 0)


if __name__ == "__main__":
    unittest.main()
