from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download


LEGACY_CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE = "speecht5_official_base_hf_aligned_shared_backbone"
CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE = "speecht5_official_base_hf_aligned_module_bundle"
CONVERTED_OFFICIAL_BASE_METADATA_FILENAME = "metadata.json"
CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES = {
    "shared_wrapped_encoder": "shared_wrapped_encoder.pt",
    "shared_wrapped_decoder": "shared_wrapped_decoder.pt",
    "speech_encoder_prenet": "speech_encoder_prenet.pt",
    "text_encoder_prenet": "text_encoder_prenet.pt",
    "text_decoder_prenet": "text_decoder_prenet.pt",
    "text_decoder_postnet": "text_decoder_postnet.pt",
    "speech_decoder_prenet": "speech_decoder_prenet.pt",
    "speech_decoder_postnet": "speech_decoder_postnet.pt",
}
CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME = CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES["shared_wrapped_encoder"]
CONVERTED_OFFICIAL_BASE_DECODER_FILENAME = CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES["shared_wrapped_decoder"]
CONVERTED_OFFICIAL_BASE_SHARED_BACKBONE_COMPONENTS = (
    "shared_wrapped_encoder",
    "shared_wrapped_decoder",
)
CONVERTED_OFFICIAL_BASE_ALIGNABLE_COMPONENTS = tuple(CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES.keys())
REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_official_speecht5_base_checkpoint(
    *,
    repo_id: str,
    checkpoint_file: str,
    local_files_only: bool,
    cache_dir: str | None,
) -> Path:
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=checkpoint_file,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    )


def canonical_official_speecht5_base_artifact_dir(
    *,
    repo_id: str = "ajyy/SpeechT5",
    checkpoint_file: str = "speecht5_base.pt",
) -> Path:
    safe_repo_id = repo_id.replace("/", "--")
    safe_checkpoint_file = checkpoint_file.replace("/", "_").removesuffix(".pt")
    return REPO_ROOT / "artifacts" / "speecht5_official_base" / (
        f"{safe_repo_id}__{safe_checkpoint_file}__hf_shared_backbone"
    )


def resolve_converted_official_base_artifact_dir(
    artifact_dir: str | Path | None,
    *,
    repo_id: str = "ajyy/SpeechT5",
    checkpoint_file: str = "speecht5_base.pt",
) -> Path:
    if artifact_dir in (None, "", "null"):
        return canonical_official_speecht5_base_artifact_dir(repo_id=repo_id, checkpoint_file=checkpoint_file)
    artifact_path = Path(str(artifact_dir))
    if artifact_path.is_absolute():
        return artifact_path
    return REPO_ROOT / artifact_path


def _load_raw_official_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Official SpeechT5 base checkpoint conversion expected a top-level dict checkpoint payload, "
            f"received type={type(checkpoint)!r}."
        )
    raw_model = checkpoint.get("model")
    if not isinstance(raw_model, dict):
        raise ValueError(
            "Official SpeechT5 base checkpoint conversion expected a 'model' state-dict entry in the raw checkpoint."
        )
    return checkpoint


def _map_official_encoder_key(raw_key: str) -> str | None:
    key = raw_key[len("encoder.") :]
    if key == "version" or key.startswith("proj.") or ".norm_k." in key:
        return None
    if key.startswith("layer_norm."):
        return key
    if key == "pos_emb.pe_k.weight":
        return "embed_positions.pe_k.weight"
    if key.startswith("layers."):
        key = key.replace(".self_attn.", ".attention.")
        key = key.replace(".self_attn_layer_norm.", ".layer_norm.")
        key = key.replace(".fc1.", ".feed_forward.intermediate_dense.")
        key = key.replace(".fc2.", ".feed_forward.output_dense.")
        return key
    return None


def _map_official_decoder_key(raw_key: str) -> str | None:
    key = raw_key[len("decoder.") :]
    if key == "version" or key.startswith("pos_emb.") or ".norm_k." in key:
        return None
    if key.startswith("layers."):
        key = key.replace(".fc1.", ".feed_forward.intermediate_dense.")
        key = key.replace(".fc2.", ".feed_forward.output_dense.")
        return key
    return None


def _map_official_speech_encoder_prenet_key(raw_key: str) -> str | None:
    key = raw_key[len("speech_encoder_prenet.") :]
    if key == "mask_emb":
        return "masked_spec_embed"
    if key == "feature_extractor.conv_layers.0.0.weight":
        return "feature_encoder.conv_layers.0.conv.weight"
    if key == "feature_extractor.conv_layers.0.2.weight":
        return "feature_encoder.conv_layers.0.layer_norm.weight"
    if key == "feature_extractor.conv_layers.0.2.bias":
        return "feature_encoder.conv_layers.0.layer_norm.bias"
    if key.startswith("feature_extractor.conv_layers.") and key.endswith(".0.weight"):
        layer_index = key.split(".")[2]
        return f"feature_encoder.conv_layers.{layer_index}.conv.weight"
    if key.startswith("post_extract_proj."):
        suffix = key[len("post_extract_proj.") :]
        return f"feature_projection.projection.{suffix}"
    if key.startswith("layer_norm."):
        suffix = key[len("layer_norm.") :]
        return f"feature_projection.layer_norm.{suffix}"
    if key == "pos_conv.0.bias":
        return "pos_conv_embed.conv.bias"
    if key == "pos_conv.0.weight_g":
        return "pos_conv_embed.conv.parametrizations.weight.original0"
    if key == "pos_conv.0.weight_v":
        return "pos_conv_embed.conv.parametrizations.weight.original1"
    if key == "embed_positions._float_tensor":
        return None
    return None


def _map_official_text_encoder_prenet_key(raw_key: str) -> str | None:
    key = raw_key[len("text_encoder_prenet.") :]
    if key == "encoder_prenet.0.weight":
        return "embed_tokens.weight"
    if key == "encoder_prenet.1.alpha":
        return "encode_positions.alpha"
    return None


def _map_official_text_decoder_prenet_key(raw_key: str) -> str | None:
    key = raw_key[len("text_decoder_prenet.") :]
    if key == "embed_tokens.weight":
        return "embed_tokens.weight"
    if key == "embed_positions._float_tensor":
        return None
    return None


def _map_official_text_decoder_postnet_key(raw_key: str) -> str | None:
    key = raw_key[len("text_decoder_postnet.") :]
    if key == "output_projection.weight":
        return "lm_head.weight"
    return None


def _map_official_speech_decoder_prenet_key(raw_key: str) -> str | None:
    key = raw_key[len("speech_decoder_prenet.") :]
    direct_mappings = {
        "decoder_prenet.0.0.prenet.0.0.weight": "layers.0.weight",
        "decoder_prenet.0.0.prenet.0.0.bias": "layers.0.bias",
        "decoder_prenet.0.0.prenet.1.0.weight": "layers.1.weight",
        "decoder_prenet.0.0.prenet.1.0.bias": "layers.1.bias",
        "decoder_prenet.0.1.weight": "final_layer.weight",
        "decoder_prenet.0.1.bias": "final_layer.bias",
        "decoder_prenet.1.alpha": "encode_positions.alpha",
        "spkembs_layer.0.weight": "speaker_embeds_layer.weight",
        "spkembs_layer.0.bias": "speaker_embeds_layer.bias",
    }
    return direct_mappings.get(key)


def _map_official_speech_decoder_postnet_key(raw_key: str) -> str | None:
    key = raw_key[len("speech_decoder_postnet.") :]
    if key.startswith("feat_out.") or key.startswith("prob_out."):
        return key
    if not key.startswith("postnet.postnet."):
        return None
    suffix = key[len("postnet.postnet.") :]
    layer_index, component_index, remainder = suffix.split(".", 2)
    if component_index == "0":
        return f"layers.{layer_index}.conv.{remainder}"
    if component_index == "1":
        return f"layers.{layer_index}.batch_norm.{remainder}"
    return None


def _map_official_component_key(raw_key: str) -> tuple[str | None, str | None]:
    component_mappings = (
        ("encoder.", "shared_wrapped_encoder", _map_official_encoder_key),
        ("decoder.", "shared_wrapped_decoder", _map_official_decoder_key),
        ("speech_encoder_prenet.", "speech_encoder_prenet", _map_official_speech_encoder_prenet_key),
        ("text_encoder_prenet.", "text_encoder_prenet", _map_official_text_encoder_prenet_key),
        ("text_decoder_prenet.", "text_decoder_prenet", _map_official_text_decoder_prenet_key),
        ("text_decoder_postnet.", "text_decoder_postnet", _map_official_text_decoder_postnet_key),
        ("speech_decoder_prenet.", "speech_decoder_prenet", _map_official_speech_decoder_prenet_key),
        ("speech_decoder_postnet.", "speech_decoder_postnet", _map_official_speech_decoder_postnet_key),
    )
    for prefix, component_name, mapper in component_mappings:
        if raw_key.startswith(prefix):
            return component_name, mapper(raw_key)
    return None, None


def _extract_cfg_task_name(cfg: Any) -> str | None:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        task_cfg = cfg.get("task")
        if isinstance(task_cfg, dict):
            task_value = task_cfg.get("task")
            return None if task_value is None else str(task_value)
        task_value = getattr(task_cfg, "task", None)
        if task_value is not None:
            return str(task_value)
        task_value = cfg.get("task")
        return None if task_value is None else str(task_value)
    task_cfg = getattr(cfg, "task", None)
    if task_cfg is None:
        return None
    task_value = getattr(task_cfg, "task", None)
    if task_value is not None:
        return str(task_value)
    return str(task_cfg)


def extract_hf_aligned_official_module_bundle_state_dicts(
    raw_checkpoint: dict[str, Any],
    *,
    source_repo_id: str | None = None,
    source_checkpoint_file: str | None = None,
    source_checkpoint_path: str | Path | None = None,
) -> tuple[dict[str, OrderedDict[str, torch.Tensor]], dict[str, Any]]:
    raw_model = raw_checkpoint.get("model")
    if not isinstance(raw_model, dict):
        raise ValueError("Official SpeechT5 base checkpoint conversion expected a top-level 'model' state dict.")

    component_state_dicts: dict[str, OrderedDict[str, torch.Tensor]] = {
        component_name: OrderedDict() for component_name in CONVERTED_OFFICIAL_BASE_ALIGNABLE_COMPONENTS
    }
    unmapped_alignable_raw_model_keys: list[str] = []
    skipped_non_component_raw_model_keys: list[str] = []

    for raw_key, value in raw_model.items():
        component_name, mapped_key = _map_official_component_key(raw_key)
        if component_name is None:
            skipped_non_component_raw_model_keys.append(raw_key)
            continue
        if mapped_key is None:
            unmapped_alignable_raw_model_keys.append(raw_key)
            continue
        component_state_dicts[component_name][mapped_key] = value.detach().cpu()

    converted_components = {
        component_name: {
            "filename": filename,
            "key_count": len(component_state_dicts[component_name]),
        }
        for component_name, filename in CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES.items()
        if len(component_state_dicts[component_name]) > 0
    }
    metadata = {
        "artifact_type": CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE,
        "source_repo_id": source_repo_id,
        "source_checkpoint_file": source_checkpoint_file,
        "source_checkpoint_path": None if source_checkpoint_path is None else str(source_checkpoint_path),
        "source_task_name": _extract_cfg_task_name(raw_checkpoint.get("cfg")),
        "raw_model_key_count": len(raw_model),
        "available_components": list(converted_components.keys()),
        "converted_components": converted_components,
        "converted_encoder_key_count": len(component_state_dicts["shared_wrapped_encoder"]),
        "converted_decoder_key_count": len(component_state_dicts["shared_wrapped_decoder"]),
        "ignored_raw_model_keys": unmapped_alignable_raw_model_keys,
        "unmapped_alignable_raw_model_keys": unmapped_alignable_raw_model_keys,
        "skipped_non_component_raw_model_keys": skipped_non_component_raw_model_keys,
    }
    return component_state_dicts, metadata


def extract_hf_aligned_shared_backbone_state_dicts(
    raw_checkpoint: dict[str, Any],
    *,
    source_repo_id: str | None = None,
    source_checkpoint_file: str | None = None,
    source_checkpoint_path: str | Path | None = None,
) -> tuple[OrderedDict[str, torch.Tensor], OrderedDict[str, torch.Tensor], dict[str, Any]]:
    component_state_dicts, metadata = extract_hf_aligned_official_module_bundle_state_dicts(
        raw_checkpoint,
        source_repo_id=source_repo_id,
        source_checkpoint_file=source_checkpoint_file,
        source_checkpoint_path=source_checkpoint_path,
    )
    return (
        component_state_dicts["shared_wrapped_encoder"],
        component_state_dicts["shared_wrapped_decoder"],
        metadata,
    )


def convert_official_speecht5_base_checkpoint(
    raw_checkpoint_path: str | Path,
    output_dir: str | Path | None,
    *,
    repo_id: str | None = None,
    checkpoint_file: str | None = None,
) -> dict[str, Any]:
    raw_checkpoint_path = Path(raw_checkpoint_path)
    output_dir = resolve_converted_official_base_artifact_dir(
        output_dir,
        repo_id="ajyy/SpeechT5" if repo_id is None else str(repo_id),
        checkpoint_file="speecht5_base.pt" if checkpoint_file is None else str(checkpoint_file),
    )
    checkpoint = _load_raw_official_checkpoint(raw_checkpoint_path)
    component_state_dicts, metadata = extract_hf_aligned_official_module_bundle_state_dicts(
        checkpoint,
        source_repo_id=repo_id,
        source_checkpoint_file=checkpoint_file,
        source_checkpoint_path=raw_checkpoint_path,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for component_name, filename in CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES.items():
        state_dict = component_state_dicts[component_name]
        if not state_dict:
            continue
        torch.save(state_dict, output_dir / filename)
    (output_dir / CONVERTED_OFFICIAL_BASE_METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metadata


def _load_converted_official_base_metadata(artifact_dir: Path) -> dict[str, Any]:
    metadata_path = artifact_dir / CONVERTED_OFFICIAL_BASE_METADATA_FILENAME
    if not metadata_path.exists():
        raise ValueError(
            "Unified SpeechT5 official-base loading expected a complete converted artifact directory, "
            f"but {metadata_path} is missing."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    artifact_type = metadata.get("artifact_type")
    if artifact_type not in {
        LEGACY_CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE,
        CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE,
    }:
        raise ValueError(
            "Unified SpeechT5 official-base loading expected a supported converted artifact type, "
            f"received artifact_type={artifact_type!r}."
        )
    return metadata


def load_converted_official_base_shared_backbone(
    artifact_dir: str | Path | None,
    *,
    repo_id: str = "ajyy/SpeechT5",
    checkpoint_file: str = "speecht5_base.pt",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    artifact_dir = resolve_converted_official_base_artifact_dir(
        artifact_dir,
        repo_id=repo_id,
        checkpoint_file=checkpoint_file,
    )
    if not artifact_dir.exists():
        raise ValueError(
            "Unified SpeechT5 official-base loading expected an existing official_base_converted_dir, "
            f"but {artifact_dir} does not exist."
        )
    metadata = _load_converted_official_base_metadata(artifact_dir)
    encoder_path = artifact_dir / CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME
    decoder_path = artifact_dir / CONVERTED_OFFICIAL_BASE_DECODER_FILENAME
    missing = [str(path) for path in (encoder_path, decoder_path) if not path.exists()]
    if missing:
        raise ValueError(
            "Unified SpeechT5 official-base loading expected shared backbone files in the converted artifact directory, "
            f"but the following files are missing: {missing!r}"
        )
    encoder_state = torch.load(encoder_path, map_location="cpu")
    decoder_state = torch.load(decoder_path, map_location="cpu")
    if not isinstance(encoder_state, dict) or not isinstance(decoder_state, dict):
        raise ValueError("Converted official-base artifact did not contain tensor state dict payloads.")
    return encoder_state, decoder_state, metadata


def load_converted_official_base_module_bundle(
    artifact_dir: str | Path | None,
    *,
    repo_id: str = "ajyy/SpeechT5",
    checkpoint_file: str = "speecht5_base.pt",
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    artifact_dir = resolve_converted_official_base_artifact_dir(
        artifact_dir,
        repo_id=repo_id,
        checkpoint_file=checkpoint_file,
    )
    if not artifact_dir.exists():
        raise ValueError(
            "Unified SpeechT5 official-base loading expected an existing official_base_converted_dir, "
            f"but {artifact_dir} does not exist."
        )
    metadata = _load_converted_official_base_metadata(artifact_dir)
    component_states: dict[str, dict[str, torch.Tensor]] = {}
    missing_components: list[str] = []
    for component_name, filename in CONVERTED_OFFICIAL_BASE_COMPONENT_FILENAMES.items():
        component_path = artifact_dir / filename
        if not component_path.exists():
            missing_components.append(component_name)
            continue
        component_state = torch.load(component_path, map_location="cpu")
        if not isinstance(component_state, dict):
            raise ValueError(
                "Converted official-base artifact did not contain tensor state dict payloads for "
                f"component {component_name!r}."
            )
        component_states[component_name] = component_state
    if missing_components:
        raise ValueError(
            "Unified SpeechT5 faithful official-base loading expected a complete module bundle, "
            f"but the following components are missing: {missing_components!r}."
        )
    return component_states, metadata
