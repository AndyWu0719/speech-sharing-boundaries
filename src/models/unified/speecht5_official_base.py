from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download


CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME = "shared_wrapped_encoder.pt"
CONVERTED_OFFICIAL_BASE_DECODER_FILENAME = "shared_wrapped_decoder.pt"
CONVERTED_OFFICIAL_BASE_METADATA_FILENAME = "metadata.json"
CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE = "speecht5_official_base_hf_aligned_shared_backbone"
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
    if not raw_key.startswith("encoder."):
        return None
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
    if not raw_key.startswith("decoder."):
        return None
    key = raw_key[len("decoder.") :]
    if key == "version" or key.startswith("pos_emb.") or ".norm_k." in key:
        return None
    if key.startswith("layers."):
        key = key.replace(".fc1.", ".feed_forward.intermediate_dense.")
        key = key.replace(".fc2.", ".feed_forward.output_dense.")
        return key
    return None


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


def extract_hf_aligned_shared_backbone_state_dicts(
    raw_checkpoint: dict[str, Any],
    *,
    source_repo_id: str | None = None,
    source_checkpoint_file: str | None = None,
    source_checkpoint_path: str | Path | None = None,
) -> tuple[OrderedDict[str, torch.Tensor], OrderedDict[str, torch.Tensor], dict[str, Any]]:
    raw_model = raw_checkpoint.get("model")
    if not isinstance(raw_model, dict):
        raise ValueError(
            "Official SpeechT5 base checkpoint conversion expected a top-level 'model' state dict."
        )

    converted_encoder_state: OrderedDict[str, torch.Tensor] = OrderedDict()
    converted_decoder_state: OrderedDict[str, torch.Tensor] = OrderedDict()
    ignored_raw_model_keys: list[str] = []
    skipped_non_backbone_raw_model_keys: list[str] = []

    for raw_key, value in raw_model.items():
        if raw_key.startswith("encoder."):
            mapped_key = _map_official_encoder_key(raw_key)
            if mapped_key is None:
                ignored_raw_model_keys.append(raw_key)
                continue
            converted_encoder_state[mapped_key] = value.detach().cpu()
            continue
        if raw_key.startswith("decoder."):
            mapped_key = _map_official_decoder_key(raw_key)
            if mapped_key is None:
                ignored_raw_model_keys.append(raw_key)
                continue
            converted_decoder_state[mapped_key] = value.detach().cpu()
            continue
        skipped_non_backbone_raw_model_keys.append(raw_key)

    metadata = {
        "artifact_type": CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE,
        "source_repo_id": source_repo_id,
        "source_checkpoint_file": source_checkpoint_file,
        "source_checkpoint_path": None if source_checkpoint_path is None else str(source_checkpoint_path),
        "source_task_name": _extract_cfg_task_name(raw_checkpoint.get("cfg")),
        "raw_model_key_count": len(raw_model),
        "converted_encoder_key_count": len(converted_encoder_state),
        "converted_decoder_key_count": len(converted_decoder_state),
        "ignored_raw_model_keys": ignored_raw_model_keys,
        "skipped_non_backbone_raw_model_keys": skipped_non_backbone_raw_model_keys,
    }
    return converted_encoder_state, converted_decoder_state, metadata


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
    encoder_state, decoder_state, metadata = extract_hf_aligned_shared_backbone_state_dicts(
        checkpoint,
        source_repo_id=repo_id,
        source_checkpoint_file=checkpoint_file,
        source_checkpoint_path=raw_checkpoint_path,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(encoder_state, output_dir / CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME)
    torch.save(decoder_state, output_dir / CONVERTED_OFFICIAL_BASE_DECODER_FILENAME)
    (output_dir / CONVERTED_OFFICIAL_BASE_METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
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
    encoder_path = artifact_dir / CONVERTED_OFFICIAL_BASE_ENCODER_FILENAME
    decoder_path = artifact_dir / CONVERTED_OFFICIAL_BASE_DECODER_FILENAME
    metadata_path = artifact_dir / CONVERTED_OFFICIAL_BASE_METADATA_FILENAME
    missing = [str(path) for path in (encoder_path, decoder_path, metadata_path) if not path.exists()]
    if missing:
        raise ValueError(
            "Unified SpeechT5 official-base loading expected a complete converted artifact directory, "
            f"but the following files are missing: {missing!r}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("artifact_type") != CONVERTED_OFFICIAL_BASE_ARTIFACT_TYPE:
        raise ValueError(
            "Unified SpeechT5 official-base loading expected an HF-aligned shared-backbone artifact, "
            f"received artifact_type={metadata.get('artifact_type')!r}."
        )
    encoder_state = torch.load(encoder_path, map_location="cpu")
    decoder_state = torch.load(decoder_path, map_location="cpu")
    if not isinstance(encoder_state, dict) or not isinstance(decoder_state, dict):
        raise ValueError("Converted official-base artifact did not contain tensor state dict payloads.")
    return encoder_state, decoder_state, metadata
