from collections.abc import Iterator
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler

from src.data.batch_types import ASRBatch, TTSBatch, UnifiedStepOutput
from src.data.collators import (
    ASRBatchMetadata,
    ASRCollatorOutput,
    TTSBatchMetadata,
    TTSCollator,
    TTSCollatorOutput,
    collate_asr_with_metadata,
    collate_tts_with_metadata,
)
from src.data.librispeech import LibriSpeechDataset
from src.data.libritts import LibriTTSDataset
from src.data.tokenizer import GraphemeTokenizer
from src.evaluation.asr_metrics import (
    compute_cer,
    compute_wer,
    ctc_beam_decode,
    ctc_greedy_decode,
    decode_references,
    save_decode_samples,
)
from src.evaluation.tts_metrics import (
    DEFAULT_TTS_ASR_BACKEND,
    DEFAULT_TTS_MEL_BACKEND,
    DEFAULT_TTS_WAVEFORM_BACKEND,
    compute_collapsed_output_rate,
    compute_duration_ratio_median,
    compute_finite_output_rate,
    compute_mel_l1,
    compute_non_silent_rate,
    prefix_tts_summary_keys,
    save_tts_artifacts,
    summarize_generated_tts_outputs,
    trim_reference_mels,
    trim_generated_mels,
)
from src.losses.factorization import compute_factorization_losses
from src.models.unified.canonical_factorized_content_only import CanonicalFactorizedContentOnlyModel
from src.models.unified.canonical_full_share import CanonicalFullShareModel
from src.models.unified.canonical_shared_trunk import CanonicalSharedTrunkModel
from src.models.unified.factorized_share import FactorizedShareModel
from src.models.unified.full_share import FullShareModel
from src.models.unified.shared_trunk import SharedTrunkModel
from src.models.unified.speecht5_u1_factorized import UnifiedSpeechT5U1FactorizedModel
from src.models.unified.speecht5_u3_full_share import UnifiedSpeechT5U3FullShareModel
from src.models.unified.speecht5_u_full import UnifiedSpeechT5UFullModel
from src.probes.features import speaker_leakage_gap, summarize_latent_statistics
from src.probes.train_probe import evaluate_nearest_centroid_probe, fit_nearest_centroid_probe
from src.utils.train_progress import TrainProgressReporter


@dataclass(frozen=True)
class _ASRMetadataCollator:
    tokenizer: GraphemeTokenizer

    def __call__(self, items: list[object]) -> ASRCollatorOutput:
        return collate_asr_with_metadata(items, self.tokenizer)


@dataclass(frozen=True)
class _TTSMetadataCollator:
    tokenizer: GraphemeTokenizer

    def __call__(self, items: list[object]) -> TTSCollatorOutput:
        return collate_tts_with_metadata(items, self.tokenizer)


@dataclass(frozen=True)
class DistributedContext:
    world_size: int
    local_rank: int
    device: torch.device
    is_primary: bool

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1


def resolve_unified_checkpoint_path(cfg: DictConfig) -> Path | None:
    checkpoint_path = cfg.experiment.get("checkpoint_path")
    if checkpoint_path in (None, "", "null"):
        return None
    return Path(str(checkpoint_path))


def _to_plain_value(value: object) -> object:
    return OmegaConf.to_object(value) if OmegaConf.is_config(value) else value


def _normalize_split_for_summary(value: object) -> str:
    plain_value = _to_plain_value(value)
    if plain_value in (None, "", "null"):
        return "null"
    if isinstance(plain_value, (list, tuple)):
        return ",".join(str(item) for item in plain_value)
    return str(plain_value)


def _persist_eval_summary(summary_path: object, summary: dict[str, float | str]) -> None:
    if summary_path in (None, "", "null"):
        return
    resolved_path = Path(str(summary_path))
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(json.dumps(summary, indent=2, sort_keys=True))


def _secondary_worker() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1 and int(os.environ.get("LOCAL_RANK", "0")) != 0


def _resolve_unified_eval_modalities(cfg: DictConfig) -> set[str]:
    modalities = str(cfg.experiment.get("eval_modalities", "all"))
    if modalities == "all":
        return {"asr", "tts"}
    if modalities in {"asr", "tts"}:
        return {modalities}
    raise ValueError(f"Unsupported experiment.eval_modalities value: {modalities}")


def _resolve_unified_training_modalities(cfg: DictConfig) -> str:
    modalities = str(cfg.experiment.get("training_modalities", "joint"))
    if modalities in {"joint", "asr", "tts"}:
        return modalities
    raise ValueError(f"Unsupported experiment.training_modalities value: {modalities}")


def _resolve_u1_factorized_route_freeze_modules(cfg: DictConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    trainable_modules = tuple(str(item) for item in cfg.model.trainable_modules)
    future_unfreeze_modules = tuple(str(item) for item in cfg.model.future_unfreeze_modules)
    if str(cfg.model.get("name")) != "unified_speecht5_u1_factorized":
        return trainable_modules, future_unfreeze_modules
    if not bool(cfg.model.get("freeze_backbone", False)):
        return trainable_modules, future_unfreeze_modules
    if _resolve_unified_training_modalities(cfg) != "asr":
        return trainable_modules, future_unfreeze_modules
    # Keep the ASR-only parity route aligned to the validated A1 anchor:
    # decoder-only fine-tuning, without adapting the shared trunk.
    return ("asr_model.speecht5.decoder",), ("asr_model.speecht5.encoder",)


def _resolve_u2_factorized_route_freeze_modules(cfg: DictConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    trainable_modules = tuple(str(item) for item in cfg.model.trainable_modules)
    future_unfreeze_modules = tuple(str(item) for item in cfg.model.future_unfreeze_modules)
    if str(cfg.model.get("name")) != "unified_speecht5_u2_factorized":
        return trainable_modules, future_unfreeze_modules
    if not bool(cfg.model.get("freeze_backbone", False)):
        return trainable_modules, future_unfreeze_modules
    training_modalities = _resolve_unified_training_modalities(cfg)
    if training_modalities == "asr":
        return ("asr_model.speecht5.decoder",), ("shared_wrapped_encoder", "asr_model.speecht5.encoder.prenet")
    if training_modalities == "tts":
        return (
            "tts_speaker_embedding",
            "tts_speaker_embedding_projection",
            "tts_model.speech_decoder_postnet",
        ), (
            "shared_wrapped_encoder",
            "tts_model.speecht5.encoder.prenet",
            "tts_model.speecht5.decoder",
            "tts_model.speech_decoder_prenet",
        )
    return trainable_modules, future_unfreeze_modules


def _load_u2_factorized_model_class():
    try:
        from src.models.unified.speecht5_u2_factorized import UnifiedSpeechT5U2FactorizedModel
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised via import-hygiene regression test
        raise ModuleNotFoundError(
            "Unified SpeechT5 U2 factorized row was requested, but "
            "src.models.unified.speecht5_u2_factorized is unavailable in this snapshot."
        ) from exc
    return UnifiedSpeechT5U2FactorizedModel


def _resolve_u_full_route_freeze_modules(cfg: DictConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    trainable_modules = tuple(str(item) for item in cfg.model.trainable_modules)
    future_unfreeze_modules = tuple(str(item) for item in cfg.model.future_unfreeze_modules)
    if str(cfg.model.get("name")) != "unified_speecht5_u_full":
        return trainable_modules, future_unfreeze_modules
    if not bool(cfg.model.get("freeze_backbone", False)):
        return trainable_modules, future_unfreeze_modules
    training_modalities = _resolve_unified_training_modalities(cfg)
    if training_modalities == "asr":
        return ("asr_model.speecht5.decoder",), ("shared_wrapped_encoder", "asr_model.speecht5.encoder.prenet")
    if training_modalities == "tts":
        return (
            "tts_speaker_embedding",
            "tts_speaker_embedding_projection",
            "tts_model.speech_decoder_postnet",
        ), (
            "shared_wrapped_encoder",
            "tts_model.speecht5.encoder.prenet",
            "tts_model.speecht5.decoder",
            "tts_model.speech_decoder_prenet",
        )
    return trainable_modules, future_unfreeze_modules


def _resolve_u3_full_share_route_freeze_modules(cfg: DictConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    trainable_modules = tuple(str(item) for item in cfg.model.trainable_modules)
    future_unfreeze_modules = tuple(str(item) for item in cfg.model.future_unfreeze_modules)
    if str(cfg.model.get("name")) != "unified_speecht5_u3_full_share":
        return trainable_modules, future_unfreeze_modules
    if not bool(cfg.model.get("freeze_backbone", False)):
        return trainable_modules, future_unfreeze_modules
    training_modalities = _resolve_unified_training_modalities(cfg)
    if training_modalities == "asr":
        return ("asr_model.speecht5.decoder",), ("shared_wrapped_encoder", "asr_model.speecht5.encoder.prenet")
    if training_modalities == "tts":
        if str(cfg.model.get("freeze_profile", "")) == "tts_continuation":
            return (
                "shared_wrapped_decoder",
                "tts_model.speecht5.decoder.prenet",
                "tts_model.speech_decoder_postnet",
            ), (
                "shared_wrapped_encoder",
                "tts_model.speecht5.encoder.prenet",
            )
        return (
            "tts_model.speecht5.decoder.prenet",
            "tts_model.speech_decoder_postnet",
        ), (
            "shared_wrapped_decoder",
            "shared_wrapped_encoder",
            "tts_model.speecht5.encoder.prenet",
        )
    return trainable_modules, future_unfreeze_modules


def _canonical_metadata_summary(model: torch.nn.Module) -> dict[str, object]:
    metadata = getattr(model, "metadata", None)
    if metadata is None:
        return {}
    row_name = getattr(metadata, "row_name", None)
    sharing_regime = getattr(metadata, "sharing_regime", None)
    total_parameter_count = getattr(metadata, "total_parameter_count", None)
    shared_parameter_count = getattr(metadata, "shared_parameter_count", None)
    private_parameter_count = getattr(metadata, "private_parameter_count", None)
    has_acoustic_latent = getattr(metadata, "has_acoustic_latent", None)
    if None in (
        row_name,
        sharing_regime,
        total_parameter_count,
        shared_parameter_count,
        private_parameter_count,
        has_acoustic_latent,
    ):
        return {}
    return {
        "canonical_row_name": str(row_name),
        "canonical_sharing_regime": str(sharing_regime),
        "canonical_total_parameter_count": int(total_parameter_count),
        "canonical_shared_parameter_count": int(shared_parameter_count),
        "canonical_private_parameter_count": int(private_parameter_count),
        "canonical_has_za": bool(has_acoustic_latent),
    }


def set_random_seed(seed: int, rank_offset: int = 0) -> int:
    actual_seed = int(seed) + int(rank_offset)
    random.seed(actual_seed)
    torch.manual_seed(actual_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(actual_seed)
    return actual_seed


def _resolve_device() -> torch.device:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def _setup_training_context(cfg: DictConfig) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    set_random_seed(int(cfg.seed), rank_offset=local_rank)
    device = _resolve_device()
    if world_size > 1 and not dist.is_initialized():
        backend = str(cfg.trainer.get("ddp_backend", "nccl")) if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
    return DistributedContext(
        world_size=world_size,
        local_rank=local_rank,
        device=device,
        is_primary=local_rank == 0,
    )


def _teardown_training_context(context: DistributedContext) -> None:
    if context.is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _average_gradients(model: torch.nn.Module, context: DistributedContext) -> None:
    if not context.is_distributed or not dist.is_initialized():
        return
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(context.world_size)


def apply_shared_grad_scale(model: torch.nn.Module, shared_grad_scale: float) -> None:
    if shared_grad_scale >= 1.0:
        return
    shared_modules = (
        "speech_projection",
        "speech_encoder",
        "text_embedding",
        "text_encoder",
        "content_projection",
        "shared_trunk",
    )
    for module_name in shared_modules:
        module = getattr(model, module_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(shared_grad_scale)


def resolve_shared_grad_scale(cfg: DictConfig) -> float:
    staged_scale = cfg.experiment.get("staged_shared_grad_scale")
    if staged_scale is not None:
        return float(staged_scale)
    return float(cfg.trainer.get("shared_grad_scale", 1.0))


def resolve_asr_ctc_loss_weight(cfg: DictConfig) -> float:
    return float(cfg.experiment.get("asr_ctc_loss_weight", 1.0))


def resolve_staged_speaker_loss_weights(cfg: DictConfig, step_index: int, max_steps: int) -> tuple[float, float]:
    base_weight = float(cfg.model.get("speaker_loss_weight", 1.0))
    zc_start = float(cfg.experiment.get("zc_speaker_adv_loss_weight", 1.0))
    za_start = float(cfg.experiment.get("za_speaker_cls_loss_weight", 1.0))
    zc_end = cfg.experiment.get("zc_speaker_adv_loss_weight_end")
    za_end = cfg.experiment.get("za_speaker_cls_loss_weight_end")
    zc_target = zc_start if zc_end is None else float(zc_end)
    za_target = za_start if za_end is None else float(za_end)
    if max_steps <= 1:
        progress = 1.0
    else:
        progress = float(step_index) / float(max_steps - 1)
    zc_weight = zc_start + (zc_target - zc_start) * progress
    za_weight = za_start + (za_target - za_start) * progress
    return base_weight * zc_weight, base_weight * za_weight


def _move_asr_batch(batch: ASRBatch, device: torch.device) -> ASRBatch:
    return ASRBatch(
        audio=batch.audio.to(device),
        audio_lens=batch.audio_lens.to(device),
        text_tokens=batch.text_tokens.to(device),
        text_lens=batch.text_lens.to(device),
        texts=batch.texts,
    )


def _move_asr_metadata(metadata: ASRBatchMetadata, device: torch.device) -> ASRBatchMetadata:
    return ASRBatchMetadata(
        speaker_id=metadata.speaker_id.to(device),
        utterance_id=metadata.utterance_id,
    )


def _move_tts_batch(batch: TTSBatch, device: torch.device) -> TTSBatch:
    speaker_embedding = None if batch.speaker_embedding is None else batch.speaker_embedding.to(device)
    ref_audio = None if batch.ref_audio is None else batch.ref_audio.to(device)
    ref_audio_lens = None if batch.ref_audio_lens is None else batch.ref_audio_lens.to(device)
    ref_mel = None if batch.ref_mel is None else batch.ref_mel.to(device)
    ref_mel_lens = None if batch.ref_mel_lens is None else batch.ref_mel_lens.to(device)
    return TTSBatch(
        text_tokens=batch.text_tokens.to(device),
        text_lens=batch.text_lens.to(device),
        mel=batch.mel.to(device),
        mel_lens=batch.mel_lens.to(device),
        speaker_id=batch.speaker_id.to(device),
        speaker_embedding=speaker_embedding,
        texts=batch.texts,
        ref_audio=ref_audio,
        ref_audio_lens=ref_audio_lens,
        ref_mel=ref_mel,
        ref_mel_lens=ref_mel_lens,
    )


def _limit_batches(dataloader: DataLoader, max_batches: int) -> Iterator[object]:
    for batch_index, batch in enumerate(dataloader, start=1):
        yield batch
        if max_batches > 0 and batch_index >= max_batches:
            return


class UnifiedTask:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.tokenizer = GraphemeTokenizer()

    def _resolve_unified_tts_dataset_contract(self) -> tuple[str, bool, str | None]:
        processor_name_or_path = self.cfg.data.tts.get("speecht5_processor_name_or_path")
        if processor_name_or_path in (None, "", "null"):
            processor_name_or_path = self.cfg.model.get("tts_processor_name_or_path", "microsoft/speecht5_tts")

        local_files_only = self.cfg.data.tts.get("speecht5_local_files_only")
        if local_files_only in (None, "", "null"):
            local_files_only = self.cfg.model.get("local_files_only", False)

        cache_dir = self.cfg.data.tts.get("speecht5_cache_dir")
        if cache_dir in (None, "", "null"):
            cache_dir = self.cfg.model.get("cache_dir")
        if cache_dir in (None, "", "null"):
            cache_dir = None

        return str(processor_name_or_path), bool(local_files_only), None if cache_dir is None else str(cache_dir)

    def build_asr_dataset(
        self,
        split_override: object | None = None,
        dataset_root_override: object | None = None,
    ) -> LibriSpeechDataset:
        dataset_root = self.cfg.data.asr.get("dataset_root") if dataset_root_override is None else dataset_root_override
        if not dataset_root:
            raise ValueError("Unified ASR path requires data.asr.dataset_root to be set")
        split = self.cfg.data.asr.get("split") if split_override is None else split_override
        return LibriSpeechDataset(
            root=Path(dataset_root),
            split=_to_plain_value(split),
            sample_rate_hz=int(self.cfg.data.asr.sample_rate_hz),
            max_speakers=None if self.cfg.data.asr.get("max_speakers") is None else int(self.cfg.data.asr.max_speakers),
            index_cache_dir=self.cfg.data.asr.get("index_cache_dir"),
        )

    def build_tts_dataset(self, split_override: object | None = None) -> LibriTTSDataset:
        dataset_root = self.cfg.data.tts.get("dataset_root")
        if not dataset_root:
            raise ValueError("Unified TTS path requires data.tts.dataset_root to be set")
        split = self.cfg.data.tts.get("split") if split_override is None else split_override
        holdout_manifest = self.cfg.data.tts.get("holdout_manifest")
        data_max_mel_frames = self.cfg.data.tts.get("max_mel_frames")
        model_max_speech_positions = self.cfg.model.get("tts_max_speech_positions", self.cfg.model.get("max_speech_positions"))
        if data_max_mel_frames not in (None, "", "null") and model_max_speech_positions not in (None, "", "null"):
            if int(data_max_mel_frames) > int(model_max_speech_positions):
                raise ValueError(
                    f"data.tts.max_mel_frames={data_max_mel_frames} exceeds "
                    f"model.tts_max_speech_positions={model_max_speech_positions}"
                )
        exclude_manifest = None
        if split_override is None and holdout_manifest not in (None, "", "null"):
            exclude_manifest = str(holdout_manifest)
        speecht5_processor_name_or_path, speecht5_local_files_only, speecht5_cache_dir = (
            self._resolve_unified_tts_dataset_contract()
        )
        return LibriTTSDataset(
            root=Path(dataset_root),
            split=_to_plain_value(split),
            sample_rate_hz=int(self.cfg.data.tts.sample_rate_hz),
            n_fft=int(self.cfg.data.tts.n_fft),
            hop_length=int(self.cfg.data.tts.hop_length),
            win_length=int(self.cfg.data.tts.win_length),
            n_mels=int(self.cfg.data.tts.n_mels),
            mel_backend=str(self.cfg.data.tts.get("mel_backend", DEFAULT_TTS_MEL_BACKEND)),
            max_mel_frames=None if data_max_mel_frames in (None, "", "null") else int(data_max_mel_frames),
            overlength_policy=str(self.cfg.data.tts.get("overlength_policy", "error")),
            reference_mode=str(self.cfg.data.tts.get("reference_mode", "none")),
            reference_splits=self.cfg.data.tts.get("reference_splits"),
            max_speakers=None if self.cfg.data.tts.get("max_speakers") is None else int(self.cfg.data.tts.max_speakers),
            exclude_manifest=exclude_manifest,
            mel_cache_dir=self.cfg.data.tts.get("mel_cache_dir"),
            speaker_embedding_cache_dir=self.cfg.data.tts.get("speaker_embedding_cache_dir"),
            index_cache_dir=self.cfg.data.tts.get("index_cache_dir"),
            speaker_id_mode=str(self.cfg.data.tts.get("speaker_id_mode", "stable_corpus_id")),
            speecht5_processor_name_or_path=speecht5_processor_name_or_path,
            speecht5_local_files_only=speecht5_local_files_only,
            speecht5_cache_dir=speecht5_cache_dir,
        )

    def _build_sampler(self, dataset: object, shuffle: bool, context: DistributedContext | None) -> DistributedSampler | None:
        if context is None or not context.is_distributed:
            return None
        return DistributedSampler(
            dataset,
            num_replicas=context.world_size,
            rank=context.local_rank,
            shuffle=shuffle,
            seed=int(self.cfg.seed),
        )

    def build_asr_dataloader(self, shuffle: bool = True, context: DistributedContext | None = None) -> tuple[DataLoader, DistributedSampler | None]:
        dataset = self.build_asr_dataset()
        sampler = self._build_sampler(dataset, shuffle=shuffle, context=context)
        dataloader = DataLoader(
            dataset,
            batch_size=int(self.cfg.data.asr.batch_size),
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            num_workers=int(self.cfg.data.asr.num_workers),
            collate_fn=_ASRMetadataCollator(self.tokenizer),
        )
        return dataloader, sampler

    def build_tts_dataloader(self, shuffle: bool = True, context: DistributedContext | None = None) -> tuple[DataLoader, DistributedSampler | None]:
        dataset = self.build_tts_dataset()
        sampler = self._build_sampler(dataset, shuffle=shuffle, context=context)
        dataloader = DataLoader(
            dataset,
            batch_size=int(self.cfg.data.tts.batch_size),
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            num_workers=int(self.cfg.data.tts.num_workers),
            collate_fn=TTSCollator(self.tokenizer),
        )
        return dataloader, sampler

    def build_asr_eval_dataloader(self) -> DataLoader:
        eval_split = self.cfg.data.asr.get("eval_split")
        eval_dataset_root = self.cfg.data.asr.get("eval_dataset_root")
        return DataLoader(
            self.build_asr_dataset(
                split_override=None if eval_split is None else _to_plain_value(eval_split),
                dataset_root_override=None if eval_dataset_root in (None, "", "null") else _to_plain_value(eval_dataset_root),
            ),
            batch_size=int(self.cfg.data.asr.get("eval_batch_size", self.cfg.data.asr.batch_size)),
            shuffle=False,
            num_workers=int(self.cfg.data.asr.num_workers),
            collate_fn=_ASRMetadataCollator(self.tokenizer),
        )

    def build_tts_eval_dataloader(self) -> DataLoader:
        eval_split = self.cfg.data.tts.get("eval_split")
        return DataLoader(
            self.build_tts_dataset(split_override=None if eval_split is None else _to_plain_value(eval_split)),
            batch_size=int(self.cfg.data.tts.get("eval_batch_size", self.cfg.data.tts.batch_size)),
            shuffle=False,
            num_workers=int(self.cfg.data.tts.num_workers),
            collate_fn=_TTSMetadataCollator(self.tokenizer),
        )

    def build_model(self) -> torch.nn.Module:
        if int(self.cfg.data.asr.n_mels) != int(self.cfg.data.tts.n_mels):
            raise ValueError("Unified models require matching ASR and TTS mel dimensions")

        base_common_kwargs = {
            "vocab_size": self.tokenizer.vocab_size,
            "sample_rate_hz": int(self.cfg.data.asr.sample_rate_hz),
            "n_fft": int(self.cfg.data.asr.n_fft),
            "hop_length": int(self.cfg.data.asr.hop_length),
            "win_length": int(self.cfg.data.asr.win_length),
            "n_mels": int(self.cfg.data.tts.n_mels),
        }

        model_name = str(self.cfg.model.name)
        if model_name == "unified_full_share":
            legacy_common_kwargs = base_common_kwargs | {
                "hidden_dim": int(self.cfg.model.hidden_dim),
                "encoder_layers": int(self.cfg.model.encoder_layers),
                "num_speakers": int(self.cfg.model.num_speakers),
                "speaker_embedding_dim": int(self.cfg.model.speaker_embedding_dim),
                "tts_condition_injection": str(self.cfg.model.tts_condition_injection),
            }
            return FullShareModel(**legacy_common_kwargs)
        if model_name == "unified_full_share_300m":
            canonical_common_kwargs = base_common_kwargs | {
                "d_model": int(self.cfg.model.d_model),
                "ffn_dim": int(self.cfg.model.ffn_dim),
                "num_heads": int(self.cfg.model.num_heads),
                "encoder_layers": int(self.cfg.model.encoder_layers),
                "decoder_layers": int(self.cfg.model.decoder_layers),
                "num_speakers": int(self.cfg.model.num_speakers),
                "speaker_embedding_dim": int(self.cfg.model.speaker_embedding_dim),
                "max_text_positions": int(self.cfg.model.max_text_positions),
                "max_speech_positions": int(self.cfg.model.max_speech_positions),
            }
            return CanonicalFullShareModel(**canonical_common_kwargs)
        if model_name == "unified_shared_trunk":
            legacy_common_kwargs = base_common_kwargs | {
                "hidden_dim": int(self.cfg.model.hidden_dim),
                "encoder_layers": int(self.cfg.model.encoder_layers),
                "num_speakers": int(self.cfg.model.num_speakers),
                "speaker_embedding_dim": int(self.cfg.model.speaker_embedding_dim),
                "tts_condition_injection": str(self.cfg.model.tts_condition_injection),
            }
            return SharedTrunkModel(**legacy_common_kwargs)
        if model_name == "unified_shared_trunk_300m":
            canonical_common_kwargs = base_common_kwargs | {
                "d_model": int(self.cfg.model.d_model),
                "ffn_dim": int(self.cfg.model.ffn_dim),
                "num_heads": int(self.cfg.model.num_heads),
                "encoder_layers": int(self.cfg.model.encoder_layers),
                "decoder_layers": int(self.cfg.model.decoder_layers),
                "num_speakers": int(self.cfg.model.num_speakers),
                "speaker_embedding_dim": int(self.cfg.model.speaker_embedding_dim),
                "max_text_positions": int(self.cfg.model.max_text_positions),
                "max_speech_positions": int(self.cfg.model.max_speech_positions),
            }
            return CanonicalSharedTrunkModel(**canonical_common_kwargs)
        if model_name == "unified_factorized":
            legacy_common_kwargs = base_common_kwargs | {
                "hidden_dim": int(self.cfg.model.hidden_dim),
                "encoder_layers": int(self.cfg.model.encoder_layers),
                "num_speakers": int(self.cfg.model.num_speakers),
                "speaker_embedding_dim": int(self.cfg.model.speaker_embedding_dim),
                "tts_condition_injection": str(self.cfg.model.tts_condition_injection),
            }
            return FactorizedShareModel(
                **legacy_common_kwargs,
                acoustic_dim=int(self.cfg.model.acoustic_dim),
                grl_scale=float(self.cfg.model.grl_scale),
            )
        if model_name == "unified_factorized_content_only_300m":
            canonical_common_kwargs = base_common_kwargs | {
                "d_model": int(self.cfg.model.d_model),
                "ffn_dim": int(self.cfg.model.ffn_dim),
                "num_heads": int(self.cfg.model.num_heads),
                "encoder_layers": int(self.cfg.model.encoder_layers),
                "decoder_layers": int(self.cfg.model.decoder_layers),
                "num_speakers": int(self.cfg.model.num_speakers),
                "speaker_embedding_dim": int(self.cfg.model.speaker_embedding_dim),
                "max_text_positions": int(self.cfg.model.max_text_positions),
                "max_speech_positions": int(self.cfg.model.max_speech_positions),
            }
            return CanonicalFactorizedContentOnlyModel(**canonical_common_kwargs)
        if model_name == "unified_speecht5_u1_factorized":
            if int(self.cfg.data.asr.sample_rate_hz) != int(self.cfg.data.tts.sample_rate_hz):
                raise ValueError(
                    "Unified SpeechT5 U1 factorized row requires matching ASR/TTS sample rates, received "
                    f"asr.sample_rate_hz={self.cfg.data.asr.sample_rate_hz} and "
                    f"tts.sample_rate_hz={self.cfg.data.tts.sample_rate_hz}"
                )
            cache_dir = self.cfg.model.get("cache_dir")
            trainable_modules, future_unfreeze_modules = _resolve_u1_factorized_route_freeze_modules(self.cfg)
            return UnifiedSpeechT5U1FactorizedModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                sample_rate_hz=int(self.cfg.data.asr.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=trainable_modules,
                future_unfreeze_modules=future_unfreeze_modules,
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
                shared_content_ffn_dim=int(self.cfg.model.shared_content_ffn_dim),
                shared_content_dropout=float(self.cfg.model.shared_content_dropout),
            )
        if model_name == "unified_speecht5_u2_factorized":
            if int(self.cfg.data.asr.sample_rate_hz) != int(self.cfg.data.tts.sample_rate_hz):
                raise ValueError(
                    "Unified SpeechT5 U2 factorized row requires matching ASR/TTS sample rates, received "
                    f"asr.sample_rate_hz={self.cfg.data.asr.sample_rate_hz} and "
                    f"tts.sample_rate_hz={self.cfg.data.tts.sample_rate_hz}"
                )
            cache_dir = self.cfg.model.get("cache_dir")
            trainable_modules, future_unfreeze_modules = _resolve_u2_factorized_route_freeze_modules(self.cfg)
            u2_model_class = _load_u2_factorized_model_class()
            return u2_model_class(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                sample_rate_hz=int(self.cfg.data.asr.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=trainable_modules,
                future_unfreeze_modules=future_unfreeze_modules,
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
                shared_encoder_init_source=str(self.cfg.model.shared_encoder_init_source),
            )
        if model_name == "unified_speecht5_u_full":
            if int(self.cfg.data.asr.sample_rate_hz) != int(self.cfg.data.tts.sample_rate_hz):
                raise ValueError(
                    "Unified SpeechT5 U_full row requires matching ASR/TTS sample rates, received "
                    f"asr.sample_rate_hz={self.cfg.data.asr.sample_rate_hz} and "
                    f"tts.sample_rate_hz={self.cfg.data.tts.sample_rate_hz}"
                )
            cache_dir = self.cfg.model.get("cache_dir")
            official_base_converted_dir = self.cfg.model.get("official_base_converted_dir")
            trainable_modules, future_unfreeze_modules = _resolve_u_full_route_freeze_modules(self.cfg)
            return UnifiedSpeechT5UFullModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                official_base_repo_id=str(self.cfg.model.official_base_repo_id),
                official_base_checkpoint_file=str(self.cfg.model.official_base_checkpoint_file),
                shared_backbone_init_strategy=str(self.cfg.model.shared_backbone_init_strategy),
                shared_backbone_init_source=str(self.cfg.model.shared_backbone_init_source),
                sample_rate_hz=int(self.cfg.data.asr.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=trainable_modules,
                future_unfreeze_modules=future_unfreeze_modules,
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
                official_base_converted_dir=(
                    None
                    if official_base_converted_dir in (None, "", "null")
                    else str(official_base_converted_dir)
                ),
            )
        if model_name == "unified_speecht5_u3_full_share":
            if int(self.cfg.data.asr.sample_rate_hz) != int(self.cfg.data.tts.sample_rate_hz):
                raise ValueError(
                    "Unified SpeechT5 U3 full-share row requires matching ASR/TTS sample rates, received "
                    f"asr.sample_rate_hz={self.cfg.data.asr.sample_rate_hz} and "
                    f"tts.sample_rate_hz={self.cfg.data.tts.sample_rate_hz}"
                )
            cache_dir = self.cfg.model.get("cache_dir")
            official_base_converted_dir = self.cfg.model.get("official_base_converted_dir")
            trainable_modules, future_unfreeze_modules = _resolve_u3_full_share_route_freeze_modules(self.cfg)
            return UnifiedSpeechT5U3FullShareModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                official_base_repo_id=str(self.cfg.model.official_base_repo_id),
                official_base_checkpoint_file=str(self.cfg.model.official_base_checkpoint_file),
                official_base_converted_dir=(
                    None
                    if official_base_converted_dir in (None, "", "null")
                    else str(official_base_converted_dir)
                ),
                sample_rate_hz=int(self.cfg.data.asr.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=trainable_modules,
                future_unfreeze_modules=future_unfreeze_modules,
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
            )
        raise KeyError(f"Unsupported unified model: {model_name}")

    def _flatten_targets(self, text_tokens: torch.Tensor, text_lens: torch.Tensor) -> torch.Tensor:
        return torch.cat([text_tokens[index, : text_lens[index]] for index in range(text_tokens.shape[0])], dim=0)

    def _masked_l1(self, prediction: torch.Tensor, target: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
        max_frames = prediction.shape[1]
        mask = torch.arange(max_frames, device=prediction.device).unsqueeze(0) < mel_lens.unsqueeze(1)
        expanded_mask = mask.unsqueeze(-1).expand_as(prediction)
        return torch.abs(prediction - target).mul(expanded_mask).sum() / expanded_mask.sum().clamp_min(1)

    def _schedule(self) -> list[str]:
        training_modalities = _resolve_unified_training_modalities(self.cfg)
        if training_modalities in {"asr", "tts"}:
            return [training_modalities]
        policy = str(self.cfg.experiment.get("multitask_sampling", "alternating"))
        if policy == "alternating":
            return ["asr", "tts"]
        if policy == "ratio":
            asr_steps = int(self.cfg.experiment.get("asr_steps_per_cycle", 1))
            tts_steps = int(self.cfg.experiment.get("tts_steps_per_cycle", 1))
            if asr_steps <= 0 or tts_steps <= 0:
                raise ValueError("Ratio multitask sampling requires positive asr_steps_per_cycle and tts_steps_per_cycle")
            return ["asr"] * asr_steps + ["tts"] * tts_steps
        raise ValueError(f"Unsupported multitask sampling policy: {policy}")

    def _iter_batches(self, dataloader: DataLoader, sampler: DistributedSampler | None) -> Iterator[object]:
        epoch = 0
        while True:
            if sampler is not None:
                sampler.set_epoch(epoch)
            for batch in dataloader:
                yield batch
            epoch += 1

    def _run_asr_step(
        self,
        model: torch.nn.Module,
        batch: ASRBatch,
        speaker_id: torch.Tensor,
        ctc_loss: torch.nn.CTCLoss,
        zc_speaker_adv_loss_weight: float,
        za_speaker_cls_loss_weight: float,
    ) -> UnifiedStepOutput:
        output = model.forward_asr(batch)
        if getattr(model, "uses_native_asr_loss", False):
            total_loss = output["loss"]
            sequence_frames = float(output["logits"].shape[1]) if "logits" in output else float(batch.audio_lens.max().item())
            return UnifiedStepOutput(
                losses={
                    "native_model_loss": float(total_loss.item()),
                    "total": float(total_loss.item()),
                },
                metrics={"sequence_frames": sequence_frames},
                artifacts={"total_loss": total_loss},
            )
        log_probs = F.log_softmax(output["logits"], dim=-1).transpose(0, 1)
        targets = self._flatten_targets(batch.text_tokens, batch.text_lens)
        losses = {
            "ctc": ctc_loss(log_probs, targets, output["logit_lens"], batch.text_lens)
            * resolve_asr_ctc_loss_weight(self.cfg),
        }
        if str(self.cfg.model.name) == "unified_factorized":
            losses.update(
                compute_factorization_losses(
                    zc_speaker_logits=output.get("speaker_logits_zc"),
                    za_speaker_logits=output.get("speaker_logits_za"),
                    f0_prediction=output.get("f0_prediction"),
                    energy_prediction=output.get("energy_prediction"),
                    speaker_id=speaker_id,
                    audio=batch.audio,
                    audio_lens=batch.audio_lens,
                    sample_rate_hz=int(self.cfg.data.asr.sample_rate_hz),
                    zc_speaker_adv_loss_weight=zc_speaker_adv_loss_weight,
                    za_speaker_cls_loss_weight=za_speaker_cls_loss_weight,
                    f0_loss_weight=float(self.cfg.model.f0_loss_weight),
                    energy_loss_weight=float(self.cfg.model.energy_loss_weight),
                )
            )
        total_loss = sum(losses.values())
        return UnifiedStepOutput(
            losses={name: float(value.item()) for name, value in losses.items()} | {"total": float(total_loss.item())},
            metrics={"sequence_frames": float(output["logits"].shape[1])},
            artifacts={"total_loss": total_loss},
        )

    def _run_tts_step(self, model: torch.nn.Module, batch: TTSBatch) -> UnifiedStepOutput:
        output = model.forward_tts(batch)
        if getattr(model, "uses_native_tts_loss", False):
            total_loss = output["loss"]
            return UnifiedStepOutput(
                losses={
                    "native_model_loss": float(total_loss.item()),
                    "total": float(total_loss.item()),
                },
                metrics={"mel_frames": float(batch.mel_lens.max().item())},
                artifacts={"total_loss": total_loss},
            )
        mel_loss = self._masked_l1(output["mel"], batch.mel, batch.mel_lens)
        length_loss = torch.zeros((), device=batch.mel.device)
        if "predicted_mel_lens_float" in output:
            length_loss = F.l1_loss(output["predicted_mel_lens_float"], batch.mel_lens.float())
        length_loss_weight = float(self.cfg.model.get("length_loss_weight", 0.05))
        total_loss = mel_loss + length_loss * length_loss_weight
        return UnifiedStepOutput(
            losses={
                "mel": float(mel_loss.item()),
                "length": float(length_loss.item()),
                "total": float(total_loss.item()),
            },
            metrics={"mel_frames": float(batch.mel_lens.max().item())},
            artifacts={"total_loss": total_loss},
        )

    def _checkpoint_payload(
        self,
        model: torch.nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> dict[str, object]:
        return {
            "task_name": str(self.cfg.task.name),
            "model_name": str(self.cfg.model.name),
            "completed_steps": completed_steps,
            "last_loss": last_loss,
            "config": OmegaConf.to_container(self.cfg, resolve=True),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }

    def _resolve_readout_steps(self) -> tuple[int, ...]:
        configured = self.cfg.experiment.get("readout_steps", [])
        if configured in (None, "", "null"):
            return ()
        return tuple(sorted({int(step) for step in configured if int(step) > 0}))

    def _readout_checkpoint_path(self, checkpoint_path: Path, completed_steps: int) -> Path:
        return checkpoint_path.with_name(f"{checkpoint_path.stem}_step{completed_steps}{checkpoint_path.suffix}")

    def _maybe_save_readout_checkpoint(
        self,
        context: DistributedContext,
        model: torch.nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> Path | None:
        checkpoint_path = resolve_unified_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return None
        if completed_steps not in self._resolve_readout_steps():
            return None
        readout_path = self._readout_checkpoint_path(checkpoint_path, completed_steps)
        if context.is_primary:
            readout_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self._checkpoint_payload(model, optimizer, completed_steps, last_loss), readout_path)
        if context.is_distributed and dist.is_initialized():
            dist.barrier()
        return readout_path

    def _maybe_load_checkpoint(self, model: torch.nn.Module, optimizer: AdamW, device: torch.device) -> int:
        checkpoint_path = resolve_unified_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return 0
        if not bool(self.cfg.experiment.get("resume_from_checkpoint", False)):
            return 0
        if not checkpoint_path.exists():
            return 0
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if bool(self.cfg.experiment.get("resume_optimizer_state", True)):
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return int(checkpoint.get("completed_steps", 0))

    def _maybe_save_checkpoint(
        self,
        context: DistributedContext,
        model: torch.nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> Path | None:
        checkpoint_path = resolve_unified_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return None
        if context.is_primary:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self._checkpoint_payload(model, optimizer, completed_steps, last_loss), checkpoint_path)
        if context.is_distributed and dist.is_initialized():
            dist.barrier()
        return checkpoint_path

    def run_train(self, max_steps: int) -> dict[str, object]:
        context = _setup_training_context(self.cfg)
        completed_steps = 0
        checkpoint_path: Path | None = None

        try:
            model = self.build_model().to(context.device)
            canonical_metadata = _canonical_metadata_summary(model)
            optimizer = AdamW(
                model.parameters(),
                lr=float(self.cfg.trainer.get("learning_rate", 1.0e-3)),
                weight_decay=float(self.cfg.trainer.get("weight_decay", 0.0)),
            )
            resumed_steps = self._maybe_load_checkpoint(model, optimizer, context.device)
            reporter = TrainProgressReporter(
                task_name=str(self.cfg.task.name),
                max_steps=max_steps,
                start_step=resumed_steps,
                log_every_n_steps=int(self.cfg.trainer.get("log_every_n_steps", 100)),
                is_primary=context.is_primary,
            )
            reporter.log_start(extra_metrics={"learning_rate": optimizer.param_groups[0]["lr"]})
            ctc_loss = torch.nn.CTCLoss(blank=self.tokenizer.token_to_id["<pad>"], zero_infinity=True)
            last_loss = 0.0
            asr_steps = 0
            tts_steps = 0
            readout_paths: list[Path] = []

            schedule = self._schedule()
            training_modalities = _resolve_unified_training_modalities(self.cfg)
            schedule_set = set(schedule)
            asr_iter = None
            tts_iter = None
            if "asr" in schedule_set:
                asr_loader, asr_sampler = self.build_asr_dataloader(shuffle=True, context=context)
                asr_iter = self._iter_batches(asr_loader, asr_sampler)
            if "tts" in schedule_set:
                tts_loader, tts_sampler = self.build_tts_dataloader(shuffle=True, context=context)
                tts_iter = self._iter_batches(tts_loader, tts_sampler)
            for step_index in range(max_steps):
                completed_steps = resumed_steps + step_index + 1
                step_name = schedule[step_index % len(schedule)]
                zc_speaker_adv_loss_weight, za_speaker_cls_loss_weight = resolve_staged_speaker_loss_weights(
                    self.cfg,
                    step_index=step_index,
                    max_steps=max_steps,
                )
                optimizer.zero_grad(set_to_none=True)
                if step_name == "asr":
                    if asr_iter is None:
                        raise RuntimeError("Unified training schedule requested an ASR step without building the ASR dataloader")
                    collated = next(asr_iter)
                    batch = _move_asr_batch(collated.batch, context.device)
                    metadata = _move_asr_metadata(collated.metadata, context.device)
                    step_output = self._run_asr_step(
                        model,
                        batch,
                        metadata.speaker_id,
                        ctc_loss,
                        zc_speaker_adv_loss_weight=zc_speaker_adv_loss_weight,
                        za_speaker_cls_loss_weight=za_speaker_cls_loss_weight,
                    )
                    asr_steps += 1
                else:
                    if tts_iter is None:
                        raise RuntimeError("Unified training schedule requested a TTS step without building the TTS dataloader")
                    batch = _move_tts_batch(next(tts_iter), context.device)
                    step_output = self._run_tts_step(model, batch)
                    tts_steps += 1
                total_loss = step_output.artifacts["total_loss"]
                total_loss.backward()
                _average_gradients(model, context)
                apply_shared_grad_scale(model, shared_grad_scale=resolve_shared_grad_scale(self.cfg))
                optimizer.step()
                last_loss = float(total_loss.item())
                readout_path = self._maybe_save_readout_checkpoint(
                    context=context,
                    model=model,
                    optimizer=optimizer,
                    completed_steps=completed_steps,
                    last_loss=last_loss,
                )
                if readout_path is not None:
                    readout_paths.append(readout_path)
                reporter.log_step(
                    completed_steps,
                    {
                        "loss": last_loss,
                        "step_type": step_name,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "asr_steps": asr_steps,
                        "tts_steps": tts_steps,
                        **step_output.losses,
                        **step_output.metrics,
                    },
                )

            checkpoint_path = self._maybe_save_checkpoint(
                context=context,
                model=model,
                optimizer=optimizer,
                completed_steps=completed_steps,
                last_loss=last_loss,
            )
            summary: dict[str, object] = {
                "status": "completed",
                "completed_steps": float(completed_steps),
                "last_loss": last_loss,
                "asr_steps": float(asr_steps),
                "tts_steps": float(tts_steps),
                "training_modalities": training_modalities,
                "checkpoint_saved": float(checkpoint_path is not None),
                "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
                "readout_checkpoint_count": float(len(readout_paths)),
                "readout_checkpoint_paths": json.dumps([str(path) for path in readout_paths]),
            }
            summary.update(canonical_metadata)
            return summary
        finally:
            _teardown_training_context(context)


def load_unified_checkpoint(cfg: DictConfig, device: torch.device | None = None) -> tuple[UnifiedTask, torch.nn.Module, dict[str, object]]:
    checkpoint_path = resolve_unified_checkpoint_path(cfg)
    if checkpoint_path is None:
        raise ValueError("Unified checkpoint-backed runs require experiment.checkpoint_path")
    map_location = "cpu" if device is None else device
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("task_name") != str(cfg.task.name):
        raise ValueError(f"Checkpoint task mismatch: {checkpoint.get('task_name')} != {cfg.task.name}")
    if checkpoint.get("model_name") != str(cfg.model.name):
        raise ValueError(f"Checkpoint model mismatch: {checkpoint.get('model_name')} != {cfg.model.name}")
    task = UnifiedTask(cfg)
    model = task.build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model = model.to(device)
    return task, model, checkpoint


def run_unified_evaluation(cfg: DictConfig) -> dict[str, object]:
    checkpoint_path = resolve_unified_checkpoint_path(cfg)
    if checkpoint_path is None:
        raise ValueError("Unified evaluation requires experiment.checkpoint_path")
    if bool(cfg.experiment.get("dry_run", False)):
        return {"status": "dry_run", "checkpoint_path": str(checkpoint_path)}
    if _secondary_worker():
        return {"status": "worker_idle", "checkpoint_path": str(checkpoint_path)}

    device = _resolve_device()
    task, model, checkpoint = load_unified_checkpoint(cfg, device=device)
    canonical_metadata = _canonical_metadata_summary(model)
    model.eval()
    eval_modalities = _resolve_unified_eval_modalities(cfg)
    evaluate_asr = "asr" in eval_modalities
    evaluate_tts = "tts" in eval_modalities
    compute_asr_beam_metrics = evaluate_asr and bool(cfg.experiment.get("compute_asr_beam_metrics", True))
    tts_metric_examples = max(0, int(cfg.experiment.get("tts_metric_examples", 0)))
    tts_save_artifacts = bool(cfg.experiment.get("tts_save_artifacts", True))
    tts_eval_profile = str(cfg.experiment.get("tts_eval_profile", "full"))
    tts_mel_backend_name = str(cfg.data.tts.get("mel_backend", DEFAULT_TTS_MEL_BACKEND))
    tts_waveform_backend_name = str(cfg.experiment.get("tts_waveform_backend", DEFAULT_TTS_WAVEFORM_BACKEND))
    use_native_asr_route_eval = evaluate_asr and getattr(model, "uses_generate_asr", False)
    ctc_loss = torch.nn.CTCLoss(blank=task.tokenizer.token_to_id["<pad>"], zero_infinity=True)
    asr_loader = task.build_asr_eval_dataloader() if evaluate_asr else None
    tts_loader = task.build_tts_eval_dataloader() if evaluate_tts else None
    max_eval_batches = int(cfg.experiment.get("eval_batches", 1))
    eval_progress_every_n_batches = int(cfg.experiment.get("eval_progress_every_n_batches", 0))
    if eval_progress_every_n_batches < 0:
        raise ValueError(
            f"experiment.eval_progress_every_n_batches must be non-negative, received {eval_progress_every_n_batches}"
        )
    eval_summary_path = cfg.experiment.get("eval_summary_path")
    artifact_root = cfg.experiment.get("artifact_root")
    artifact_limit = int(cfg.experiment.get("tts_artifact_examples", 4))
    asr_loss_total = 0.0
    tts_mel_total = 0.0
    asr_batches = 0
    tts_batches = 0
    teacher_forced_trimmed_mels: list[torch.Tensor] = []
    tts_trimmed_mels: list[torch.Tensor] = []
    tts_reference_mels: list[torch.Tensor] = []
    tts_utterance_ids: list[str] = []
    tts_predicted_lens: list[torch.Tensor] = []
    tts_reference_lens: list[torch.Tensor] = []
    tts_references: list[str] = []
    blank_argmax_total = 0.0
    blank_mass_total = 0.0
    total_frames = 0
    references: list[str] = []
    greedy_hypotheses: list[str] = []
    beam_hypotheses: list[str] = []
    asr_utterance_ids: list[str] = []
    beam_size = int(cfg.experiment.get("asr_beam_size", 4))
    decode_limit = int(cfg.experiment.get("asr_decode_examples", 8))
    blank_id = task.tokenizer.token_to_id["<pad>"]
    resolved_artifact_root = (
        Path(str(artifact_root))
        if artifact_root not in (None, "", "null")
        else checkpoint_path.parent / f"{checkpoint_path.stem}_artifacts"
    )
    checkpoint_step = float(checkpoint.get("completed_steps", 0))
    from time import perf_counter
    started_at = perf_counter()
    summary_stage_timings: dict[str, float] = {}

    def _persist_running_eval_summary(stage_name: str, stage_event: str = "progress", **extra: float | str) -> None:
        running_summary: dict[str, float | str] = {
            "status": "running",
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_step": checkpoint_step,
            "asr_eval_batches": float(asr_batches),
            "tts_eval_batches": float(tts_batches),
            "tts_generated_examples": float(len(tts_trimmed_mels)),
            "tts_artifact_root": str(resolved_artifact_root),
            "unified_eval_substage": stage_name,
            "unified_eval_substage_event": stage_event,
            "unified_eval_elapsed_sec": round(perf_counter() - started_at, 6),
            "unified_eval_stage_timings_json": json.dumps(summary_stage_timings, sort_keys=True),
        }
        running_summary.update(extra)
        _persist_eval_summary(eval_summary_path, running_summary)

    def _build_summary_progress_callback(summary_prefix: str):
        def _callback(stage_name: str, payload: dict[str, float | str]) -> None:
            stage_key = f"{summary_prefix}.{stage_name}"
            stage_event = str(payload.get("event", "progress"))
            if "stage_elapsed_sec" in payload:
                summary_stage_timings[stage_key] = float(payload["stage_elapsed_sec"])
            summary_payload = {
                f"unified_eval_{key}": value
                for key, value in payload.items()
                if key != "event"
            }
            _persist_running_eval_summary(stage_key, stage_event=stage_event, **summary_payload)
            if eval_progress_every_n_batches > 0:
                elapsed_suffix = ""
                if "stage_elapsed_sec" in payload:
                    elapsed_suffix = f" stage_elapsed_sec={float(payload['stage_elapsed_sec']):.3f}"
                print(f"[unified_eval] stage={stage_key} event={stage_event}{elapsed_suffix}", flush=True)

        return _callback

    with torch.no_grad():
        if evaluate_asr and asr_loader is not None:
            _persist_running_eval_summary("collect_asr_batches", stage_event="start")
            if use_native_asr_route_eval:
                for collated in _limit_batches(asr_loader, max_eval_batches):
                    batch = _move_asr_batch(collated.batch, device)
                    output = model.forward_asr(batch)
                    greedy_output = model.generate_asr(batch, num_beams=1)
                    beam_output = model.generate_asr(batch, num_beams=beam_size) if compute_asr_beam_metrics else None
                    if batch.texts is None:
                        raise ValueError("Unified SpeechT5 U1 ASR evaluation requires raw texts from ASRCollator")
                    asr_utterance_ids.extend(collated.metadata.utterance_id)
                    references.extend(batch.texts)
                    greedy_hypotheses.extend([str(item).strip() for item in greedy_output["hypotheses"]])
                    if beam_output is not None:
                        beam_hypotheses.extend([str(item).strip() for item in beam_output["hypotheses"]])
                    asr_loss_total += float(output["loss"].item())
                    asr_batches += 1
                    _persist_running_eval_summary("collect_asr_batches")
                    if eval_progress_every_n_batches > 0 and asr_batches % eval_progress_every_n_batches == 0:
                        print(
                            f"[unified_eval] asr_batches={asr_batches} checkpoint={checkpoint_path.name}",
                            flush=True,
                        )
            else:
                for collated in _limit_batches(asr_loader, max_eval_batches):
                    batch = _move_asr_batch(collated.batch, device)
                    output = model.forward_asr(batch)
                    probabilities = F.softmax(output["logits"], dim=-1)
                    argmax_tokens = output["logits"].argmax(dim=-1)
                    for row_probabilities, row_argmax, row_length in zip(
                        probabilities, argmax_tokens, output["logit_lens"], strict=True
                    ):
                        length = int(row_length.item())
                        blank_argmax_total += float((row_argmax[:length] == blank_id).float().sum().item())
                        blank_mass_total += float(row_probabilities[:length, blank_id].sum().item())
                        total_frames += length
                    log_probs = F.log_softmax(output["logits"], dim=-1).transpose(0, 1)
                    targets = task._flatten_targets(batch.text_tokens, batch.text_lens)
                    asr_loss_total += float(ctc_loss(log_probs, targets, output["logit_lens"], batch.text_lens).item())
                    asr_utterance_ids.extend(collated.metadata.utterance_id)
                    references.extend(decode_references(task.tokenizer, batch.text_tokens, batch.text_lens))
                    greedy_hypotheses.extend(ctc_greedy_decode(task.tokenizer, output["logits"], output["logit_lens"]))
                    if compute_asr_beam_metrics:
                        beam_hypotheses.extend(
                            ctc_beam_decode(task.tokenizer, output["logits"], output["logit_lens"], beam_size=beam_size)
                        )
                    asr_batches += 1
                    _persist_running_eval_summary("collect_asr_batches")
                    if eval_progress_every_n_batches > 0 and asr_batches % eval_progress_every_n_batches == 0:
                        print(
                            f"[unified_eval] asr_batches={asr_batches} checkpoint={checkpoint_path.name}",
                            flush=True,
                        )

        if evaluate_tts and tts_loader is not None:
            _persist_running_eval_summary("collect_tts_batches", stage_event="start")
            for collated in _limit_batches(tts_loader, max_eval_batches):
                metadata: TTSBatchMetadata = collated.metadata
                moved_batch = _move_tts_batch(collated.batch, device)
                output = model.forward_tts(moved_batch)
                tts_mel_total += compute_mel_l1(output["mel"], moved_batch.mel, moved_batch.mel_lens)
                teacher_forced_trimmed_mels.extend(
                    trim_reference_mels(output["mel"], moved_batch.mel_lens.detach().cpu())
                )
                if hasattr(model, "generate_tts"):
                    generated_output = model.generate_tts(moved_batch)
                else:
                    generated_output = {
                        "mel": output["mel"],
                        "predicted_mel_lens": moved_batch.mel_lens,
                    }
                generated_lens = generated_output["predicted_mel_lens"].detach().cpu()
                tts_trimmed_mels.extend(trim_generated_mels(generated_output["mel"], generated_lens))
                tts_reference_mels.extend(trim_reference_mels(moved_batch.mel, moved_batch.mel_lens.detach().cpu()))
                tts_utterance_ids.extend(metadata.utterance_id)
                tts_references.extend(decode_references(task.tokenizer, moved_batch.text_tokens, moved_batch.text_lens))
                tts_predicted_lens.append(generated_lens)
                tts_reference_lens.append(moved_batch.mel_lens.detach().cpu())
                tts_batches += 1
                _persist_running_eval_summary("collect_tts_batches")
                if eval_progress_every_n_batches > 0 and tts_batches % eval_progress_every_n_batches == 0:
                    print(
                        f"[unified_eval] tts_batches={tts_batches} generated_examples={len(tts_trimmed_mels)} checkpoint={checkpoint_path.name}",
                        flush=True,
                    )

    summary: dict[str, object] = {
        "status": "completed",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": float(checkpoint.get("completed_steps", 0)),
        "asr_eval_dataset_name": str(cfg.data.asr.get("dataset_name", "unknown")),
        "asr_train_split": _normalize_split_for_summary(cfg.data.asr.get("split")),
        "asr_eval_split": str(cfg.data.asr.get("eval_split", cfg.data.asr.get("split", "unknown"))),
        "tts_eval_dataset_name": str(cfg.data.tts.get("dataset_name", "unknown")),
        "tts_train_split": _normalize_split_for_summary(cfg.data.tts.get("split")),
        "tts_eval_split": str(cfg.data.tts.get("eval_split", cfg.data.tts.get("split", "unknown"))),
        "tts_secondary_eval_split": str(cfg.data.tts.get("secondary_eval_split", "null")),
        "tts_reference_mode": str(cfg.data.tts.get("reference_mode", "none")),
        "tts_reference_splits": _normalize_split_for_summary(
            cfg.data.tts.get("reference_splits", cfg.data.tts.get("eval_split", cfg.data.tts.get("split")))
        ),
        "tts_speaker_embedding_backend": str(cfg.model.get("speaker_embedding_backend", "none")),
        "tts_speaker_embedding_cache_dir": str(cfg.data.tts.get("speaker_embedding_cache_dir", "null")),
    }

    if evaluate_asr:
        greedy_non_empty_rate = 0.0 if not greedy_hypotheses else sum(1 for text in greedy_hypotheses if text != "") / len(greedy_hypotheses)
        greedy_wer = compute_wer(references, greedy_hypotheses)
        greedy_cer = compute_cer(references, greedy_hypotheses)
        if use_native_asr_route_eval:
            beam_non_empty_rate = (
                0.0 if not beam_hypotheses else sum(1 for text in beam_hypotheses if text != "") / len(beam_hypotheses)
            )
            beam_wer = compute_wer(references, beam_hypotheses) if compute_asr_beam_metrics else greedy_wer
            beam_cer = compute_cer(references, beam_hypotheses) if compute_asr_beam_metrics else greedy_cer
            decode_sample_count = save_decode_samples(
                artifact_root=resolved_artifact_root,
                utterance_ids=asr_utterance_ids,
                references=references,
                greedy_hypotheses=greedy_hypotheses,
                beam_hypotheses=beam_hypotheses if compute_asr_beam_metrics else greedy_hypotheses,
                limit=decode_limit,
            )
            summary.update(
                {
                    "asr_backend": "speecht5_seq2seq",
                    "asr_eval_batches": float(asr_batches),
                    "asr_seq2seq_loss": 0.0 if asr_batches == 0 else asr_loss_total / asr_batches,
                    "asr_greedy_non_empty_rate": greedy_non_empty_rate,
                    "asr_wer": greedy_wer,
                    "asr_cer": greedy_cer,
                    "asr_greedy_wer": greedy_wer,
                    "asr_greedy_cer": greedy_cer,
                    "asr_decode_sample_count": float(decode_sample_count),
                    "asr_decode_sample_path": str(resolved_artifact_root / "decode_samples.json"),
                }
            )
            if compute_asr_beam_metrics:
                summary.update(
                    {
                        "asr_beam_non_empty_rate": beam_non_empty_rate,
                        "asr_beam_wer": beam_wer,
                        "asr_beam_cer": beam_cer,
                    }
                )
        else:
            summary.update(
                {
                    "asr_eval_batches": float(asr_batches),
                    "asr_ctc_loss": 0.0 if asr_batches == 0 else asr_loss_total / asr_batches,
                    "asr_blank_argmax_rate": 0.0 if total_frames == 0 else blank_argmax_total / total_frames,
                    "asr_blank_probability_mass": 0.0 if total_frames == 0 else blank_mass_total / total_frames,
                    "asr_greedy_non_empty_rate": greedy_non_empty_rate,
                    "asr_wer": greedy_wer,
                    "asr_cer": greedy_cer,
                    "asr_greedy_wer": greedy_wer,
                    "asr_greedy_cer": greedy_cer,
                }
            )
            if compute_asr_beam_metrics:
                beam_non_empty_rate = 0.0 if not beam_hypotheses else sum(1 for text in beam_hypotheses if text != "") / len(beam_hypotheses)
                beam_wer = compute_wer(references, beam_hypotheses)
                beam_cer = compute_cer(references, beam_hypotheses)
                decode_sample_count = save_decode_samples(
                    artifact_root=resolved_artifact_root,
                    utterance_ids=asr_utterance_ids,
                    references=references,
                    greedy_hypotheses=greedy_hypotheses,
                    beam_hypotheses=beam_hypotheses,
                    limit=decode_limit,
                )
                summary.update(
                    {
                        "asr_beam_non_empty_rate": beam_non_empty_rate,
                        "asr_beam_wer": beam_wer,
                        "asr_beam_cer": beam_cer,
                        "asr_decode_sample_count": float(decode_sample_count),
                        "asr_decode_sample_path": str(resolved_artifact_root / "decode_samples.json"),
                    }
                )

    if evaluate_tts:
        predicted_stack = torch.cat(tts_predicted_lens, dim=0) if tts_predicted_lens else torch.zeros(0, dtype=torch.long)
        reference_stack = torch.cat(tts_reference_lens, dim=0) if tts_reference_lens else torch.zeros(0, dtype=torch.long)
        artifact_count = 0
        if tts_save_artifacts:
            artifact_count = save_tts_artifacts(
                trimmed_mels=tts_trimmed_mels,
                utterance_ids=tts_utterance_ids,
                artifact_root=resolved_artifact_root,
                sample_rate_hz=int(cfg.data.tts.sample_rate_hz),
                n_fft=int(cfg.data.tts.n_fft),
                hop_length=int(cfg.data.tts.hop_length),
                win_length=int(cfg.data.tts.win_length),
                n_mels=int(cfg.data.tts.n_mels),
                mel_backend_name=tts_mel_backend_name,
                waveform_backend_name=tts_waveform_backend_name,
                limit=artifact_limit,
                device=device,
            )
        metric_limit = None if tts_metric_examples <= 0 else tts_metric_examples
        expensive_teacher_forced_trimmed_mels = teacher_forced_trimmed_mels[:metric_limit]
        expensive_trimmed_mels = tts_trimmed_mels[:metric_limit]
        expensive_reference_mels = tts_reference_mels[:metric_limit]
        expensive_references = tts_references[:metric_limit]
        teacher_forced_tts_summary = summarize_generated_tts_outputs(
            predicted_mels=expensive_teacher_forced_trimmed_mels,
            reference_mels=expensive_reference_mels,
            references=expensive_references,
            sample_rate_hz=int(cfg.data.tts.sample_rate_hz),
            n_fft=int(cfg.data.tts.n_fft),
            hop_length=int(cfg.data.tts.hop_length),
            win_length=int(cfg.data.tts.win_length),
            n_mels=int(cfg.data.tts.n_mels),
            mel_backend_name=tts_mel_backend_name,
            waveform_backend_name=tts_waveform_backend_name,
            asr_backend_name=str(cfg.experiment.get("tts_intelligibility_backend", DEFAULT_TTS_ASR_BACKEND)),
            eval_profile=tts_eval_profile,
            device=device,
            asr_batch_size=int(cfg.experiment.get("tts_intelligibility_batch_size", 8)),
            progress_callback=_build_summary_progress_callback("teacher_forced"),
        )
        generated_tts_summary = summarize_generated_tts_outputs(
            predicted_mels=expensive_trimmed_mels,
            reference_mels=expensive_reference_mels,
            references=expensive_references,
            sample_rate_hz=int(cfg.data.tts.sample_rate_hz),
            n_fft=int(cfg.data.tts.n_fft),
            hop_length=int(cfg.data.tts.hop_length),
            win_length=int(cfg.data.tts.win_length),
            n_mels=int(cfg.data.tts.n_mels),
            mel_backend_name=tts_mel_backend_name,
            waveform_backend_name=tts_waveform_backend_name,
            asr_backend_name=str(cfg.experiment.get("tts_intelligibility_backend", DEFAULT_TTS_ASR_BACKEND)),
            eval_profile=tts_eval_profile,
            device=device,
            asr_batch_size=int(cfg.experiment.get("tts_intelligibility_batch_size", 8)),
            progress_callback=_build_summary_progress_callback("free_running"),
        )
        summary.update(
            {
                "tts_eval_batches": float(tts_batches),
                "tts_generated_examples": float(len(tts_trimmed_mels)),
                "tts_mel_l1": 0.0 if tts_batches == 0 else tts_mel_total / tts_batches,
                "teacher_forced_tts_mel_l1": 0.0 if tts_batches == 0 else tts_mel_total / tts_batches,
                "tts_finite_output_rate": compute_finite_output_rate(tts_trimmed_mels),
                "tts_non_silent_rate": compute_non_silent_rate(tts_trimmed_mels),
                "tts_duration_ratio_median": compute_duration_ratio_median(predicted_stack, reference_stack),
                "tts_collapsed_output_rate": compute_collapsed_output_rate(tts_trimmed_mels),
                "tts_artifact_count": float(artifact_count),
                "tts_artifact_root": str(resolved_artifact_root),
            }
        )
        summary.update(
            {
                key: value
                for key, value in prefix_tts_summary_keys(teacher_forced_tts_summary, "teacher_forced").items()
                if isinstance(value, (float, str))
            }
        )
        summary.update(
            {
                key: value
                for key, value in prefix_tts_summary_keys(generated_tts_summary, "free_running").items()
                if isinstance(value, (float, str))
            }
        )
        summary.update(generated_tts_summary)

    summary.update(canonical_metadata)
    summary["unified_eval_elapsed_sec"] = round(perf_counter() - started_at, 6)
    summary["unified_eval_stage_timings_json"] = json.dumps(summary_stage_timings, sort_keys=True)
    _persist_eval_summary(eval_summary_path, {key: value for key, value in summary.items() if isinstance(value, (float, str))})
    return summary


def run_unified_probe(cfg: DictConfig) -> dict[str, object]:
    checkpoint_path = resolve_unified_checkpoint_path(cfg)
    if checkpoint_path is None:
        raise ValueError("Unified probing requires experiment.checkpoint_path")
    if _secondary_worker():
        return {"status": "worker_idle", "checkpoint_path": str(checkpoint_path)}

    device = _resolve_device()
    task, model, checkpoint = load_unified_checkpoint(cfg, device=device)
    canonical_metadata = _canonical_metadata_summary(model)
    model.eval()
    asr_loader, _ = task.build_asr_dataloader(shuffle=False)
    max_probe_batches = int(cfg.experiment.get("probe_batches", 1))
    primary_features: list[torch.Tensor] = []
    acoustic_features: list[torch.Tensor] = []
    speaker_ids: list[torch.Tensor] = []
    primary_latent_name = "z_c"

    with torch.no_grad():
        for collated in _limit_batches(asr_loader, max_probe_batches):
            batch = _move_asr_batch(collated.batch, device)
            metadata = collated.metadata
            output = model.forward_asr(batch)
            if "z_c" in output:
                primary_features.append(output["z_c"].mean(dim=1).detach().cpu())
                primary_latent_name = "z_c"
            elif "z_shared" in output:
                primary_features.append(output["z_shared"].mean(dim=1).detach().cpu())
                primary_latent_name = "z_shared"
            elif "encoder_states" in output:
                primary_features.append(output["encoder_states"].mean(dim=1).detach().cpu())
                primary_latent_name = "encoder_states"
            else:
                raise ValueError(f"Unified probe path could not find shared features in model output keys: {sorted(output)}")
            if "z_a" in output:
                acoustic_features.append(output["z_a"].detach().cpu())
            speaker_ids.append(metadata.speaker_id.detach().cpu())

    primary_stack = torch.cat(primary_features, dim=0)
    speaker_stack = torch.cat(speaker_ids, dim=0)
    primary_summary = summarize_latent_statistics(primary_stack, speaker_stack)
    primary_probe = fit_nearest_centroid_probe(primary_stack, speaker_stack)
    primary_metrics = evaluate_nearest_centroid_probe(primary_probe, primary_stack, speaker_stack)
    summary: dict[str, float | str] = {
        "status": "completed",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": float(checkpoint.get("completed_steps", 0)),
        "probe_examples": float(primary_stack.shape[0]),
        "primary_latent": primary_latent_name,
        "primary_feature_dim": primary_summary["feature_dim"],
        "primary_probe_accuracy": primary_metrics["accuracy"],
        "primary_between_speaker_distance": primary_summary["between_speaker_distance"],
    }

    if acoustic_features:
        acoustic_stack = torch.cat(acoustic_features, dim=0)
        acoustic_summary = summarize_latent_statistics(acoustic_stack, speaker_stack)
        acoustic_probe = fit_nearest_centroid_probe(acoustic_stack, speaker_stack)
        acoustic_metrics = evaluate_nearest_centroid_probe(acoustic_probe, acoustic_stack, speaker_stack)
        summary.update(
            {
                "za_feature_dim": acoustic_summary["feature_dim"],
                "za_probe_accuracy": acoustic_metrics["accuracy"],
                "za_between_speaker_distance": acoustic_summary["between_speaker_distance"],
                "speaker_leakage_gap": speaker_leakage_gap(primary_metrics["accuracy"], acoustic_metrics["accuracy"]),
            }
        )

    summary.update(canonical_metadata)
    return summary
