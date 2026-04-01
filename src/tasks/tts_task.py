import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch import nn

from src.data.collators import TTSCollator, TTSCollatorOutput, collate_tts_with_metadata
from src.data.libritts import LibriTTSDataset
from src.data.tokenizer import GraphemeTokenizer
from src.evaluation.asr_metrics import decode_references
from src.evaluation.tts_metrics import (
    DEFAULT_TTS_ASR_BACKEND,
    TTS_EVAL_PROFILE_FAST,
    TTS_EVAL_PROFILE_FULL,
    DEFAULT_TTS_MEL_BACKEND,
    DEFAULT_TTS_WAVEFORM_BACKEND,
    compute_collapsed_output_rate,
    compute_duration_ratio_median,
    compute_finite_output_rate,
    compute_mel_l1,
    compute_non_silent_rate,
    prepare_reference_waveforms_for_objective_metrics,
    prefix_tts_summary_keys,
    render_mels_to_waveforms,
    save_tts_artifacts,
    summarize_generated_tts_outputs,
    trim_reference_mels,
    trim_generated_mels,
)
from src.models.registry import get_model_spec, model_names_are_compatible, resolve_canonical_model_name
from src.models.baselines.tts_speecht5_external_control import SpeechT5ExternalControlModel
from src.models.baselines.tts_family_baselines import (
    FactorizedTTSFamilyBaselineModel,
    FullSharedTTSFamilyBaselineModel,
)
from src.models.baselines.tts_speecht5_warmstart_a1 import TTSSpeechT5WarmstartA1Model
from src.utils.lr_schedule import compute_learning_rate
from src.utils.train_progress import TrainProgressReporter


def resolve_tts_checkpoint_path(cfg: DictConfig) -> Path | None:
    checkpoint_path = cfg.experiment.get("checkpoint_path")
    if checkpoint_path in (None, "", "null"):
        return None
    return Path(str(checkpoint_path))


def tts_evaluation_is_runnable(cfg: DictConfig) -> bool:
    model_spec = get_model_spec(str(cfg.model.name))
    return resolve_tts_checkpoint_path(cfg) is not None or model_spec.supports_checkpointless_evaluate


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _move_tts_batch(batch, device: torch.device):
    speaker_embedding = None if batch.speaker_embedding is None else batch.speaker_embedding.to(device)
    ref_audio = None if batch.ref_audio is None else batch.ref_audio.to(device)
    ref_audio_lens = None if batch.ref_audio_lens is None else batch.ref_audio_lens.to(device)
    ref_mel = None if batch.ref_mel is None else batch.ref_mel.to(device)
    ref_mel_lens = None if batch.ref_mel_lens is None else batch.ref_mel_lens.to(device)
    return type(batch)(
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


def _limit_batches(dataloader: DataLoader, max_batches: int):
    for batch_index, batch in enumerate(dataloader, start=1):
        yield batch
        if max_batches > 0 and batch_index >= max_batches:
            return


def _persist_eval_summary(summary_path: object, summary: dict[str, float | str]) -> None:
    if summary_path in (None, "", "null"):
        return
    resolved_path = Path(str(summary_path))
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(json.dumps(summary, indent=2, sort_keys=True))


class TTSTask:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.tokenizer = GraphemeTokenizer()
        self._dataset_cache: dict[tuple[str, str, str | None], LibriTTSDataset] = {}

    def _resolve_split(self, split: object) -> str | list[str]:
        if isinstance(split, ListConfig):
            return [str(item) for item in split]
        if isinstance(split, (list, tuple)):
            return [str(item) for item in split]
        return str(split)

    def _resolve_speecht5_dataset_contract(self) -> tuple[str, bool, str | None]:
        processor_name_or_path = self.cfg.data.get("speecht5_processor_name_or_path")
        if processor_name_or_path in (None, "", "null"):
            processor_name_or_path = self.cfg.model.get("processor_name_or_path", "microsoft/speecht5_tts")

        local_files_only = self.cfg.data.get("speecht5_local_files_only")
        if local_files_only in (None, "", "null"):
            local_files_only = self.cfg.model.get("local_files_only", False)

        cache_dir = self.cfg.data.get("speecht5_cache_dir")
        if cache_dir in (None, "", "null"):
            cache_dir = self.cfg.model.get("cache_dir")
        if cache_dir in (None, "", "null"):
            cache_dir = None

        return str(processor_name_or_path), bool(local_files_only), None if cache_dir is None else str(cache_dir)

    def build_dataset(
        self,
        split_override: str | None = None,
        dataset_root_override: str | None = None,
    ) -> LibriTTSDataset:
        dataset_root = self.cfg.data.get("dataset_root") if dataset_root_override is None else dataset_root_override
        if not dataset_root:
            raise ValueError("TTS training requires data.dataset_root to be set")
        split = self.cfg.data.get("split") if split_override is None else split_override
        holdout_manifest = self.cfg.data.get("holdout_manifest")
        data_max_mel_frames = self.cfg.data.get("max_mel_frames")
        model_max_speech_positions = self.cfg.model.get("max_speech_positions")
        if data_max_mel_frames not in (None, "", "null") and model_max_speech_positions not in (None, "", "null"):
            if int(data_max_mel_frames) > int(model_max_speech_positions):
                raise ValueError(
                    f"data.max_mel_frames={data_max_mel_frames} exceeds "
                    f"model.max_speech_positions={model_max_speech_positions}"
                )
        exclude_manifest = None
        if split_override is None and holdout_manifest not in (None, "", "null"):
            exclude_manifest = str(holdout_manifest)
        split_value = self._resolve_split(split)
        dataset_root_value = str(dataset_root)
        cache_key = (
            json.dumps(split_value) if isinstance(split_value, list) else split_value,
            dataset_root_value,
            exclude_manifest,
        )
        if bool(self.cfg.data.get("reuse_dataset_instance_across_epochs", False)) and cache_key in self._dataset_cache:
            return self._dataset_cache[cache_key]
        speecht5_processor_name_or_path, speecht5_local_files_only, speecht5_cache_dir = (
            self._resolve_speecht5_dataset_contract()
        )
        dataset = LibriTTSDataset(
            root=Path(dataset_root),
            split=split_value,
            sample_rate_hz=int(self.cfg.data.sample_rate_hz),
            n_fft=int(self.cfg.data.n_fft),
            hop_length=int(self.cfg.data.hop_length),
            win_length=int(self.cfg.data.win_length),
            n_mels=int(self.cfg.data.n_mels),
            mel_backend=str(self.cfg.data.get("mel_backend", DEFAULT_TTS_MEL_BACKEND)),
            max_mel_frames=None if data_max_mel_frames in (None, "", "null") else int(data_max_mel_frames),
            overlength_policy=str(self.cfg.data.get("overlength_policy", "error")),
            reference_mode=str(self.cfg.data.get("reference_mode", "none")),
            reference_splits=self.cfg.data.get("reference_splits"),
            exclude_manifest=exclude_manifest,
            mel_cache_dir=self.cfg.data.get("mel_cache_dir"),
            speaker_embedding_cache_dir=self.cfg.data.get("speaker_embedding_cache_dir"),
            index_cache_dir=self.cfg.data.get("index_cache_dir"),
            speaker_id_mode=str(self.cfg.data.get("speaker_id_mode", "stable_corpus_id")),
            speecht5_processor_name_or_path=speecht5_processor_name_or_path,
            speecht5_local_files_only=speecht5_local_files_only,
            speecht5_cache_dir=speecht5_cache_dir,
        )
        if bool(self.cfg.data.get("reuse_dataset_instance_across_epochs", False)):
            self._dataset_cache[cache_key] = dataset
        return dataset

    def _build_dataloader_kwargs(
        self,
        *,
        shuffle: bool,
        collate_fn,
        generator: torch.Generator | None = None,
        batch_size_override: int | None = None,
        num_workers_override: int | None = None,
        pin_memory_override: bool | None = None,
        persistent_workers_override: bool | None = None,
        prefetch_factor_override: int | None = None,
    ) -> dict[str, object]:
        batch_size = int(self.cfg.data.batch_size if batch_size_override is None else batch_size_override)
        num_workers = int(self.cfg.data.num_workers if num_workers_override is None else num_workers_override)
        if batch_size <= 0:
            raise ValueError(f"TTS data.batch_size must be positive, received {batch_size}")
        if num_workers < 0:
            raise ValueError(f"TTS data.num_workers must be non-negative, received {num_workers}")
        kwargs: dict[str, object] = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "collate_fn": collate_fn,
        }
        if generator is not None:
            kwargs["generator"] = generator
        if pin_memory_override is not None:
            kwargs["pin_memory"] = bool(pin_memory_override)
        elif "pin_memory" in self.cfg.data:
            kwargs["pin_memory"] = bool(self.cfg.data.get("pin_memory", False))
        if num_workers > 0:
            if persistent_workers_override is not None:
                kwargs["persistent_workers"] = bool(persistent_workers_override)
            elif "persistent_workers" in self.cfg.data:
                kwargs["persistent_workers"] = bool(self.cfg.data.get("persistent_workers", False))
            prefetch_factor = self.cfg.data.get("prefetch_factor") if prefetch_factor_override is None else prefetch_factor_override
            if prefetch_factor not in (None, "", "null"):
                resolved_prefetch_factor = int(prefetch_factor)
                if resolved_prefetch_factor <= 0:
                    raise ValueError(
                        f"TTS data.prefetch_factor must be positive when num_workers > 0, received {resolved_prefetch_factor}"
                    )
                kwargs["prefetch_factor"] = resolved_prefetch_factor
        return kwargs

    def build_dataloader(self, epoch: int = 0) -> DataLoader:
        data_seed = int(self.cfg.trainer.get("data_seed", 0))
        generator = torch.Generator().manual_seed(data_seed + int(epoch))
        return DataLoader(
            self.build_dataset(),
            **self._build_dataloader_kwargs(
                shuffle=True,
                collate_fn=TTSCollator(self.tokenizer),
                generator=generator,
            ),
        )

    def build_eval_dataloader(self) -> DataLoader:
        eval_split = self.cfg.data.get("eval_split")
        eval_dataset_root = self.cfg.data.get("eval_dataset_root")
        eval_batch_size = int(self.cfg.data.get("eval_batch_size", self.cfg.data.batch_size))
        eval_num_workers = int(self.cfg.data.get("eval_num_workers", self.cfg.data.num_workers))
        eval_pin_memory_cfg = self.cfg.data.get("eval_pin_memory")
        eval_persistent_workers_cfg = self.cfg.data.get("eval_persistent_workers")
        eval_prefetch_factor_cfg = self.cfg.data.get("eval_prefetch_factor")
        eval_pin_memory = None if eval_pin_memory_cfg in (None, "", "null") else bool(eval_pin_memory_cfg)
        eval_persistent_workers = (
            None if eval_persistent_workers_cfg in (None, "", "null") else bool(eval_persistent_workers_cfg)
        )
        eval_prefetch_factor = None if eval_prefetch_factor_cfg in (None, "", "null") else int(eval_prefetch_factor_cfg)
        return DataLoader(
            self.build_dataset(
                split_override=None if eval_split is None else str(eval_split),
                dataset_root_override=None if eval_dataset_root in (None, "", "null") else str(eval_dataset_root),
            ),
            **self._build_dataloader_kwargs(
                shuffle=False,
                collate_fn=lambda items: collate_tts_with_metadata(items, self.tokenizer),
                batch_size_override=eval_batch_size,
                num_workers_override=eval_num_workers,
                pin_memory_override=eval_pin_memory,
                persistent_workers_override=eval_persistent_workers,
                prefetch_factor_override=eval_prefetch_factor,
            ),
        )

    def build_model(self) -> nn.Module:
        model_name = resolve_canonical_model_name(str(self.cfg.model.name))
        if model_name == "tts_speecht5_external_control":
            return SpeechT5ExternalControlModel(
                grapheme_tokenizer=self.tokenizer,
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                speaker_embedding_dim=int(self.cfg.model.speaker_embedding_dim),
                stop_threshold=float(self.cfg.model.get("stop_threshold", 0.5)),
                minlenratio=float(self.cfg.model.get("minlenratio", 0.0)),
                maxlenratio=float(self.cfg.model.get("maxlenratio", 20.0)),
                sample_rate_hz=int(self.cfg.data.sample_rate_hz),
            )
        if model_name == "tts_speecht5_warmstart_a1":
            return TTSSpeechT5WarmstartA1Model(
                pretrained_model_name_or_path=str(self.cfg.model.pretrained_model_name_or_path),
                processor_name_or_path=str(self.cfg.model.processor_name_or_path),
                speaker_embedding_dim=int(self.cfg.model.speaker_embedding_dim),
                num_speakers=int(self.cfg.model.num_speakers),
                freeze_backbone=bool(self.cfg.model.get("freeze_backbone", True)),
                trainable_modules=tuple(str(module_name) for module_name in self.cfg.model.get("trainable_modules", [])),
                future_unfreeze_modules=tuple(
                    str(module_name) for module_name in self.cfg.model.get("future_unfreeze_modules", [])
                ),
                local_files_only=bool(self.cfg.model.get("local_files_only", True)),
                cache_dir=None if self.cfg.model.get("cache_dir") in (None, "", "null") else str(self.cfg.model.cache_dir),
                stop_threshold=float(self.cfg.model.get("stop_threshold", 0.5)),
                minlenratio=float(self.cfg.model.get("minlenratio", 0.0)),
                maxlenratio=float(self.cfg.model.get("maxlenratio", 20.0)),
                max_speech_positions=int(self.cfg.model.max_speech_positions),
            )
        if model_name == "full_shared_tts_family_baseline":
            return FullSharedTTSFamilyBaselineModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                official_base_repo_id=str(self.cfg.model.official_base_repo_id),
                official_base_checkpoint_file=str(self.cfg.model.official_base_checkpoint_file),
                official_base_converted_dir=str(self.cfg.model.official_base_converted_dir),
                sample_rate_hz=int(self.cfg.data.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=tuple(str(item) for item in self.cfg.model.trainable_modules),
                future_unfreeze_modules=tuple(str(item) for item in self.cfg.model.future_unfreeze_modules),
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if self.cfg.model.get("cache_dir") in (None, "", "null") else str(self.cfg.model.cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
            )
        if model_name == "factorized_tts_family_baseline":
            return FactorizedTTSFamilyBaselineModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                official_base_repo_id=str(self.cfg.model.official_base_repo_id),
                official_base_checkpoint_file=str(self.cfg.model.official_base_checkpoint_file),
                official_base_converted_dir=str(self.cfg.model.official_base_converted_dir),
                sample_rate_hz=int(self.cfg.data.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=tuple(str(item) for item in self.cfg.model.trainable_modules),
                future_unfreeze_modules=tuple(str(item) for item in self.cfg.model.future_unfreeze_modules),
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if self.cfg.model.get("cache_dir") in (None, "", "null") else str(self.cfg.model.cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
                decoder_shared_prefix_layers=int(self.cfg.model.decoder_shared_prefix_layers),
            )
        raise ValueError(
            "Unsupported TTS model: "
            f"{model_name}. Active TTS surface supports "
            "{'tts_speecht5_external_control', 'tts_speecht5_warmstart_a1', "
            "'full_shared_tts_family_baseline', 'factorized_tts_family_baseline'}."
        )

    def _build_model_forward_kwargs(self, *, model: nn.Module, batch) -> dict[str, object]:
        model_kwargs: dict[str, object] = {
            "text_tokens": batch.text_tokens,
            "text_lens": batch.text_lens,
            "mel_lens": batch.mel_lens,
            "speaker_id": batch.speaker_id,
            "ref_audio": batch.ref_audio,
            "ref_audio_lens": batch.ref_audio_lens,
            "ref_mel": batch.ref_mel,
            "ref_mel_lens": batch.ref_mel_lens,
            "mel": batch.mel,
        }
        if batch.speaker_embedding is not None:
            model_kwargs["speaker_embedding"] = batch.speaker_embedding
        if getattr(model, "uses_processor_texts", False):
            if batch.texts is None:
                raise ValueError(f"{type(model).__name__} requires raw texts in TTSBatch.texts")
            model_kwargs["texts"] = list(batch.texts)
        return model_kwargs

    def _build_model_generate_kwargs(self, *, model: nn.Module, batch) -> dict[str, object]:
        model_kwargs: dict[str, object] = {
            "text_tokens": batch.text_tokens,
            "text_lens": batch.text_lens,
            "speaker_id": batch.speaker_id,
            "ref_audio": batch.ref_audio,
            "ref_audio_lens": batch.ref_audio_lens,
            "ref_mel": batch.ref_mel,
            "ref_mel_lens": batch.ref_mel_lens,
            "max_frames": None
            if self.cfg.model.get("max_speech_positions") in (None, "", "null")
            else int(self.cfg.model.max_speech_positions),
        }
        if batch.speaker_embedding is not None:
            model_kwargs["speaker_embedding"] = batch.speaker_embedding
        if getattr(model, "uses_processor_texts", False):
            if batch.texts is None:
                raise ValueError(f"{type(model).__name__} requires raw texts in TTSBatch.texts")
            model_kwargs["texts"] = list(batch.texts)
        return model_kwargs

    def _length_loss(self, output: dict[str, torch.Tensor], mel_lens: torch.Tensor) -> torch.Tensor:
        if "predicted_mel_lens_float" not in output:
            return torch.zeros((), device=mel_lens.device)
        return F.l1_loss(output["predicted_mel_lens_float"], mel_lens.float())

    def _masked_l1(self, prediction: torch.Tensor, target: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
        max_frames = prediction.shape[1]
        mask = torch.arange(max_frames, device=prediction.device).unsqueeze(0) < mel_lens.unsqueeze(1)
        expanded_mask = mask.unsqueeze(-1).expand_as(prediction)
        return torch.abs(prediction - target).mul(expanded_mask).sum() / expanded_mask.sum().clamp_min(1)

    def _stop_loss(self, output: dict[str, torch.Tensor], mel_lens: torch.Tensor) -> torch.Tensor:
        stop_logits = output.get("stop_logits")
        if stop_logits is None:
            return torch.zeros((), device=mel_lens.device)
        reduction_factor = int(self.cfg.model.get("reduction_factor", 1))
        decoder_step_lens = torch.div(mel_lens + reduction_factor - 1, reduction_factor, rounding_mode="floor")
        step_positions = torch.arange(stop_logits.shape[1], device=stop_logits.device).unsqueeze(0)
        valid_mask = step_positions < decoder_step_lens.unsqueeze(1)
        stop_targets = (step_positions == (decoder_step_lens - 1).unsqueeze(1)).float()
        loss = F.binary_cross_entropy_with_logits(stop_logits, stop_targets, reduction="none")
        return loss.mul(valid_mask).sum() / valid_mask.sum().clamp_min(1)

    def _resolve_train_losses(
        self,
        *,
        model: nn.Module,
        output: dict[str, torch.Tensor],
        batch,
        mel_loss_tensor: torch.Tensor,
        length_loss_weight: float,
        stop_loss_weight: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        if getattr(model, "uses_native_train_loss", False):
            native_model_loss = output.get("loss")
            if native_model_loss is None:
                raise ValueError(
                    f"{type(model).__name__} requires model-provided native train loss but forward() returned no loss"
                )
            zero = torch.zeros((), device=device)
            return native_model_loss, zero, zero, native_model_loss, "native_model_loss"

        length_loss = (
            self._length_loss(output, batch.mel_lens)
            if length_loss_weight > 0.0
            else torch.zeros((), device=device)
        )
        stop_loss = (
            self._stop_loss(output, batch.mel_lens)
            if stop_loss_weight > 0.0
            else torch.zeros((), device=device)
        )
        total_loss = mel_loss_tensor + length_loss * length_loss_weight + stop_loss * stop_loss_weight
        return total_loss, length_loss, stop_loss, torch.zeros((), device=device), "repo_local_loss"

    def _checkpoint_payload(
        self,
        model: nn.Module,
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
        model: nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> Path | None:
        checkpoint_path = resolve_tts_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return None
        if completed_steps not in self._resolve_readout_steps():
            return None
        readout_path = self._readout_checkpoint_path(checkpoint_path, completed_steps)
        readout_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(model, optimizer, completed_steps, last_loss), readout_path)
        return readout_path

    def _validate_batch_frame_budget(self, batch) -> None:
        model_max_speech_positions = self.cfg.model.get("max_speech_positions")
        if model_max_speech_positions in (None, "", "null"):
            return
        batch_frames = int(batch.mel.shape[1])
        if batch_frames > int(model_max_speech_positions):
            raise ValueError(
                f"TTS batch mel length {batch_frames} exceeds model.max_speech_positions={model_max_speech_positions}. "
                "Increase the TTS frame budget or lower data.max_mel_frames before launching training."
            )

    def _maybe_save_checkpoint(
        self,
        model: nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> Path | None:
        checkpoint_path = resolve_tts_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return None
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(model, optimizer, completed_steps, last_loss), checkpoint_path)
        return checkpoint_path

    def _maybe_load_checkpoint(
        self,
        model: nn.Module,
        optimizer: AdamW,
        device: torch.device,
    ) -> int:
        checkpoint_path = resolve_tts_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return 0
        if not bool(self.cfg.experiment.get("resume_from_checkpoint", False)):
            return 0
        if not checkpoint_path.exists():
            return 0
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if checkpoint.get("task_name") != str(self.cfg.task.name):
            raise ValueError(f"Checkpoint task mismatch: {checkpoint.get('task_name')} != {self.cfg.task.name}")
        if not model_names_are_compatible(str(self.cfg.model.name), str(checkpoint.get("model_name"))):
            raise ValueError(f"Checkpoint model mismatch: {checkpoint.get('model_name')} != {self.cfg.model.name}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return int(checkpoint.get("completed_steps", 0))

    def _learning_rate_for_step(self, step_in_run: int, total_steps: int, *, completed_steps_before_run: int = 0) -> float:
        base_learning_rate = float(self.cfg.trainer.get("learning_rate", 1.0e-3))
        return compute_learning_rate(
            schedule_name=str(self.cfg.trainer.get("lr_scheduler", "constant")),
            step_in_run=step_in_run,
            total_steps=total_steps,
            completed_steps_before_run=completed_steps_before_run,
            base_learning_rate=base_learning_rate,
            warmup_steps=int(self.cfg.trainer.get("warmup_steps", 0)),
            min_learning_rate=float(self.cfg.trainer.get("min_learning_rate", base_learning_rate)),
        )

    def _set_optimizer_learning_rate(self, optimizer: AdamW, learning_rate: float) -> None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

    def run_train(self, max_steps: int) -> dict[str, float | str]:
        device = _resolve_device()
        base_learning_rate = float(self.cfg.trainer.get("learning_rate", 1.0e-3))
        model = self.build_model().to(device)
        if getattr(model, "is_external_control", False):
            raise ValueError("External SpeechT5 control baseline is evaluation-only and cannot be trained")
        optimizer = AdamW(
            model.parameters(),
            lr=base_learning_rate,
            weight_decay=float(self.cfg.trainer.get("weight_decay", 0.0)),
        )
        resumed_steps = self._maybe_load_checkpoint(model, optimizer, device)
        self._set_optimizer_learning_rate(
            optimizer,
            self._learning_rate_for_step(0, max_steps, completed_steps_before_run=resumed_steps),
        )
        reporter = TrainProgressReporter(
            task_name=str(self.cfg.task.name),
            max_steps=max_steps,
            start_step=resumed_steps,
            log_every_n_steps=int(self.cfg.trainer.get("log_every_n_steps", 100)),
        )
        reporter.log_start(
            extra_metrics={
                "learning_rate": optimizer.param_groups[0]["lr"],
                "lr_scheduler": str(self.cfg.trainer.get("lr_scheduler", "constant")),
                "warmup_steps": int(self.cfg.trainer.get("warmup_steps", 0)),
            }
        )
        length_loss_weight = float(self.cfg.model.get("length_loss_weight", 0.05))
        stop_loss_weight = float(self.cfg.model.get("stop_loss_weight", 0.0))

        last_loss = 0.0
        last_native_model_loss = 0.0
        loss_source = "none"
        completed_steps = resumed_steps
        readout_paths: list[Path] = []
        epoch_index = 0
        target_step = resumed_steps + max_steps
        while completed_steps < target_step:
            for batch in self.build_dataloader(epoch=epoch_index):
                if completed_steps >= target_step:
                    break
                step_in_run = completed_steps - resumed_steps + 1
                current_learning_rate = self._learning_rate_for_step(
                    step_in_run,
                    max_steps,
                    completed_steps_before_run=resumed_steps,
                )
                self._set_optimizer_learning_rate(optimizer, current_learning_rate)
                completed_steps += 1
                batch = _move_tts_batch(batch, device)
                self._validate_batch_frame_budget(batch)
                optimizer.zero_grad()
                output = model(**self._build_model_forward_kwargs(model=model, batch=batch))
                mel_loss_tensor = self._masked_l1(output["mel"], batch.mel, batch.mel_lens)
                total_loss, length_loss, stop_loss, native_model_loss, loss_source = self._resolve_train_losses(
                    model=model,
                    output=output,
                    batch=batch,
                    mel_loss_tensor=mel_loss_tensor,
                    length_loss_weight=length_loss_weight,
                    stop_loss_weight=stop_loss_weight,
                    device=device,
                )
                total_loss.backward()
                optimizer.step()
                last_loss = float(total_loss.item())
                last_native_model_loss = float(native_model_loss.item())
                readout_path = self._maybe_save_readout_checkpoint(model, optimizer, completed_steps, last_loss)
                if readout_path is not None:
                    readout_paths.append(readout_path)
                reporter.log_step(
                    completed_steps,
                    {
                        "loss": last_loss,
                        "mel_loss": float(mel_loss_tensor.item()),
                        "length_loss": float(length_loss.item()),
                        "stop_loss": float(stop_loss.item()),
                        "native_model_loss": last_native_model_loss,
                        "learning_rate": current_learning_rate,
                        "mel_frames": int(batch.mel_lens.max().item()),
                    },
                )
            epoch_index += 1

        checkpoint_path = self._maybe_save_checkpoint(model, optimizer, completed_steps, last_loss)
        return {
            "completed_steps": float(completed_steps),
            "last_loss": last_loss,
            "last_native_model_loss": last_native_model_loss,
            "train_loss_source": loss_source if completed_steps > resumed_steps else "none",
            "checkpoint_saved": float(checkpoint_path is not None),
            "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
            "readout_checkpoint_count": float(len(readout_paths)),
            "readout_checkpoint_paths": json.dumps([str(path) for path in readout_paths]),
        }


def load_tts_checkpoint(
    cfg: DictConfig,
    device: torch.device | None = None,
) -> tuple[TTSTask, nn.Module, dict[str, object]]:
    checkpoint_path = resolve_tts_checkpoint_path(cfg)
    if checkpoint_path is None:
        raise ValueError("TTS evaluation requires experiment.checkpoint_path")

    map_location = "cpu" if device is None else device
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("task_name") != str(cfg.task.name):
        raise ValueError(f"Checkpoint task mismatch: {checkpoint.get('task_name')} != {cfg.task.name}")
    if not model_names_are_compatible(str(cfg.model.name), str(checkpoint.get("model_name"))):
        raise ValueError(f"Checkpoint model mismatch: {checkpoint.get('model_name')} != {cfg.model.name}")

    task = TTSTask(cfg)
    model = task.build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model = model.to(device)
    return task, model, checkpoint


def _resolve_artifact_root(cfg: DictConfig, checkpoint_path: Path | None) -> Path:
    configured = cfg.experiment.get("artifact_root")
    if configured not in (None, "", "null"):
        return Path(str(configured))
    if checkpoint_path is None:
        return Path("outputs") / f"{cfg.experiment.name}_{cfg.model.name}_artifacts"
    return checkpoint_path.parent / f"{checkpoint_path.stem}_artifacts"


def _resolve_tts_eval_profile(cfg: DictConfig) -> str:
    profile = str(cfg.experiment.get("tts_eval_profile", TTS_EVAL_PROFILE_FULL))
    if profile not in (TTS_EVAL_PROFILE_FAST, TTS_EVAL_PROFILE_FULL):
        raise ValueError(f"experiment.tts_eval_profile must be one of ('{TTS_EVAL_PROFILE_FAST}', '{TTS_EVAL_PROFILE_FULL}'), received {profile}")
    return profile


def run_tts_evaluation(cfg: DictConfig) -> dict[str, float | str]:
    device = _resolve_device()
    checkpoint_path = resolve_tts_checkpoint_path(cfg)
    if bool(cfg.experiment.get("dry_run", False)):
        return {
            "status": "dry_run",
            "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
        }
    if checkpoint_path is not None:
        task, model, checkpoint = load_tts_checkpoint(cfg, device=device)
    elif get_model_spec(str(cfg.model.name)).supports_checkpointless_evaluate:
        task = TTSTask(cfg)
        model = task.build_model().to(device)
        checkpoint = {"completed_steps": 0}
    else:
        raise ValueError("TTS evaluation requires experiment.checkpoint_path")
    model.eval()
    max_eval_batches = int(cfg.experiment.get("eval_batches", 1))
    artifact_root = _resolve_artifact_root(cfg, checkpoint_path)
    artifact_limit = int(cfg.experiment.get("tts_artifact_examples", 4))
    mel_backend_name = str(cfg.data.get("mel_backend", DEFAULT_TTS_MEL_BACKEND))
    waveform_backend_name = str(cfg.experiment.get("tts_waveform_backend", DEFAULT_TTS_WAVEFORM_BACKEND))
    eval_profile = _resolve_tts_eval_profile(cfg)
    eval_progress_every_n_batches = int(cfg.experiment.get("eval_progress_every_n_batches", 0))
    eval_summary_path = cfg.experiment.get("eval_summary_path")
    _, speecht5_local_files_only, speecht5_cache_dir = task._resolve_speecht5_dataset_contract()
    if eval_progress_every_n_batches < 0:
        raise ValueError(
            f"experiment.eval_progress_every_n_batches must be non-negative, received {eval_progress_every_n_batches}"
        )

    checkpoint_step = float(checkpoint.get("completed_steps", 0))
    eval_started_at = perf_counter()
    summary_stage_timings: dict[str, float] = {}

    def _persist_running_eval_summary(stage_name: str, stage_event: str = "progress", **extra: float | str) -> None:
        running_summary: dict[str, float | str] = {
            "status": "running",
            "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
            "checkpoint_step": checkpoint_step,
            "tts_eval_profile": eval_profile,
            "tts_eval_batches": float(tts_batches),
            "tts_generated_examples": float(len(all_trimmed_mels)),
            "tts_artifact_root": str(artifact_root),
            "tts_eval_substage": stage_name,
            "tts_eval_substage_event": stage_event,
            "tts_eval_elapsed_sec": round(perf_counter() - eval_started_at, 6),
            "tts_eval_stage_timings_json": json.dumps(summary_stage_timings, sort_keys=True),
        }
        running_summary.update(extra)
        _persist_eval_summary(eval_summary_path, running_summary)

    tts_mel_total = 0.0
    tts_batches = 0
    all_trimmed_mels: list[torch.Tensor] = []
    teacher_forced_trimmed_mels: list[torch.Tensor] = []
    all_reference_mels: list[torch.Tensor] = []
    all_utterance_ids: list[str] = []
    references: list[str] = []
    predicted_lens: list[torch.Tensor] = []
    reference_lens: list[torch.Tensor] = []

    _persist_running_eval_summary("collect_batches", stage_event="start")
    if eval_progress_every_n_batches > 0:
        target_batches = "all" if max_eval_batches <= 0 else str(max_eval_batches)
        print(
            f"[tts_eval] starting profile={eval_profile} target_batches={target_batches} artifact_root={artifact_root}",
            flush=True,
        )

    with torch.no_grad():
        for collated in _limit_batches(task.build_eval_dataloader(), max_eval_batches):
            assert isinstance(collated, TTSCollatorOutput)
            batch = _move_tts_batch(collated.batch, device)
            task._validate_batch_frame_budget(batch)
            teacher_output = model(**task._build_model_forward_kwargs(model=model, batch=batch))
            tts_mel_total += compute_mel_l1(teacher_output["mel"], batch.mel, batch.mel_lens)
            teacher_forced_trimmed_mels.extend(trim_reference_mels(teacher_output["mel"], batch.mel_lens.detach().cpu()))

            generated_output = model.generate(**task._build_model_generate_kwargs(model=model, batch=batch))
            generated_lens = generated_output["predicted_mel_lens"].detach().cpu()
            reference_len_batch = batch.mel_lens.detach().cpu()
            all_trimmed_mels.extend(trim_generated_mels(generated_output["mel"], generated_lens))
            all_reference_mels.extend(trim_reference_mels(batch.mel, reference_len_batch))
            all_utterance_ids.extend(collated.metadata.utterance_id)
            references.extend(decode_references(task.tokenizer, batch.text_tokens, batch.text_lens))
            predicted_lens.append(generated_lens)
            reference_lens.append(reference_len_batch)
            tts_batches += 1
            _persist_running_eval_summary("collect_batches")
            if eval_progress_every_n_batches > 0 and tts_batches % eval_progress_every_n_batches == 0:
                print(
                    f"[tts_eval] completed_batches={tts_batches} "
                    f"generated_examples={len(all_trimmed_mels)} artifact_root={artifact_root}",
                    flush=True,
                )

    predicted_stack = torch.cat(predicted_lens, dim=0) if predicted_lens else torch.zeros(0, dtype=torch.long)
    reference_stack = torch.cat(reference_lens, dim=0) if reference_lens else torch.zeros(0, dtype=torch.long)
    _persist_running_eval_summary("saving_artifacts", stage_event="start")
    artifact_count = save_tts_artifacts(
        trimmed_mels=all_trimmed_mels,
        utterance_ids=all_utterance_ids,
        artifact_root=artifact_root,
        sample_rate_hz=int(cfg.data.sample_rate_hz),
        n_fft=int(cfg.data.n_fft),
        hop_length=int(cfg.data.hop_length),
        win_length=int(cfg.data.win_length),
        n_mels=int(cfg.data.n_mels),
        mel_backend_name=mel_backend_name,
        waveform_backend_name=waveform_backend_name,
        limit=artifact_limit,
        device=device,
        speecht5_local_files_only=speecht5_local_files_only,
        speecht5_cache_dir=speecht5_cache_dir,
    )
    _persist_running_eval_summary("saving_artifacts", stage_event="done", tts_artifact_count=float(artifact_count))

    reference_waveforms = None
    prepared_reference_waveforms_for_metrics = None
    if eval_profile == TTS_EVAL_PROFILE_FULL:
        _persist_running_eval_summary("preparing_reference_waveforms", stage_event="start")
        reference_waveforms = render_mels_to_waveforms(
            trimmed_mels=all_reference_mels,
            sample_rate_hz=int(cfg.data.sample_rate_hz),
            n_fft=int(cfg.data.n_fft),
            hop_length=int(cfg.data.hop_length),
            win_length=int(cfg.data.win_length),
            n_mels=int(cfg.data.n_mels),
            mel_backend_name=mel_backend_name,
            waveform_backend_name=waveform_backend_name,
            device=device,
            max_batch_size=(
                None
                if cfg.experiment.get("tts_waveform_render_batch_size") in (None, "", "null")
                else int(cfg.experiment.get("tts_waveform_render_batch_size"))
            ),
            speecht5_local_files_only=speecht5_local_files_only,
            speecht5_cache_dir=speecht5_cache_dir,
        )
        prepared_reference_waveforms_for_metrics = prepare_reference_waveforms_for_objective_metrics(
            reference_waveforms=reference_waveforms,
            sample_rate_hz=int(cfg.data.sample_rate_hz),
        )
        _persist_running_eval_summary("preparing_reference_waveforms", stage_event="done")

    def _build_summary_progress_callback(summary_prefix: str):
        def _callback(stage_name: str, payload: dict[str, float | str]) -> None:
            stage_key = f"{summary_prefix}.{stage_name}"
            stage_event = str(payload.get("event", "progress"))
            if "stage_elapsed_sec" in payload:
                summary_stage_timings[stage_key] = float(payload["stage_elapsed_sec"])
            summary_payload = {f"tts_eval_{key}": value for key, value in payload.items() if key != "event"}
            _persist_running_eval_summary(stage_key, stage_event=stage_event, **summary_payload)
            if eval_progress_every_n_batches > 0:
                elapsed_suffix = ""
                if "stage_elapsed_sec" in payload:
                    elapsed_suffix = f" stage_elapsed_sec={float(payload['stage_elapsed_sec']):.3f}"
                print(f"[tts_eval] stage={stage_key} event={stage_event}{elapsed_suffix}", flush=True)

        return _callback

    teacher_forced_summary = summarize_generated_tts_outputs(
        predicted_mels=teacher_forced_trimmed_mels,
        reference_mels=all_reference_mels,
        references=references,
        sample_rate_hz=int(cfg.data.sample_rate_hz),
        n_fft=int(cfg.data.n_fft),
        hop_length=int(cfg.data.hop_length),
        win_length=int(cfg.data.win_length),
        n_mels=int(cfg.data.n_mels),
        mel_backend_name=mel_backend_name,
        waveform_backend_name=waveform_backend_name,
        asr_backend_name=str(cfg.experiment.get("tts_intelligibility_backend", DEFAULT_TTS_ASR_BACKEND)),
        eval_profile=eval_profile,
        reference_waveforms=reference_waveforms,
        prepared_reference_waveforms_for_metrics=prepared_reference_waveforms_for_metrics,
        device=device,
        asr_batch_size=int(cfg.experiment.get("tts_intelligibility_batch_size", 8)),
        waveform_metric_workers=(
            None
            if cfg.experiment.get("tts_waveform_metric_workers") in (None, "", "null")
            else int(cfg.experiment.get("tts_waveform_metric_workers"))
        ),
        waveform_render_batch_size=(
            None
            if cfg.experiment.get("tts_waveform_render_batch_size") in (None, "", "null")
            else int(cfg.experiment.get("tts_waveform_render_batch_size"))
        ),
        progress_callback=_build_summary_progress_callback("teacher_forced"),
        speecht5_local_files_only=speecht5_local_files_only,
        speecht5_cache_dir=speecht5_cache_dir,
    )
    generated_summary = summarize_generated_tts_outputs(
        predicted_mels=all_trimmed_mels,
        reference_mels=all_reference_mels,
        references=references,
        sample_rate_hz=int(cfg.data.sample_rate_hz),
        n_fft=int(cfg.data.n_fft),
        hop_length=int(cfg.data.hop_length),
        win_length=int(cfg.data.win_length),
        n_mels=int(cfg.data.n_mels),
        mel_backend_name=mel_backend_name,
        waveform_backend_name=waveform_backend_name,
        asr_backend_name=str(cfg.experiment.get("tts_intelligibility_backend", DEFAULT_TTS_ASR_BACKEND)),
        eval_profile=eval_profile,
        reference_waveforms=reference_waveforms,
        prepared_reference_waveforms_for_metrics=prepared_reference_waveforms_for_metrics,
        device=device,
        asr_batch_size=int(cfg.experiment.get("tts_intelligibility_batch_size", 8)),
        waveform_metric_workers=(
            None
            if cfg.experiment.get("tts_waveform_metric_workers") in (None, "", "null")
            else int(cfg.experiment.get("tts_waveform_metric_workers"))
        ),
        waveform_render_batch_size=(
            None
            if cfg.experiment.get("tts_waveform_render_batch_size") in (None, "", "null")
            else int(cfg.experiment.get("tts_waveform_render_batch_size"))
        ),
        progress_callback=_build_summary_progress_callback("free_running"),
        speecht5_local_files_only=speecht5_local_files_only,
        speecht5_cache_dir=speecht5_cache_dir,
    )

    summary: dict[str, float | str] = {
        "status": "completed",
        "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "tts_eval_profile": eval_profile,
        "tts_eval_batches": float(tts_batches),
        "tts_eval_substage": "completed",
        "tts_eval_substage_event": "done",
        "tts_eval_elapsed_sec": round(perf_counter() - eval_started_at, 6),
        "tts_eval_stage_timings_json": json.dumps(summary_stage_timings, sort_keys=True),
        "tts_generated_examples": float(len(all_trimmed_mels)),
        "tts_mel_l1": 0.0 if tts_batches == 0 else tts_mel_total / tts_batches,
        "teacher_forced_tts_mel_l1": 0.0 if tts_batches == 0 else tts_mel_total / tts_batches,
        "tts_finite_output_rate": compute_finite_output_rate(all_trimmed_mels),
        "tts_non_silent_rate": compute_non_silent_rate(all_trimmed_mels),
        "tts_duration_ratio_median": compute_duration_ratio_median(predicted_stack, reference_stack),
        "tts_collapsed_output_rate": compute_collapsed_output_rate(all_trimmed_mels),
        "free_running_tts_finite_output_rate": compute_finite_output_rate(all_trimmed_mels),
        "free_running_tts_non_silent_rate": compute_non_silent_rate(all_trimmed_mels),
        "free_running_tts_duration_ratio_median": compute_duration_ratio_median(predicted_stack, reference_stack),
        "free_running_tts_collapsed_output_rate": compute_collapsed_output_rate(all_trimmed_mels),
        "tts_artifact_count": float(artifact_count),
        "tts_artifact_root": str(artifact_root),
    }
    summary.update({key: value for key, value in prefix_tts_summary_keys(teacher_forced_summary, "teacher_forced").items() if isinstance(value, (float, str))})
    summary.update({key: value for key, value in prefix_tts_summary_keys(generated_summary, "free_running").items() if isinstance(value, (float, str))})
    summary.update({key: value for key, value in generated_summary.items() if isinstance(value, (float, str))})
    _persist_eval_summary(eval_summary_path, summary)
    if eval_progress_every_n_batches > 0:
        print(
            f"[tts_eval] finished profile={eval_profile} completed_batches={tts_batches} "
            f"generated_examples={len(all_trimmed_mels)} artifact_root={artifact_root}",
            flush=True,
        )
    return summary
