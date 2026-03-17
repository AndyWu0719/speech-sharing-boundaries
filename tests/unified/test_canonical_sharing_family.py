from importlib import import_module
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

from src.data.batch_types import ASRBatch, TTSBatch
from src.tasks.unified_task import UnifiedTask


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
CANONICAL_ROWS = [
    (
        "unified_full_share",
        "unified_full_share_300m",
        "src.models.unified.canonical_full_share",
        "CanonicalFullShareModel",
    ),
    (
        "unified_shared_trunk",
        "unified_shared_trunk_300m",
        "src.models.unified.canonical_shared_trunk",
        "CanonicalSharedTrunkModel",
    ),
    (
        "unified_factorized_content_only",
        "unified_factorized_content_only_300m",
        "src.models.unified.canonical_factorized_content_only",
        "CanonicalFactorizedContentOnlyModel",
    ),
]


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _load_symbol(module_name: str, symbol_name: str):
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        pytest.fail(f"Missing canonical module {module_name}: {exc}")

    try:
        return getattr(module, symbol_name)
    except AttributeError as exc:
        pytest.fail(f"Missing symbol {symbol_name} from {module_name}: {exc}")


def _make_asr_batch(batch_size: int = 2) -> ASRBatch:
    return ASRBatch(
        audio=torch.randn(batch_size, 6400),
        audio_lens=torch.tensor([6400, 5120], dtype=torch.long),
        text_tokens=torch.tensor([[1, 2, 3, 4], [4, 3, 2, 0]], dtype=torch.long),
        text_lens=torch.tensor([4, 3], dtype=torch.long),
    )


def _make_tts_batch(batch_size: int = 2, n_mels: int = 80) -> TTSBatch:
    return TTSBatch(
        text_tokens=torch.tensor([[1, 2, 3, 4, 0], [4, 3, 2, 1, 1]], dtype=torch.long),
        text_lens=torch.tensor([4, 5], dtype=torch.long),
        mel=torch.randn(batch_size, 20, n_mels),
        mel_lens=torch.tensor([20, 16], dtype=torch.long),
        speaker_id=torch.tensor([1, 2], dtype=torch.long),
        ref_mel=torch.randn(batch_size, 6, n_mels),
        ref_mel_lens=torch.tensor([6, 6], dtype=torch.long),
    )


def _make_conditioned_tts_batch(*, speaker_ids: tuple[int, int], ref_scale: float) -> TTSBatch:
    batch = _make_tts_batch()
    batch.speaker_id = torch.tensor(list(speaker_ids), dtype=torch.long)
    batch.ref_mel = torch.full_like(batch.ref_mel, ref_scale)
    return batch


def test_canonical_speech_input_projects_audio_to_model_dim() -> None:
    SpeechInputAdapter = _load_symbol("src.models.unified.canonical_components", "SpeechInputAdapter")
    adapter = SpeechInputAdapter(
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        d_model=48,
        max_positions=128,
    )

    states = adapter(torch.randn(2, 6400))

    assert states.shape[0] == 2
    assert states.shape[2] == 48


def test_canonical_text_input_projects_tokens_to_model_dim() -> None:
    TextInputAdapter = _load_symbol("src.models.unified.canonical_components", "TextInputAdapter")
    adapter = TextInputAdapter(vocab_size=32, d_model=48, max_positions=64)

    states = adapter(torch.tensor([[1, 2, 3, 0], [3, 2, 1, 1]], dtype=torch.long))

    assert states.shape == (2, 4, 48)


def test_canonical_transformer_stacks_preserve_sequence_shapes() -> None:
    EncoderBlockStack = _load_symbol("src.models.unified.canonical_components", "EncoderBlockStack")
    DecoderBlockStack = _load_symbol("src.models.unified.canonical_components", "DecoderBlockStack")
    padding_mask = torch.tensor([[False, False, False, True], [False, False, True, True]])
    memory = torch.randn(2, 4, 48)
    target = torch.randn(2, 6, 48)

    encoder = EncoderBlockStack(d_model=48, num_heads=4, ffn_dim=96, num_layers=2)
    decoder = DecoderBlockStack(d_model=48, num_heads=4, ffn_dim=96, num_layers=1)

    encoded = encoder(memory, padding_mask=padding_mask)
    decoded = decoder(target, encoded, memory_padding_mask=padding_mask)

    assert encoded.shape == (2, 4, 48)
    assert decoded.shape == (2, 6, 48)


def test_canonical_speaker_reference_encoder_returns_condition_vector() -> None:
    SpeakerReferenceEncoder = _load_symbol("src.models.unified.canonical_components", "SpeakerReferenceEncoder")
    encoder = SpeakerReferenceEncoder(
        num_speakers=32,
        speaker_embedding_dim=24,
        n_mels=80,
        d_model=48,
    )

    condition = encoder(
        speaker_id=torch.tensor([1, 2], dtype=torch.long),
        ref_mel=torch.randn(2, 5, 80),
    )

    assert condition.shape == (2, 48)


def test_canonical_full_share_is_exported_from_unified_namespace() -> None:
    CanonicalFullShareModel = _load_symbol("src.models.unified", "CanonicalFullShareModel")

    assert CanonicalFullShareModel.__name__ == "CanonicalFullShareModel"


def test_canonical_shared_trunk_is_exported_from_unified_namespace() -> None:
    CanonicalSharedTrunkModel = _load_symbol("src.models.unified", "CanonicalSharedTrunkModel")

    assert CanonicalSharedTrunkModel.__name__ == "CanonicalSharedTrunkModel"


def test_canonical_factorized_content_only_is_exported_from_unified_namespace() -> None:
    CanonicalFactorizedContentOnlyModel = _load_symbol(
        "src.models.unified",
        "CanonicalFactorizedContentOnlyModel",
    )

    assert CanonicalFactorizedContentOnlyModel.__name__ == "CanonicalFactorizedContentOnlyModel"


def test_canonical_full_share_asr_forward_matches_contract() -> None:
    CanonicalFullShareModel = _load_symbol("src.models.unified.canonical_full_share", "CanonicalFullShareModel")
    model = CanonicalFullShareModel(
        vocab_size=32,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        d_model=48,
        ffn_dim=192,
        num_heads=4,
        encoder_layers=2,
        decoder_layers=1,
        num_speakers=32,
        speaker_embedding_dim=24,
        max_text_positions=64,
        max_speech_positions=128,
    )

    output = model.forward_asr(_make_asr_batch())

    assert output["logits"].shape[0] == 2
    assert output["logits"].shape[-1] == 32
    assert output["logit_lens"].shape == (2,)
    assert output["decoder_states"].shape[-1] == 48


def test_canonical_full_share_tts_forward_matches_contract() -> None:
    CanonicalFullShareModel = _load_symbol("src.models.unified.canonical_full_share", "CanonicalFullShareModel")
    model = CanonicalFullShareModel(
        vocab_size=32,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        d_model=48,
        ffn_dim=192,
        num_heads=4,
        encoder_layers=2,
        decoder_layers=1,
        num_speakers=32,
        speaker_embedding_dim=24,
        max_text_positions=64,
        max_speech_positions=128,
    )

    batch = _make_tts_batch()
    output = model.forward_tts(batch)

    assert output["mel"].shape == batch.mel.shape
    assert output["stop_logits"].shape == batch.mel.shape[:2]
    assert output["decoder_states"].shape == (2, 20, 48)


def test_canonical_shared_trunk_routes_asr_and_tts_through_private_edges_and_shared_middle() -> None:
    CanonicalSharedTrunkModel = _load_symbol("src.models.unified.canonical_shared_trunk", "CanonicalSharedTrunkModel")
    model = CanonicalSharedTrunkModel(
        vocab_size=32,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        d_model=48,
        ffn_dim=192,
        num_heads=4,
        encoder_layers=4,
        decoder_layers=3,
        num_speakers=32,
        speaker_embedding_dim=24,
        max_text_positions=64,
        max_speech_positions=128,
    )

    asr_output = model.forward_asr(_make_asr_batch())
    tts_output = model.forward_tts(_make_tts_batch())

    assert asr_output["route"]["encoder_edge"] is model.speech_encoder_edge
    assert asr_output["route"]["decoder_tail"] is model.text_decoder_tail
    assert tts_output["route"]["encoder_edge"] is model.text_encoder_edge
    assert tts_output["route"]["decoder_tail"] is model.speech_decoder_tail
    assert asr_output["route"]["shared_encoder"] is model.shared_encoder_middle
    assert tts_output["route"]["shared_encoder"] is model.shared_encoder_middle
    assert asr_output["route"]["shared_decoder"] is model.shared_decoder_middle
    assert tts_output["route"]["shared_decoder"] is model.shared_decoder_middle


def test_canonical_factorized_content_only_keeps_asr_independent_from_za_modules() -> None:
    CanonicalFactorizedContentOnlyModel = _load_symbol(
        "src.models.unified.canonical_factorized_content_only",
        "CanonicalFactorizedContentOnlyModel",
    )
    model = CanonicalFactorizedContentOnlyModel(
        vocab_size=32,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        d_model=48,
        ffn_dim=192,
        num_heads=4,
        encoder_layers=5,
        decoder_layers=4,
        num_speakers=32,
        speaker_embedding_dim=24,
        max_text_positions=64,
        max_speech_positions=128,
    )
    model.eval()
    batch = _make_asr_batch()

    before = model.forward_asr(batch)
    with torch.no_grad():
        for parameter in model.speaker_reference_encoder.parameters():
            parameter.add_(torch.randn_like(parameter) * 3.0)
        for parameter in model.acoustic_conditioner.parameters():
            parameter.add_(torch.randn_like(parameter) * 3.0)
        for parameter in model.acoustic_renderer.parameters():
            parameter.add_(torch.randn_like(parameter) * 3.0)
    after = model.forward_asr(batch)

    assert torch.allclose(before["logits"], after["logits"])
    assert torch.allclose(before["z_c"], after["z_c"])
    assert "z_a" not in after


def test_canonical_factorized_content_only_uses_za_only_in_private_tts_acoustic_path() -> None:
    CanonicalFactorizedContentOnlyModel = _load_symbol(
        "src.models.unified.canonical_factorized_content_only",
        "CanonicalFactorizedContentOnlyModel",
    )
    model = CanonicalFactorizedContentOnlyModel(
        vocab_size=32,
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        d_model=48,
        ffn_dim=192,
        num_heads=4,
        encoder_layers=5,
        decoder_layers=4,
        num_speakers=32,
        speaker_embedding_dim=24,
        max_text_positions=64,
        max_speech_positions=128,
    )
    model.eval()

    batch_a = _make_conditioned_tts_batch(speaker_ids=(1, 2), ref_scale=0.25)
    batch_b = _make_conditioned_tts_batch(speaker_ids=(3, 4), ref_scale=1.5)

    output_a = model.forward_tts(batch_a)
    output_b = model.forward_tts(batch_b)

    assert torch.allclose(output_a["z_c"], output_b["z_c"])
    assert not torch.allclose(output_a["z_a"], output_b["z_a"])
    assert not torch.allclose(output_a["mel"], output_b["mel"])


@pytest.mark.parametrize(
    ("task_name", "model_name", "module_name", "symbol_name", "model_overrides"),
    [
        (
            "unified_full_share",
            "unified_full_share_300m",
            "src.models.unified.canonical_full_share",
            "CanonicalFullShareModel",
            [
                "model.d_model=48",
                "model.ffn_dim=192",
                "model.num_heads=4",
                "model.encoder_layers=2",
                "model.decoder_layers=1",
                "model.num_speakers=32",
                "model.speaker_embedding_dim=24",
                "model.max_text_positions=64",
                "model.max_speech_positions=128",
            ],
        ),
        (
            "unified_shared_trunk",
            "unified_shared_trunk_300m",
            "src.models.unified.canonical_shared_trunk",
            "CanonicalSharedTrunkModel",
            [
                "model.d_model=48",
                "model.ffn_dim=192",
                "model.num_heads=4",
                "model.encoder_layers=4",
                "model.decoder_layers=3",
                "model.num_speakers=32",
                "model.speaker_embedding_dim=24",
                "model.max_text_positions=64",
                "model.max_speech_positions=128",
            ],
        ),
        (
            "unified_factorized_content_only",
            "unified_factorized_content_only_300m",
            "src.models.unified.canonical_factorized_content_only",
            "CanonicalFactorizedContentOnlyModel",
            [
                "model.d_model=48",
                "model.ffn_dim=192",
                "model.num_heads=4",
                "model.encoder_layers=5",
                "model.decoder_layers=4",
                "model.num_speakers=32",
                "model.speaker_embedding_dim=24",
                "model.max_text_positions=64",
                "model.max_speech_positions=128",
            ],
        ),
    ],
)
def test_unified_task_build_model_supports_canonical_model_leaves(
    task_name: str,
    model_name: str,
    module_name: str,
    symbol_name: str,
    model_overrides: list[str],
) -> None:
    cfg = compose_config(
        f"task={task_name}",
        "data=unified_librispeech_libritts",
        f"model={model_name}",
        "experiment=unified_canonical_ablation",
        *model_overrides,
    )
    expected_type = _load_symbol(module_name, symbol_name)

    model = UnifiedTask(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))).build_model()

    assert isinstance(model, expected_type)


@pytest.mark.parametrize(
    ("row_name", "model_name", "module_name", "symbol_name"),
    CANONICAL_ROWS,
)
def test_canonical_row_metadata_reports_expected_name_and_budget(
    row_name: str,
    model_name: str,
    module_name: str,
    symbol_name: str,
) -> None:
    model_cls = _load_symbol(module_name, symbol_name)
    model = model_cls(vocab_size=32, device="meta")

    assert model.metadata.row_name == row_name
    assert model.metadata.model_name == model_name
    assert 291_000_000 <= model.metadata.total_parameter_count <= 301_000_000
    assert model.metadata.total_parameter_count == (
        model.metadata.shared_parameter_count + model.metadata.private_parameter_count
    )
