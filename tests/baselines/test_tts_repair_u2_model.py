import torch

from src.models.baselines.tts_speecht5_repair_u2 import TTSSpeechT5RepairU2Model


def test_tts_repair_u2_generate_stops_from_stop_token_with_reduction_factor() -> None:
    model = TTSSpeechT5RepairU2Model(
        vocab_size=32,
        n_mels=4,
        d_model=16,
        ffn_dim=64,
        num_heads=4,
        encoder_layers=1,
        decoder_layers=1,
        num_speakers=8,
        speaker_embedding_dim=8,
        max_text_positions=16,
        max_speech_positions=12,
        reduction_factor=2,
        stop_threshold=0.5,
        dropout=0.0,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    generated = model.generate(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        max_frames=12,
    )

    assert model.reduction_factor == 2
    assert generated["mel"].shape == (1, 2, 4)
    assert generated["predicted_mel_lens"].tolist() == [2]
    assert generated["stop_step_count"].tolist() == [1]

