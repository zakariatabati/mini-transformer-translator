"""Plot decoder cross-attention between Spanish target and English source tokens."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.inference.translate import load_trained_model


def visualize_attention(
    source_sentence: str,
    target_sentence: str,
    output_path: str | Path = "logs/attention.png",
    config_path: str | Path = "configs/config.yaml",
    checkpoint_path: str | Path = "checkpoints/best.pt",
    tokenizer_dir: str | Path = "models/tokenizers",
    layer: int = -1,
) -> Path:
    """Save an attention heatmap for a source/target sentence pair."""
    model, source_tokenizer, target_tokenizer, device, config = load_trained_model(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        tokenizer_dir=tokenizer_dir,
    )
    max_length = int(config["data"]["max_sequence_length"])
    source_ids = source_tokenizer.encode(source_sentence)
    target_ids = target_tokenizer.encode(target_sentence)
    if len(source_ids) > max_length:
        source_ids = source_ids[: max_length - 1] + [source_tokenizer.eos_id]
    if len(target_ids) > max_length:
        target_ids = target_ids[: max_length - 1] + [target_tokenizer.eos_id]

    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    target = torch.tensor([target_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        result = model(source, target, return_attention=True)
    _, attention_maps = result

    cross_attention = attention_maps["decoder_cross"]
    if not cross_attention:
        raise ValueError("The model has no decoder layers to visualize")
    if not -len(cross_attention) <= layer < len(cross_attention):
        raise IndexError(f"layer {layer} is outside the decoder layer range")
    # Average heads to show aggregate source-token focus for each target token.
    weights = cross_attention[layer][0].mean(dim=0).cpu().numpy()
    source_tokens = [
        source_tokenizer.tokenizer.id_to_token(token_id) or str(token_id)
        for token_id in source_ids
    ]
    target_tokens = [
        target_tokenizer.tokenizer.id_to_token(token_id) or str(token_id)
        for token_id in target_ids
    ]

    width = max(8, min(18, len(source_tokens) * 0.55))
    height = max(5, min(14, len(target_tokens) * 0.45))
    figure, axis = plt.subplots(figsize=(width, height))
    image = axis.imshow(weights, aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(source_tokens)), labels=source_tokens, rotation=45, ha="right")
    axis.set_yticks(range(len(target_tokens)), labels=target_tokens)
    axis.set_xlabel("English source tokens")
    axis.set_ylabel("Spanish target tokens")
    axis.set_title(f"Decoder Cross-Attention — Layer {layer % len(cross_attention) + 1}")
    figure.colorbar(image, ax=axis, label="Attention weight")
    figure.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    print(f"Saved attention visualization to {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", default="logs/attention.png")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tokenizer-dir", default="models/tokenizers")
    parser.add_argument("--layer", type=int, default=-1)
    args = parser.parse_args()
    visualize_attention(
        source_sentence=args.source,
        target_sentence=args.target,
        output_path=args.output,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        layer=args.layer,
    )


if __name__ == "__main__":
    main()
