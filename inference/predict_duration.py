from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model.hoi_flow.duration import TextDurationPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument("--text-model-path")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing duration checkpoint: {checkpoint}")
    predictor = TextDurationPredictor.load(
        checkpoint,
        device=device,
        text_model_path=args.text_model_path,
    )
    frames = predictor.predict_frames(args.text)
    for caption, length in zip(args.text, frames.tolist(), strict=True):
        print(f"frames={int(length)} text={caption}")


if __name__ == "__main__":
    main()
