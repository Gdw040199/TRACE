# Entry point adapted from reference_code/MotionGPT3/app.py and the project's evaluation CLIs.
from __future__ import annotations

import argparse
from pathlib import Path

from app.hoi_demo import DemoSettings, UnifiedHOIDemoRuntime
from app.hoi_demo.ui import build_demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/unified_hoi_app.json")
    parser.add_argument("--server-name")
    parser.add_argument("--server-port", type=int)
    parser.add_argument("--share", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = DemoSettings.load(Path(args.config))
    runtime = UnifiedHOIDemoRuntime(settings)
    demo = build_demo(runtime)
    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name=args.server_name or settings.server_name,
        server_port=args.server_port or settings.server_port,
        share=settings.share if args.share is None else args.share,
        allowed_paths=[str(settings.output_dir)],
    )


if __name__ == "__main__":
    main()
