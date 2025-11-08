"""Entry point for training the wheel-legged quadruped policy."""

from __future__ import annotations

import genesis as gs

from training import parse_args, run_training


def main() -> None:
    args = parse_args()

    gs.init(logging_level="warning", backend=gs.gpu)

    run_training(args)


if __name__ == "__main__":
    main()
