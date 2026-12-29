"""Entry point for training the wheel-legged quadruped policy."""
from locomotion.training import parse_args


if __name__ == '__main__':
    args = parse_args()
    from locomotion.training import run_training
    run_training(args)
