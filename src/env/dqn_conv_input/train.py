"""Treina a DQN convolucional no cenário mínimo de sobrevivência."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.env.dqn_2agents.train import (
    configure_logging,
    load_config,
    run_training,
)
from src.env.dqn_conv_input.environment import ConvFoodEnvironment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="Arquivo YAML com parâmetros do ambiente e treinamento.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    run_training(
        load_config(args.config),
        config_path=args.config,
        environment_class=ConvFoodEnvironment,
    )


if __name__ == "__main__":
    main()
