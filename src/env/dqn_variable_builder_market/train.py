"""Treina a DQN construtora em um mercado exógeno de preços variáveis."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.env.dqn_2agents.train import load_config, run_training
from src.env.dqn_variable_builder_market.environment import (
    ConvVariableBuilderMarketEnvironment,
)
from src.utils.logger import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Treina uma DQN construtora sem ações especulativas."
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    run_training(
        config,
        config_path=args.config,
        environment_class=ConvVariableBuilderMarketEnvironment,
    )


if __name__ == "__main__":
    main()

