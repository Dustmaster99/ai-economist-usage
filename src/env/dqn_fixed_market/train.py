"""Executa o currículo de DQN com mercado simples a preço fixo."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.env.dqn_2agents.train import load_config, run_training
from src.env.dqn_fixed_market.environment import ConvFixedMarketEnvironment
from src.utils.logger import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Treina DQN compartilhada com mercado fixo de madeira e pedra."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    run_training(
        config,
        config_path=args.config,
        environment_class=ConvFixedMarketEnvironment,
    )


if __name__ == "__main__":
    main()

