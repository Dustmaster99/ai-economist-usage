"""Treina uma DQN compartilhada no cenário econômico com dois trabalhadores."""

from __future__ import annotations

import argparse
import csv
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import yaml

from src.env.dqn_2agents.environment import SharedPolicyEnvironment
from src.models.dqn import (
    ConvSharedDQNAgent,
    NStepAccumulator,
    ReplayBuffer,
    SharedDQNAgent,
)
from src.utils.action_analysis import (
    ACTION_GROUPS,
    MARKET_ACTION_GROUPS,
    action_group,
    action_groups_for_worker,
    add_action_metrics,
    market_action_group,
    save_action_group_csv,
    save_action_group_heatmap,
)
from src.utils.logger import configure_logging
from src.utils.mlflow_tracker import MLflowTracker
from src.utils.rendering import save_contact_sheet, save_world_snapshot

logger = logging.getLogger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def epsilon_at_step(config: Mapping[str, Any], step: int) -> float:
    start = float(config["start"])
    end = float(config["end"])
    if step >= int(config["decay_steps"]):
        return end
    fraction = min(1.0, step / max(1, int(config["decay_steps"])))
    return start + fraction * (end - start)


def _partially_transfer_conv_weights(
    agent: Any,
    checkpoint: Mapping[str, Any],
    new_action_strategy: str = "zero_weights_min_bias",
    new_action_delta: float = 0.1,
) -> None:
    """Transfere prefixos compatíveis ao expandir canais, escalares e ações."""
    if checkpoint.get("model_type") != "conv_dqn":
        raise ValueError("Transferência parcial exige um checkpoint conv_dqn.")
    source = checkpoint["model_state_dict"]
    if new_action_strategy not in {"zero_weights_min_bias", "noop_minus_delta"}:
        raise ValueError(
            "model.initialization.new_action_strategy deve ser "
            "'zero_weights_min_bias' ou 'noop_minus_delta'."
        )
    if new_action_delta < 0:
        raise ValueError("model.initialization.new_action_delta não pode ser negativo.")
    target = agent.online.state_dict()
    first_conv_key = "encoder.convolutions.0.weight"
    first_head_key = "q_head.0.weight"
    output_weight_keys = [
        key for key in target if key.startswith("q_head.") and key.endswith(".weight")
    ]
    output_weight_key = max(output_weight_keys, key=lambda key: int(key.split(".")[1]))
    output_bias_key = output_weight_key.replace(".weight", ".bias")
    allowed_expansions = {first_conv_key, first_head_key, output_weight_key, output_bias_key}

    transferred = {}
    for key, target_value in target.items():
        if key not in source:
            if key.startswith("market_adapter."):
                transferred[key] = target_value
                continue
            raise ValueError(f"Parâmetro ausente no checkpoint parcial: {key}")
        source_value = source[key].to(device=target_value.device, dtype=target_value.dtype)
        if source_value.shape == target_value.shape:
            transferred[key] = source_value
            continue
        if key not in allowed_expansions:
            raise ValueError(
                f"Forma incompatível fora das expansões permitidas em {key}: "
                f"{tuple(source_value.shape)} -> {tuple(target_value.shape)}"
            )
        if key == first_conv_key:
            if source_value.shape[0] != target_value.shape[0]:
                raise ValueError("A quantidade de filtros da primeira convolução mudou.")
            expanded = torch.zeros_like(target_value)
            expanded[:, : source_value.shape[1]] = source_value
        elif key == first_head_key:
            if source_value.shape[0] != target_value.shape[0]:
                raise ValueError("A primeira camada da cabeça DQN mudou de largura.")
            expanded = torch.zeros_like(target_value)
            expanded[:, : source_value.shape[1]] = source_value
        elif key == output_weight_key:
            if source_value.shape[1] != target_value.shape[1]:
                raise ValueError("A camada de saída mudou além da quantidade de ações.")
            expanded = torch.zeros_like(target_value)
            expanded[: source_value.shape[0]] = source_value
            if new_action_strategy == "noop_minus_delta":
                expanded[source_value.shape[0] :] = source_value[0]
        else:
            expanded = torch.empty_like(target_value)
            expanded[: source_value.shape[0]] = source_value
            if new_action_strategy == "noop_minus_delta":
                expanded[source_value.shape[0] :] = (
                    source_value[0] - new_action_delta
                )
            else:
                expanded[source_value.shape[0] :] = source_value.min() - 0.1
        transferred[key] = expanded

    agent.online.load_state_dict(transferred)


def initialize_agent_weights(agent: Any, model_config: Mapping[str, Any]) -> Path | None:
    """Opcionalmente inicializa online/target a partir de um checkpoint existente."""
    initialization = dict(model_config.get("initialization", {}))
    if not bool(initialization.get("load_checkpoint", False)):
        agent.initialization_checkpoint = None
        return None

    configured_path = initialization.get("checkpoint_path")
    if not configured_path:
        raise ValueError(
            "model.initialization.checkpoint_path é obrigatório quando "
            "load_checkpoint=true."
        )
    checkpoint_path = Path(str(configured_path))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint de inicialização não encontrado: {checkpoint_path.resolve()}"
        )
    checkpoint = torch.load(checkpoint_path, map_location=agent.device)
    checkpoint_action_dim = int(checkpoint.get("action_dim", -1))
    checkpoint_observation_dim = int(checkpoint.get("observation_dim", -1))
    partial_transfer = bool(initialization.get("allow_partial_transfer", False))
    dimensions_match = (
        checkpoint_action_dim == agent.action_dim
        and checkpoint_observation_dim == agent.observation_dim
    )
    if (
        not dimensions_match
        and not partial_transfer
        and checkpoint_action_dim != agent.action_dim
    ):
        raise ValueError(
            "O action_dim do checkpoint não corresponde ao ambiente atual: "
            f"{checkpoint_action_dim} != {agent.action_dim}."
        )
    if (
        not dimensions_match
        and not partial_transfer
        and checkpoint_observation_dim != agent.observation_dim
    ):
        raise ValueError(
            "O observation_dim do checkpoint não corresponde ao encoder atual: "
            f"{checkpoint_observation_dim} != {agent.observation_dim}."
        )
    if partial_transfer and not dimensions_match:
        new_action_strategy = str(
            initialization.get("new_action_strategy", "zero_weights_min_bias")
        )
        new_action_delta = float(initialization.get("new_action_delta", 0.1))
        _partially_transfer_conv_weights(
            agent,
            checkpoint,
            new_action_strategy=new_action_strategy,
            new_action_delta=new_action_delta,
        )
        agent.initialization_transfer = "partial"
        agent.new_action_initialization = new_action_strategy
        agent.new_action_delta = new_action_delta
    else:
        try:
            agent.online.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as error:
            raise ValueError(
                "A arquitetura configurada não é compatível com o checkpoint de "
                "inicialização."
            ) from error
        agent.initialization_transfer = "full"
    agent.sync_target()
    # Fine-tuning começa com Adam e contadores novos; somente os pesos são transferidos.
    agent.updates = 0
    agent.initialization_checkpoint = str(checkpoint_path.resolve())
    logger.info(
        "Pesos iniciais carregados de %s (%s)",
        checkpoint_path.resolve(),
        agent.initialization_transfer,
    )
    return checkpoint_path


def create_agent_and_buffer(
    environment: SharedPolicyEnvironment, config: Mapping[str, Any], seed: int
) -> tuple[Any, ReplayBuffer]:
    model_config = config["model"]
    training_config = config["training"]
    replay_config = config["replay_buffer"]
    use_gpu = bool(training_config.get("use_gpu", False))
    gpu_device = int(training_config.get("gpu_device", 0))
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError(
            "training.use_gpu=true, mas o PyTorch instalado não possui CUDA disponível. "
            "Instale uma distribuição CUDA compatível ou use use_gpu=false."
        )
    device = f"cuda:{gpu_device}" if use_gpu else "cpu"
    if use_gpu:
        torch.cuda.set_device(gpu_device)
    common = {
        "action_dim": environment.action_dim,
        "hidden_dims": model_config["hidden_dims"],
        "learning_rate": float(training_config["learning_rate"]),
        "gamma": float(training_config["gamma"]),
        "gradient_clip": float(training_config["gradient_clip"]),
        "device": str(device),
        "seed": seed,
        "algorithm": str(model_config.get("algorithm", "dqn")),
    }
    if model_config.get("input_encoder", "flat") == "conv":
        agent = ConvSharedDQNAgent(
            spatial_shape=environment.spatial_shape,
            vector_dim=environment.vector_dim,
            encoder_config=model_config["conv_encoder"],
            market_adapter_config=model_config.get("market_adapter"),
            **common,
        )
    else:
        agent = SharedDQNAgent(observation_dim=environment.observation_dim, **common)
    initialize_agent_weights(agent, model_config)
    replay_buffer = ReplayBuffer(
        capacity=int(replay_config["capacity"]),
        observation_dim=environment.observation_dim,
        action_dim=environment.action_dim,
        seed=seed,
        market_fraction=float(replay_config.get("market_fraction", 0.0)),
        completed_cycle_fraction=float(
            replay_config.get("completed_cycle_fraction", 0.0)
        ),
        first_market_action=replay_config.get("first_market_action"),
        first_completed_cycle_action=replay_config.get(
            "first_completed_cycle_action"
        ),
    )
    return agent, replay_buffer


def run_training(
    config: Mapping[str, Any],
    config_path: Optional[Path] = None,
    environment_class: type = SharedPolicyEnvironment,
) -> Path:
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if bool(config["training"].get("use_gpu", False)) and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    training_config = config["training"]
    episodes = int(training_config["episodes"])
    tracking_database = Path(config["experiment"]["tracking_database"])
    mlflow_artifact_dir = Path(config["experiment"]["mlflow_artifact_dir"])
    artifact_root = Path(config["experiment"]["artifact_dir"])
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_prefix = config["experiment"].get("run_prefix", "shared-dqn")
    run_name = config["experiment"].get("run_name") or f"{run_prefix}-{timestamp}"
    output_dir = artifact_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    tracker = MLflowTracker(
        database_path=tracking_database,
        artifact_dir=mlflow_artifact_dir,
        experiment_name=config["experiment"]["name"],
        run_name=run_name,
    )
    try:
        tracker.log_config(config)
        tracker.set_tags(
            {
                "algorithm": config["model"].get("algorithm", "dqn"),
                "policy": "shared",
                "workers": config["environment"]["n_agents"],
                "reward": config["experiment"].get(
                    "reward_name",
                    "incremental_utility_with_starvation_and_reserve_shortfall",
                ),
            }
        )
        if config_path is not None:
            tracker.log_artifact(config_path, "configuration")

        environment = environment_class(config["environment"], seed=seed)
        environment.reset()
        agent, replay_buffer = create_agent_and_buffer(environment, config, seed)
        encoder_freeze_episodes = int(training_config.get("encoder_freeze_episodes", 0))
        if encoder_freeze_episodes < 0:
            raise ValueError("training.encoder_freeze_episodes não pode ser negativo.")
        if encoder_freeze_episodes and not isinstance(agent, ConvSharedDQNAgent):
            raise ValueError(
                "training.encoder_freeze_episodes exige model.input_encoder=conv."
            )
        if encoder_freeze_episodes:
            agent.set_encoder_trainable(False)
        new_action_only_episodes = int(
            training_config.get("new_action_only_episodes", 0)
        )
        first_new_action = int(training_config.get("first_new_action", 0))
        post_new_action_learning_rate = training_config.get(
            "post_new_action_learning_rate"
        )
        if new_action_only_episodes < 0:
            raise ValueError("training.new_action_only_episodes não pode ser negativo.")
        if new_action_only_episodes:
            if not isinstance(agent, ConvSharedDQNAgent):
                raise ValueError(
                    "training.new_action_only_episodes exige model.input_encoder=conv."
                )
            if not 0 < first_new_action < agent.action_dim:
                raise ValueError(
                    "training.first_new_action deve separar ações antigas e novas."
                )
            if post_new_action_learning_rate is None:
                raise ValueError(
                    "new_action_only_episodes exige post_new_action_learning_rate."
                )
            post_new_action_learning_rate = float(post_new_action_learning_rate)
            if post_new_action_learning_rate <= 0:
                raise ValueError(
                    "training.post_new_action_learning_rate deve ser positivo."
                )
            agent.set_new_action_rows_only_trainable(first_new_action)
        conditional_head_release = bool(
            training_config.get("conditional_head_release", False)
        )
        head_release_min_survival_rate = float(
            training_config.get("head_release_min_survival_rate", 0.0)
        )
        head_release_min_mean_realized_profit = float(
            training_config.get("head_release_min_mean_realized_profit", 0.0)
        )
        head_release_min_net_sale_edge = float(
            training_config.get("head_release_min_net_sale_edge", 0.0)
        )
        head_release_required_evaluations = int(
            training_config.get(
                "head_release_required_consecutive_evaluations", 1
            )
        )
        encoder_release_after_head_episodes = int(
            training_config.get("encoder_release_after_head_episodes", 0)
        )
        if conditional_head_release and not new_action_only_episodes:
            raise ValueError(
                "conditional_head_release exige new_action_only_episodes > 0."
            )
        if not 0 <= head_release_min_survival_rate <= 1:
            raise ValueError("head_release_min_survival_rate deve estar em [0, 1].")
        if head_release_min_mean_realized_profit <= 0 and conditional_head_release:
            raise ValueError(
                "head_release_min_mean_realized_profit deve ser maior que zero."
            )
        if head_release_required_evaluations < 1:
            raise ValueError(
                "head_release_required_consecutive_evaluations deve ser positivo."
            )
        if encoder_release_after_head_episodes < 0:
            raise ValueError(
                "encoder_release_after_head_episodes não pode ser negativo."
            )
        q_head_released = not bool(new_action_only_episodes)
        q_head_release_episode: int | None = None
        head_release_eligible_streak = 0
        initialization_checkpoint = getattr(agent, "initialization_checkpoint", None)
        tracker.set_tags(
            {
                "compute_device": str(agent.device),
                "cuda_available": torch.cuda.is_available(),
                "initialization_mode": (
                    "checkpoint" if initialization_checkpoint else "random"
                ),
                "initialization_checkpoint": initialization_checkpoint or "",
                "initialization_transfer": getattr(
                    agent, "initialization_transfer", "random"
                ),
                "new_action_initialization": getattr(
                    agent, "new_action_initialization", "not_applicable"
                ),
                "new_action_delta": getattr(agent, "new_action_delta", 0.0),
                "encoder_freeze_episodes": encoder_freeze_episodes,
                "new_action_only_episodes": new_action_only_episodes,
                "first_new_action": first_new_action,
                "post_new_action_learning_rate": (
                    post_new_action_learning_rate or 0.0
                ),
                "conditional_head_release": conditional_head_release,
                "head_release_min_survival_rate": (
                    head_release_min_survival_rate
                ),
                "head_release_min_mean_realized_profit": (
                    head_release_min_mean_realized_profit
                ),
                "head_release_min_net_sale_edge": head_release_min_net_sale_edge,
            }
        )
        if initialization_checkpoint:
            tracker.log_artifact(Path(initialization_checkpoint), "initialization")
        evaluation_episodes = int(training_config["evaluation_episodes"])
        evaluation_seed_offset = int(training_config.get("evaluation_seed_offset", 10_000))
        evaluation_seeds = tuple(
            seed + evaluation_seed_offset + index for index in range(evaluation_episodes)
        )
        final_evaluation_episodes = int(
            training_config.get("final_evaluation_episodes", 100)
        )
        final_evaluation_seed_offset = int(
            training_config.get("final_evaluation_seed_offset", 100_000)
        )
        if final_evaluation_episodes < 1:
            raise ValueError("training.final_evaluation_episodes deve ser positivo.")
        final_evaluation_seeds = tuple(
            seed + final_evaluation_seed_offset + index
            for index in range(final_evaluation_episodes)
        )
        if set(evaluation_seeds) & set(final_evaluation_seeds):
            raise ValueError("Os bancos de seeds periódico e final devem ser distintos.")
        reward_scale = float(training_config.get("reward_scale", 1.0))
        if reward_scale <= 0:
            raise ValueError("training.reward_scale deve ser maior que zero.")

        global_step = 0
        total_training_seconds = 0.0
        history: list[dict[str, float]] = []
        action_group_history = {worker_id: [] for worker_id in environment.worker_ids}
        market_action_history = {worker_id: [] for worker_id in environment.worker_ids}
        best_survival_score = (
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
        )
        best_mean_starvation_score = (
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
        )
        best_utility_score = (
            float("inf"),
            float("inf"),
            float("inf"),
            float("inf"),
        )
        best_safe_utility_score = (
            float("inf"),
            float("inf"),
            float("inf"),
        )
        best_safe_trading_profit_score = (float("inf"), float("inf"))
        safe_trading_min_survival_rate = float(
            training_config.get("safe_trading_min_survival_rate", 0.0)
        )
        safe_trading_max_mean_starvation = float(
            training_config.get(
                "safe_trading_max_mean_starvation_steps", float("inf")
            )
        )
        safe_trading_min_mean_realized_profit = float(
            training_config.get("safe_trading_min_mean_realized_profit", 0.0)
        )
        safe_trading_min_net_sale_edge = float(
            training_config.get("safe_trading_min_net_sale_edge", 0.0)
        )
        safe_utility_min_survival_rate = training_config.get(
            "safe_utility_min_survival_rate"
        )
        if safe_utility_min_survival_rate is not None:
            safe_utility_min_survival_rate = float(safe_utility_min_survival_rate)
            if not 0 <= safe_utility_min_survival_rate <= 1:
                raise ValueError(
                    "training.safe_utility_min_survival_rate deve estar entre 0 e 1."
                )
        safe_utility_min_full_survival_rate = training_config.get(
            "safe_utility_min_full_episode_survival_rate"
        )
        if safe_utility_min_full_survival_rate is not None:
            safe_utility_min_full_survival_rate = float(
                safe_utility_min_full_survival_rate
            )
            if not 0 <= safe_utility_min_full_survival_rate <= 1:
                raise ValueError(
                    "training.safe_utility_min_full_episode_survival_rate deve "
                    "estar entre 0 e 1."
                )
        safe_utility_max_mean_starvation = training_config.get(
            "safe_utility_max_mean_starvation_steps"
        )
        if safe_utility_max_mean_starvation is not None:
            safe_utility_max_mean_starvation = float(
                safe_utility_max_mean_starvation
            )
            if safe_utility_max_mean_starvation < 0:
                raise ValueError(
                    "training.safe_utility_max_mean_starvation_steps não pode "
                    "ser negativo."
                )
        best_survival_policy_path = output_dir / "policy_best_survival.pt"
        best_mean_starvation_policy_path = (
            output_dir / "policy_best_mean_starvation.pt"
        )
        best_utility_policy_path = output_dir / "policy_best_utility.pt"
        best_safe_utility_policy_path = output_dir / "policy_best_safe_utility.pt"
        best_safe_trading_profit_policy_path = (
            output_dir / "policy_best_safe_trading_profit.pt"
        )
        if initialization_checkpoint:
            initial_evaluation = evaluate_policy(
                config["environment"],
                agent,
                seeds=evaluation_seeds,
                environment_class=environment_class,
            )
            best_survival_score = (
                -initial_evaluation["evaluation_survival_rate"],
                initial_evaluation["evaluation_max_starvation_steps"],
                initial_evaluation["evaluation_total_starvation_steps_mean"],
                -initial_evaluation["evaluation_utility_mean"],
            )
            best_mean_starvation_score = (
                initial_evaluation["evaluation_total_starvation_steps_mean"],
                initial_evaluation["evaluation_max_starvation_steps"],
                -initial_evaluation["evaluation_survival_rate"],
                -initial_evaluation["evaluation_utility_mean"],
            )
            best_utility_score = (
                -initial_evaluation["evaluation_utility_mean"],
                -initial_evaluation["evaluation_survival_rate"],
                initial_evaluation["evaluation_total_starvation_steps_mean"],
                initial_evaluation["evaluation_max_starvation_steps"],
            )
            initial_metadata = {
                "worker_ids": environment.worker_ids,
                "scenario_name": config["environment"]["scenario_name"],
                "reward": config["experiment"].get("reward_name"),
                "selection_metric": best_survival_score,
                "selection_strategy": "initial_checkpoint_baseline",
                "evaluation_seeds": evaluation_seeds,
                "selected_at_episode": -1,
                "source_checkpoint": initialization_checkpoint,
                "config": config,
            }
            agent.save(best_survival_policy_path, metadata=initial_metadata)
            agent.save(
                best_mean_starvation_policy_path,
                metadata={
                    **initial_metadata,
                    "selection_metric": best_mean_starvation_score,
                },
            )
            agent.save(
                best_utility_policy_path,
                metadata={
                    **initial_metadata,
                    "selection_metric": best_utility_score,
                    "selection_strategy": "utility_mean_first",
                },
            )
            initial_safe_utility_eligible = bool(
                safe_utility_min_survival_rate is not None
                and initial_evaluation["evaluation_survival_rate"]
                >= safe_utility_min_survival_rate
                and (
                    safe_utility_min_full_survival_rate is None
                    or initial_evaluation[
                        "evaluation_full_episode_survival_rate"
                    ]
                    >= safe_utility_min_full_survival_rate
                )
                and (
                    safe_utility_max_mean_starvation is None
                    or initial_evaluation[
                        "evaluation_total_starvation_steps_mean"
                    ]
                    <= safe_utility_max_mean_starvation
                )
            )
            if initial_safe_utility_eligible:
                best_safe_utility_score = (
                    -initial_evaluation["evaluation_utility_mean"],
                    initial_evaluation["evaluation_total_starvation_steps_mean"],
                    initial_evaluation["evaluation_max_starvation_steps"],
                )
                agent.save(
                    best_safe_utility_policy_path,
                    metadata={
                        **initial_metadata,
                        "selection_metric": best_safe_utility_score,
                        "selection_strategy": "utility_with_survival_constraint",
                        "minimum_survival_rate": safe_utility_min_survival_rate,
                        "minimum_full_episode_survival_rate": (
                            safe_utility_min_full_survival_rate
                        ),
                        "maximum_mean_starvation_steps": (
                            safe_utility_max_mean_starvation
                        ),
                    },
                )
            tracker.log_metrics(
                {
                    f"initial_{key[len('evaluation_'):]}": value
                    for key, value in initial_evaluation.items()
                },
                step=0,
            )
            logger.info(
                "Baseline carregada: survival=%.3f fome_média=%.3f",
                initial_evaluation["evaluation_survival_rate"],
                initial_evaluation["evaluation_total_starvation_steps_mean"],
            )
        early_stopping_patience = int(
            training_config.get("early_stopping_patience_evaluations", 0)
        )
        if early_stopping_patience < 0:
            raise ValueError(
                "training.early_stopping_patience_evaluations não pode ser negativo."
            )
        early_stopping_strategy = str(
            training_config.get("early_stopping_strategy", "survival")
        )
        if early_stopping_strategy not in {"survival", "safe_utility"}:
            raise ValueError(
                "training.early_stopping_strategy deve ser 'survival' ou "
                "'safe_utility'."
            )
        if (
            early_stopping_strategy == "safe_utility"
            and safe_utility_min_survival_rate is None
        ):
            raise ValueError(
                "early_stopping_strategy=safe_utility exige "
                "safe_utility_min_survival_rate."
            )
        safety_floor_survival_rate = training_config.get(
            "safety_floor_survival_rate"
        )
        if safety_floor_survival_rate is not None:
            safety_floor_survival_rate = float(safety_floor_survival_rate)
            if not 0 <= safety_floor_survival_rate <= 1:
                raise ValueError(
                    "training.safety_floor_survival_rate deve estar entre 0 e 1."
                )
        safety_ceiling_mean_starvation = training_config.get(
            "safety_ceiling_mean_starvation_steps"
        )
        if safety_ceiling_mean_starvation is not None:
            safety_ceiling_mean_starvation = float(
                safety_ceiling_mean_starvation
            )
            if safety_ceiling_mean_starvation < 0:
                raise ValueError(
                    "training.safety_ceiling_mean_starvation_steps não pode "
                    "ser negativo."
                )
        safety_patience = int(
            training_config.get("safety_patience_evaluations", 0)
        )
        if safety_patience < 0:
            raise ValueError(
                "training.safety_patience_evaluations não pode ser negativo."
            )
        if (
            safety_floor_survival_rate is not None
            or safety_ceiling_mean_starvation is not None
        ) and safety_patience == 0:
            raise ValueError(
                "Os limites de segurança exigem safety_patience_evaluations > 0."
            )
        evaluations_without_improvement = 0
        consecutive_unsafe_evaluations = 0
        stopped_early = False
        stop_reason = "completed"
        completed_episode = -1
        balanced_exploration = bool(config["exploration"].get("balance_action_groups", True))
        market_exploration_enabled = "market_start" in config["exploration"]
        market_exploration_config = {
            "start": config["exploration"].get("market_start", 0.0),
            "end": config["exploration"].get("market_end", 0.0),
            "decay_steps": config["exploration"].get("market_decay_steps", 1),
        }
        first_market_action = int(
            config["exploration"].get("first_market_action", first_new_action)
        )
        exploration_groups = {
            worker_id: action_groups_for_worker(environment, worker_id)
            for worker_id in environment.worker_ids
        }
        n_step = int(config["replay_buffer"].get("n_step", 1))
        n_step_accumulators = {
            worker_id: NStepAccumulator(n_step, float(training_config["gamma"]))
            for worker_id in environment.worker_ids
        }
        capture_episodes = {0, episodes // 2, episodes - 1}

        for episode in range(episodes):
            completed_episode = episode
            should_stop = False
            encoder_release_episode = (
                max(
                    encoder_freeze_episodes,
                    (q_head_release_episode or 0)
                    + encoder_release_after_head_episodes,
                )
                if conditional_head_release and q_head_released
                else encoder_freeze_episodes
            )
            can_release_encoder = bool(
                encoder_freeze_episodes
                and not agent.encoder_trainable
                and episode >= encoder_release_episode
                and (not conditional_head_release or q_head_released)
            )
            if can_release_encoder:
                agent.set_encoder_trainable(True)
                logger.info("Encoder convolucional liberado no episódio %d", episode)
            if (
                new_action_only_episodes
                and not conditional_head_release
                and episode == new_action_only_episodes
            ):
                agent.set_q_head_trainable(True)
                agent.set_learning_rate(post_new_action_learning_rate)
                q_head_released = True
                q_head_release_episode = episode
                logger.info(
                    "Cabeça Q completa liberada no episódio %d com learning_rate=%g",
                    episode,
                    post_new_action_learning_rate,
                )
            observations, masks = environment.reset()
            done = False
            episode_rewards = {worker_id: 0.0 for worker_id in environment.worker_ids}
            losses: list[dict[str, float]] = []
            resource_samples: list[float] = []
            world_resource_samples: list[float] = []
            frame_paths: list[Path] = []
            capture_steps = {
                int(round(value)) for value in np.linspace(0, environment.episode_length, 5)
            }
            if episode in capture_episodes:
                frame_paths.append(_capture_frame(environment, output_dir, episode, timestep=0))

            episode_start = time.perf_counter()
            rendering_seconds = 0.0
            episode_steps = 0
            action_group_counts = {
                worker_id: np.zeros(len(ACTION_GROUPS), dtype=np.int64)
                for worker_id in environment.worker_ids
            }
            market_action_counts = {
                worker_id: np.zeros(len(MARKET_ACTION_GROUPS), dtype=np.int64)
                for worker_id in environment.worker_ids
            }
            while not done:
                epsilon = epsilon_at_step(config["exploration"], global_step)
                market_epsilon = (
                    epsilon_at_step(market_exploration_config, global_step)
                    if market_exploration_enabled
                    else 0.0
                )
                actions = {
                    worker_id: agent.select_action(
                        observations[worker_id],
                        masks[worker_id],
                        epsilon,
                        action_groups=(
                            exploration_groups[worker_id] if balanced_exploration else None
                        ),
                        market_epsilon=market_epsilon,
                        first_market_action=first_market_action,
                    )
                    for worker_id in environment.worker_ids
                }
                for worker_id, action in actions.items():
                    group = action_group(environment, worker_id, action)
                    if group is not None:
                        action_group_counts[worker_id][ACTION_GROUPS.index(group)] += 1
                    market_group = market_action_group(environment, worker_id, action)
                    if market_group is not None:
                        market_action_counts[worker_id][
                            MARKET_ACTION_GROUPS.index(market_group)
                        ] += 1
                next_observations, next_masks, rewards, done, _ = environment.step(actions)
                for worker_id in environment.worker_ids:
                    transitions = n_step_accumulators[worker_id].add(
                        observation=observations[worker_id],
                        action=actions[worker_id],
                        reward=reward_scale * rewards[worker_id],
                        next_observation=next_observations[worker_id],
                        done=done,
                        next_action_mask=next_masks[worker_id],
                    )
                    for transition in transitions:
                        replay_buffer.add(
                            observation=transition.observation,
                            action=transition.action,
                            reward=transition.reward,
                            next_observation=transition.next_observation,
                            done=transition.done,
                            next_action_mask=transition.next_action_mask,
                            n_steps=transition.n_steps,
                        )
                    episode_rewards[worker_id] += rewards[worker_id]

                if (
                    len(replay_buffer) >= int(config["replay_buffer"]["learning_starts"])
                    and global_step % int(training_config["train_frequency"]) == 0
                ):
                    for _ in range(int(training_config["gradient_steps"])):
                        losses.append(
                            agent.update(
                                replay_buffer,
                                batch_size=int(config["replay_buffer"]["batch_size"]),
                            )
                        )
                    if agent.updates % int(training_config["target_sync_updates"]) == 0:
                        agent.sync_target()

                observations, masks = next_observations, next_masks
                global_step += 1
                episode_steps += 1
                statistics = environment.worker_statistics()
                resource_samples.append(statistics["resources_mean"])
                world_resource_samples.append(statistics["world_resource_units"])
                if episode in capture_episodes and environment.env.world.timestep in capture_steps:
                    rendering_start = time.perf_counter()
                    frame_paths.append(
                        _capture_frame(
                            environment,
                            output_dir,
                            episode,
                            timestep=environment.env.world.timestep,
                        )
                    )
                    rendering_seconds += time.perf_counter() - rendering_start

            agent.synchronize_device()
            episode_seconds = max(
                time.perf_counter() - episode_start - rendering_seconds,
                1e-9,
            )
            total_training_seconds += episode_seconds
            for worker_id in environment.worker_ids:
                action_group_history[worker_id].append(action_group_counts[worker_id].copy())
                market_action_history[worker_id].append(
                    market_action_counts[worker_id].copy()
                )

            metrics = _episode_metrics(
                environment=environment,
                episode_rewards=episode_rewards,
                resource_samples=resource_samples,
                world_resource_samples=world_resource_samples,
                losses=losses,
                epsilon=epsilon_at_step(config["exploration"], global_step),
                replay_size=len(replay_buffer),
                episode_steps=episode_steps,
                episode_seconds=episode_seconds,
                global_step=global_step,
                total_training_seconds=total_training_seconds,
                device_metrics=agent.device_metrics(),
            )
            add_action_metrics(metrics, action_group_counts, market_action_counts)
            metrics["episode_scaled_reward_mean"] = (
                reward_scale * metrics["episode_reward_mean"]
            )
            metrics["encoder_frozen"] = float(
                isinstance(agent, ConvSharedDQNAgent) and not agent.encoder_trainable
            )
            metrics["new_action_rows_only"] = float(
                bool(new_action_only_episodes) and not q_head_released
            )
            metrics["q_head_released"] = float(q_head_released)
            metrics["market_epsilon"] = float(
                epsilon_at_step(market_exploration_config, global_step)
                if market_exploration_enabled
                else 0.0
            )
            if isinstance(agent, ConvSharedDQNAgent):
                metrics["learning_rate"] = agent.learning_rate
            history.append({"episode": float(episode), **metrics})
            tracker.log_metrics(metrics, step=episode)

            if frame_paths:
                phase = _training_phase(episode, episodes)
                sheet = save_contact_sheet(
                    frame_paths,
                    output_dir / "episode_frames" / f"{phase}_sequence.png",
                    title=f"Treinamento: {phase} — episódio {episode}",
                )
                for frame in frame_paths:
                    tracker.log_artifact(frame, f"episode_frames/{phase}/frames")
                tracker.log_artifact(sheet, f"episode_frames/{phase}")

            evaluation_interval = int(training_config["evaluation_interval"])
            if (episode + 1) % evaluation_interval == 0 or episode == episodes - 1:
                evaluation = evaluate_policy(
                    config["environment"],
                    agent,
                    seeds=evaluation_seeds,
                    environment_class=environment_class,
                )
                survival_score = (
                    -evaluation["evaluation_survival_rate"],
                    evaluation["evaluation_max_starvation_steps"],
                    evaluation["evaluation_total_starvation_steps_mean"],
                    -evaluation["evaluation_utility_mean"],
                )
                mean_starvation_score = (
                    evaluation["evaluation_total_starvation_steps_mean"],
                    evaluation["evaluation_max_starvation_steps"],
                    -evaluation["evaluation_survival_rate"],
                    -evaluation["evaluation_utility_mean"],
                )
                utility_score = (
                    -evaluation["evaluation_utility_mean"],
                    -evaluation["evaluation_survival_rate"],
                    evaluation["evaluation_total_starvation_steps_mean"],
                    evaluation["evaluation_max_starvation_steps"],
                )
                improved_survival = survival_score < best_survival_score
                improved_mean_starvation = (
                    mean_starvation_score < best_mean_starvation_score
                )
                improved_utility = utility_score < best_utility_score
                safe_utility_eligible = bool(
                    safe_utility_min_survival_rate is not None
                    and evaluation["evaluation_survival_rate"]
                    >= safe_utility_min_survival_rate
                    and (
                        safe_utility_min_full_survival_rate is None
                        or evaluation[
                            "evaluation_full_episode_survival_rate"
                        ]
                        >= safe_utility_min_full_survival_rate
                    )
                    and (
                        safe_utility_max_mean_starvation is None
                        or evaluation[
                            "evaluation_total_starvation_steps_mean"
                        ]
                        <= safe_utility_max_mean_starvation
                    )
                )
                safe_utility_score = (
                    -evaluation["evaluation_utility_mean"],
                    evaluation["evaluation_total_starvation_steps_mean"],
                    evaluation["evaluation_max_starvation_steps"],
                )
                improved_safe_utility = bool(
                    safe_utility_eligible
                    and safe_utility_score < best_safe_utility_score
                )
                has_trading_evaluation = (
                    "evaluation_realized_trading_profit_mean" in evaluation
                )
                safe_trading_eligible = bool(
                    has_trading_evaluation
                    and evaluation["evaluation_survival_rate"]
                    >= safe_trading_min_survival_rate
                    and evaluation["evaluation_total_starvation_steps_mean"]
                    <= safe_trading_max_mean_starvation
                    and evaluation["evaluation_realized_trading_profit_mean"]
                    >= safe_trading_min_mean_realized_profit
                    and evaluation["evaluation_net_sale_edge"]
                    > safe_trading_min_net_sale_edge
                )
                safe_trading_profit_score = (
                    -evaluation.get(
                        "evaluation_realized_trading_profit_mean", float("-inf")
                    ),
                    -evaluation.get("evaluation_net_sale_edge", float("-inf")),
                )
                improved_safe_trading_profit = bool(
                    safe_trading_eligible
                    and safe_trading_profit_score
                    < best_safe_trading_profit_score
                )
                if improved_survival:
                    best_survival_score = survival_score
                    agent.save(
                        best_survival_policy_path,
                        metadata={
                            "worker_ids": environment.worker_ids,
                            "scenario_name": config["environment"]["scenario_name"],
                            "reward": (
                                "incremental_utility_with_starvation_and_"
                                "reserve_shortfall"
                            ),
                            "selection_metric": survival_score,
                            "selection_strategy": "survival_rate_first",
                            "evaluation_seeds": evaluation_seeds,
                            "selected_at_episode": episode,
                            "config": dict(config),
                        },
                    )
                if improved_mean_starvation:
                    best_mean_starvation_score = mean_starvation_score
                    agent.save(
                        best_mean_starvation_policy_path,
                        metadata={
                            "worker_ids": environment.worker_ids,
                            "scenario_name": config["environment"]["scenario_name"],
                            "reward": (
                                "incremental_utility_with_starvation_and_"
                                "reserve_shortfall"
                            ),
                            "selection_metric": mean_starvation_score,
                            "selection_strategy": "mean_starvation_first",
                            "evaluation_seeds": evaluation_seeds,
                            "selected_at_episode": episode,
                            "config": dict(config),
                        },
                    )
                if improved_utility:
                    best_utility_score = utility_score
                    agent.save(
                        best_utility_policy_path,
                        metadata={
                            "worker_ids": environment.worker_ids,
                            "scenario_name": config["environment"]["scenario_name"],
                            "reward": config["experiment"].get("reward_name"),
                            "selection_metric": utility_score,
                            "selection_strategy": "utility_mean_first",
                            "evaluation_seeds": evaluation_seeds,
                            "selected_at_episode": episode,
                            "config": dict(config),
                        },
                    )
                if improved_safe_utility:
                    best_safe_utility_score = safe_utility_score
                    agent.save(
                        best_safe_utility_policy_path,
                        metadata={
                            "worker_ids": environment.worker_ids,
                            "scenario_name": config["environment"]["scenario_name"],
                            "reward": config["experiment"].get("reward_name"),
                            "selection_metric": safe_utility_score,
                            "selection_strategy": (
                                "utility_with_survival_constraint"
                            ),
                            "minimum_survival_rate": (
                                safe_utility_min_survival_rate
                            ),
                            "minimum_full_episode_survival_rate": (
                                safe_utility_min_full_survival_rate
                            ),
                            "maximum_mean_starvation_steps": (
                                safe_utility_max_mean_starvation
                            ),
                            "evaluation_seeds": evaluation_seeds,
                            "selected_at_episode": episode,
                            "config": dict(config),
                        },
                    )
                if improved_safe_trading_profit:
                    best_safe_trading_profit_score = safe_trading_profit_score
                    agent.save(
                        best_safe_trading_profit_policy_path,
                        metadata={
                            "worker_ids": environment.worker_ids,
                            "scenario_name": config["environment"]["scenario_name"],
                            "reward": config["experiment"].get("reward_name"),
                            "selection_metric": safe_trading_profit_score,
                            "selection_strategy": (
                                "realized_trading_profit_with_survival_constraint"
                            ),
                            "minimum_survival_rate": (
                                safe_trading_min_survival_rate
                            ),
                            "maximum_mean_starvation_steps": (
                                safe_trading_max_mean_starvation
                            ),
                            "minimum_mean_realized_profit": (
                                safe_trading_min_mean_realized_profit
                            ),
                            "minimum_net_sale_edge": (
                                safe_trading_min_net_sale_edge
                            ),
                            "evaluation_seeds": evaluation_seeds,
                            "selected_at_episode": episode,
                            "config": dict(config),
                        },
                    )
                head_release_eligible = bool(
                    conditional_head_release
                    and not q_head_released
                    and episode + 1 >= new_action_only_episodes
                    and has_trading_evaluation
                    and evaluation["evaluation_survival_rate"]
                    >= head_release_min_survival_rate
                    and evaluation["evaluation_realized_trading_profit_mean"]
                    >= head_release_min_mean_realized_profit
                    and evaluation["evaluation_net_sale_edge"]
                    > head_release_min_net_sale_edge
                )
                if head_release_eligible:
                    head_release_eligible_streak += 1
                elif conditional_head_release and not q_head_released:
                    head_release_eligible_streak = 0
                if (
                    head_release_eligible_streak
                    >= head_release_required_evaluations
                    and not q_head_released
                ):
                    agent.set_q_head_trainable(True)
                    agent.set_learning_rate(post_new_action_learning_rate)
                    q_head_released = True
                    q_head_release_episode = episode + 1
                    logger.info(
                        "Cabeça Q completa liberada após avaliação do episódio %d ",
                        episode,
                    )
                if early_stopping_strategy == "safe_utility":
                    improved_early_stopping_objective = bool(
                        improved_safe_utility
                        or improved_safe_trading_profit
                        or (safe_utility_eligible and improved_survival)
                    )
                else:
                    improved_early_stopping_objective = bool(
                        improved_survival or improved_mean_starvation
                    )
                if improved_early_stopping_objective:
                    evaluations_without_improvement = 0
                else:
                    evaluations_without_improvement += 1
                unsafe_survival = bool(
                    safety_floor_survival_rate is not None
                    and evaluation["evaluation_survival_rate"]
                    < safety_floor_survival_rate
                )
                unsafe_starvation = bool(
                    safety_ceiling_mean_starvation is not None
                    and evaluation["evaluation_total_starvation_steps_mean"]
                    > safety_ceiling_mean_starvation
                )
                if unsafe_survival or unsafe_starvation:
                    consecutive_unsafe_evaluations += 1
                else:
                    consecutive_unsafe_evaluations = 0
                evaluation["evaluation_improved_survival_checkpoint"] = float(
                    improved_survival
                )
                evaluation["evaluation_improved_mean_starvation_checkpoint"] = float(
                    improved_mean_starvation
                )
                evaluation["evaluation_improved_utility_checkpoint"] = float(
                    improved_utility
                )
                evaluation["evaluation_safe_utility_eligible"] = float(
                    safe_utility_eligible
                )
                evaluation["evaluation_improved_safe_utility_checkpoint"] = float(
                    improved_safe_utility
                )
                evaluation["evaluation_safe_trading_profit_eligible"] = float(
                    safe_trading_eligible
                )
                evaluation[
                    "evaluation_improved_safe_trading_profit_checkpoint"
                ] = float(improved_safe_trading_profit)
                evaluation["evaluation_head_release_eligible"] = float(
                    head_release_eligible
                )
                evaluation["evaluation_head_release_eligible_streak"] = float(
                    head_release_eligible_streak
                )
                evaluation["evaluation_q_head_released"] = float(q_head_released)
                evaluation["evaluation_no_improvement_count"] = float(
                    evaluations_without_improvement
                )
                evaluation["evaluation_unsafe_count"] = float(
                    consecutive_unsafe_evaluations
                )
                evaluation["evaluation_unsafe_survival"] = float(unsafe_survival)
                evaluation["evaluation_unsafe_mean_starvation"] = float(
                    unsafe_starvation
                )
                tracker.log_metrics(evaluation, step=episode)
                if (
                    (
                        safety_floor_survival_rate is not None
                        or safety_ceiling_mean_starvation is not None
                    )
                    and consecutive_unsafe_evaluations >= safety_patience
                ):
                    stopped_early = True
                    should_stop = True
                    stop_reason = "safety_floor"
                if (
                    not should_stop
                    and early_stopping_patience > 0
                    and evaluations_without_improvement >= early_stopping_patience
                ):
                    stopped_early = True
                    should_stop = True
                    stop_reason = "early_stopping"

            logger.info(
                "episódio=%d utilidade=%.3f moedas=%.3f trabalho=%.3f "
                "epsilon=%.3f iter/s=%.1f buffer=%d",
                episode,
                metrics["final_utility_mean"],
                metrics["final_coin_mean"],
                metrics["final_labor_mean"],
                metrics["epsilon"],
                metrics["iterations_per_second"],
                len(replay_buffer),
            )
            if should_stop:
                logger.info(
                    "treinamento interrompido no episódio=%d: %s; "
                    "%d avaliações sem melhora",
                    episode,
                    stop_reason,
                    evaluations_without_improvement,
                )
                break

        action_csv = save_action_group_csv(
            action_group_history,
            output_dir / "action_analysis" / "action_group_frequencies.csv",
            market_history=market_action_history,
        )
        action_heatmap = save_action_group_heatmap(
            action_group_history,
            output_dir / "action_analysis" / "action_group_heatmap.png",
        )
        tracker.log_artifact(action_csv, "action_analysis")
        tracker.log_artifact(action_heatmap, "action_analysis")

        policy_path = output_dir / "policy_final.pt"
        agent.save(
            policy_path,
            metadata={
                "worker_ids": environment.worker_ids,
                "scenario_name": config["environment"]["scenario_name"],
                "reward": "incremental_utility_with_starvation_and_reserve_shortfall",
                "config": dict(config),
            },
        )
        history_path = _write_history(history, output_dir / "training_metrics.csv")
        tracker.log_artifact(policy_path, "policy")
        if best_survival_policy_path.is_file():
            tracker.log_artifact(best_survival_policy_path, "policy")
        if best_mean_starvation_policy_path.is_file():
            tracker.log_artifact(best_mean_starvation_policy_path, "policy")
        if best_utility_policy_path.is_file():
            tracker.log_artifact(best_utility_policy_path, "policy")
        if best_safe_utility_policy_path.is_file():
            tracker.log_artifact(best_safe_utility_policy_path, "policy")
        if best_safe_trading_profit_policy_path.is_file():
            tracker.log_artifact(best_safe_trading_profit_policy_path, "policy")
        tracker.log_artifact(history_path, "metrics")

        final_evaluation_rows = []
        agent_class = (
            ConvSharedDQNAgent
            if config["model"].get("input_encoder", "flat") == "conv"
            else SharedDQNAgent
        )
        evaluation_policies = [("final", agent)]
        if best_survival_policy_path.is_file():
            evaluation_policies.append(
                (
                    "best_survival",
                    agent_class.load(best_survival_policy_path, device=str(agent.device)),
                )
            )
        if best_mean_starvation_policy_path.is_file():
            evaluation_policies.append(
                (
                    "best_mean_starvation",
                    agent_class.load(
                        best_mean_starvation_policy_path, device=str(agent.device)
                    ),
                )
            )
        if best_utility_policy_path.is_file():
            evaluation_policies.append(
                (
                    "best_utility",
                    agent_class.load(
                        best_utility_policy_path, device=str(agent.device)
                    ),
                )
            )
        if best_safe_utility_policy_path.is_file():
            evaluation_policies.append(
                (
                    "best_safe_utility",
                    agent_class.load(
                        best_safe_utility_policy_path, device=str(agent.device)
                    ),
                )
            )
        if best_safe_trading_profit_policy_path.is_file():
            evaluation_policies.append(
                (
                    "best_safe_trading_profit",
                    agent_class.load(
                        best_safe_trading_profit_policy_path,
                        device=str(agent.device),
                    ),
                )
            )
        for policy_name, evaluation_agent in evaluation_policies:
            final_evaluation = evaluate_policy(
                config["environment"],
                evaluation_agent,
                seeds=final_evaluation_seeds,
                environment_class=environment_class,
            )
            prefixed_metrics = {
                f"final_{policy_name}_{key[len('evaluation_'):]}": value
                for key, value in final_evaluation.items()
            }
            tracker.log_metrics(prefixed_metrics, step=completed_episode)
            final_evaluation_rows.append(
                {"policy": policy_name, **final_evaluation}
            )
        final_evaluation_path = _write_history(
            final_evaluation_rows,
            output_dir / f"final_evaluation_{len(final_evaluation_seeds)}_seeds.csv",
        )
        tracker.log_artifact(final_evaluation_path, "evaluation")
        tracker.set_tags(
            {
                "early_stopped": stopped_early,
                "completed_episode": completed_episode,
                "stop_reason": stop_reason,
            }
        )
        tracker.close()
        logger.info("Política exportada para %s", policy_path.resolve())
        return policy_path
    except Exception:
        tracker.close(status="FAILED")
        raise


def evaluate_policy(
    environment_config: Mapping[str, Any],
    agent: Any,
    seeds: Sequence[int],
    environment_class: type = SharedPolicyEnvironment,
) -> dict[str, float]:
    rewards = []
    utilities = []
    efficiencies = []
    starvation_steps = []
    fully_surviving_episodes = 0
    food_collected = []
    realized_trading_profits = []
    buy_prices = []
    sell_prices = []
    completed_sales = 0
    transaction_fee_rate = 0.0
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    for seed in seeds:
        environment = environment_class(environment_config, seed=int(seed))
        observations, masks = environment.reset()
        done = False
        episode_reward = 0.0
        while not done:
            actions = {
                worker_id: agent.select_action(
                    observations[worker_id], masks[worker_id], epsilon=0.0
                )
                for worker_id in environment.worker_ids
            }
            observations, masks, step_rewards, done, _ = environment.step(actions)
            episode_reward += mean(step_rewards.values())
        statistics = environment.worker_statistics()
        rewards.append(episode_reward)
        utilities.append(statistics["utility_mean"])
        efficiencies.append(statistics["coin_per_labor"])
        episode_starvation = [
            statistics[f"worker_{worker_id}_total_starvation_steps"]
            for worker_id in environment.worker_ids
        ]
        starvation_steps.extend(episode_starvation)
        fully_surviving_episodes += int(all(value == 0 for value in episode_starvation))
        food_collected.append(
            mean(
                statistics[f"worker_{worker_id}_food_collected"]
                for worker_id in environment.worker_ids
            )
        )
        market = getattr(environment, "market", None)
        if market is not None and hasattr(market, "realized_profit"):
            realized_trading_profits.extend(
                float(market.realized_profit[str(worker_id)])
                for worker_id in environment.worker_ids
            )
            transaction_fee_rate = float(
                getattr(market, "transaction_fee_rate", 0.0)
            )
            for events in market.trades:
                for event in events:
                    if event.get("side") == "buy":
                        buy_prices.append(float(event["price"]))
                    elif event.get("side") == "sell":
                        sell_prices.append(float(event["price"]))
                        completed_sales += 1
    np.random.set_state(numpy_state)
    random.setstate(python_state)
    result = {
        "evaluation_reward_mean": float(mean(rewards)),
        "evaluation_utility_mean": float(mean(utilities)),
        "evaluation_coin_per_labor": float(mean(efficiencies)),
        "evaluation_total_starvation_steps_mean": float(mean(starvation_steps)),
        "evaluation_max_starvation_steps": float(max(starvation_steps)),
        "evaluation_survival_rate": float(
            sum(value == 0 for value in starvation_steps) / len(starvation_steps)
        ),
        "evaluation_full_episode_survival_rate": float(
            fully_surviving_episodes / len(seeds)
        ),
        "evaluation_food_collected_mean": float(mean(food_collected)),
    }
    if realized_trading_profits:
        buy_price_mean = float(mean(buy_prices)) if buy_prices else 0.0
        sell_price_mean = float(mean(sell_prices)) if sell_prices else 0.0
        net_sale_edge = (
            sell_price_mean * (1.0 - transaction_fee_rate)
            - buy_price_mean * (1.0 + transaction_fee_rate)
            if buy_prices and sell_prices
            else -1.0
        )
        result.update(
            {
                "evaluation_realized_trading_profit_mean": float(
                    mean(realized_trading_profits)
                ),
                "evaluation_buy_price_mean": buy_price_mean,
                "evaluation_sell_price_mean": sell_price_mean,
                "evaluation_net_sale_edge": float(net_sale_edge),
                "evaluation_completed_sales_mean": float(
                    completed_sales / len(seeds)
                ),
            }
        )
    return result


def _episode_metrics(
    environment: SharedPolicyEnvironment,
    episode_rewards: Mapping[str, float],
    resource_samples: Sequence[float],
    world_resource_samples: Sequence[float],
    losses: Sequence[Mapping[str, float]],
    epsilon: float,
    replay_size: int,
    episode_steps: int,
    episode_seconds: float,
    global_step: int,
    total_training_seconds: float,
    device_metrics: Mapping[str, float],
) -> dict[str, float]:
    statistics = environment.worker_statistics()
    metrics = {
        "episode_reward_mean": float(mean(episode_rewards.values())),
        "final_utility_mean": statistics["utility_mean"],
        "final_coin_mean": statistics["coin_mean"],
        "final_coin_total": statistics["coin_total"],
        "final_labor_mean": statistics["labor_mean"],
        "final_coin_per_labor": statistics["coin_per_labor"],
        "resources_over_episode_mean": float(mean(resource_samples)),
        "world_resources_over_episode_mean": float(mean(world_resource_samples)),
        "final_wood_mean": statistics["wood_mean"],
        "final_stone_mean": statistics["stone_mean"],
        "epsilon": float(epsilon),
        "replay_size": float(replay_size),
        "episode_training_seconds": float(episode_seconds),
        "iterations_per_second": float(episode_steps / episode_seconds),
        "transitions_per_second": float(
            episode_steps * len(environment.worker_ids) / episode_seconds
        ),
        "cumulative_iterations_per_second": float(global_step / total_training_seconds),
        "optimizer_updates_per_second": float(len(losses) / episode_seconds),
        **device_metrics,
    }
    for key, value in statistics.items():
        if key.startswith("worker_"):
            metrics[f"final_{key}"] = value
    if losses:
        for key in losses[0]:
            metrics[f"training_{key}"] = float(mean(item[key] for item in losses))
    for key, value in environment.episode_metrics().items():
        metrics[f"environment_{key}"] = value
    return metrics


def _capture_frame(
    environment: SharedPolicyEnvironment, output_dir: Path, episode: int, timestep: int
) -> Path:
    return save_world_snapshot(
        environment.env,
        output_dir / "episode_frames" / f"episode_{episode:05d}_step_{timestep:05d}.png",
        title=f"Episódio {episode} — passo {timestep}",
    )


def _training_phase(episode: int, episodes: int) -> str:
    if episode == 0:
        return "inicio"
    if episode == episodes - 1:
        return "final"
    return "meio"


def _write_history(history: Sequence[Mapping[str, float]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in history for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    return path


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
    run_training(load_config(args.config), config_path=args.config)


if __name__ == "__main__":
    main()
