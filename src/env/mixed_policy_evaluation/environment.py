"""Ambiente comum que deixa o avaliador aplicar máscaras específicas por papel."""

from src.env.dqn_food_build.environment import ConvFoodBuildEnvironment
from src.env.dqn_variable_speculator_market.environment import (
    ConvVariableSpeculatorMarketEnvironment,
)


class MixedPolicyEvaluationEnvironment(ConvVariableSpeculatorMarketEnvironment):
    """Expõe Build e Trade; cada política recebe posteriormente seu subconjunto."""

    def _encode_workers(self, raw_observations):
        return ConvFoodBuildEnvironment._encode_workers(self, raw_observations)

