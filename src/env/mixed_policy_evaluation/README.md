# mixed-policy-evaluation

Este ambiente **não treina redes**. Ele carrega dois checkpoints congelados —
construtor e especulador —, cria uma população mista e compara seu comportamento
em vários mundos inicializados com seeds diferentes.

## População

O YAML controla diretamente a quantidade total e a composição:

```yaml
environment:
  n_agents: 8

population:
  builder_fraction: 0.50
```

Nesse exemplo, cada cenário possui quatro construtores e quatro especuladores. A
quantidade é arredondada para o inteiro mais próximo; por isso o avaliador registra
tanto a proporção configurada quanto a proporção efetivamente utilizada.

Os papéis são embaralhados entre os identificadores a cada seed, mas as quantidades
permanecem constantes.

## Checkpoints

As duas políticas usam checkpoints aprovados e permanecem congeladas:

```yaml
policies:
  builder:
    checkpoint_path: src/experiments/artifacts/dqn-variable-builder-market-20261130-003910/policy_best_safe_utility.pt
  speculator:
    checkpoint_path: src/experiments/artifacts/dqn-variable-speculator-market-20261130-194230/policy_best_safe_trading_profit.pt
```

O checkpoint especulativo inclui o adaptador econômico exclusivo. O carregador
reconstrói essa arquitetura a partir dos metadados salvos no próprio arquivo. Os
dois checkpoints usam 11 mapas, 28 escalares e 10 ações.

A malha permanece em `20×20` porque a projeção linear do encoder convolucional
foi treinada para essa dimensão. Aumentar a grade exigiria uma nova arquitetura
com pooling adaptativo ou novo treinamento. Para 8 agentes, a cobertura inicial
de comida sobe de 15% para 20%; madeira e pedra permanecem em 10%, pois somente
os quatro builders dependem desses recursos espaciais.

## Políticas no mesmo mundo

Todos observam o mesmo mapa, preços e estoque central:

- o mundo preserva madeira e pedra para que construtores possam coletar e construir;
- `Gather` usa as mesmas quatro ações e a mesma máscara de movimento do currículo
  especulativo, mas aqui habilita `Food`, `Wood` e `Stone`; portanto,
  qualquer agente coleta automaticamente esses recursos ao entrar na célula;
- construtores podem comprar e vender somente unidades coletadas acima da reserva
  de uma casa; unidades compradas continuam impedidas de revenda pela máscara;
- especuladores podem mover, comprar e vender, mas recebem `Build` mascarada;
- `epsilon=0`: não existe exploração durante o teste;
- pesos, otimizadores e replay buffers nunca são atualizados.

O estoque central começa com 100 unidades de madeira e 100 de pedra, usando
`stock_observation_scale: 100`. Assim, o valor normalizado inicial continua sendo
1 e cada negociação produz a mesma variação relativa observada nos treinamentos.
Esse estoque ainda é suficiente para oito agentes, mas torna mudanças de liquidez
mais perceptíveis que um estoque de 500 unidades.

O mundo é comum, mas cada política conserva a função econômica para a qual foi
treinada. Ambos usam riqueza por custo histórico; no especulador, somente vendas
reconhecem o resultado das variações de preço. Os pesos ficam explícitos em
`evaluation`, e uma alta sem liquidação não concede utilidade não realizada.

## Seeds

```yaml
evaluation:
  seeds: [61001, 61002, 61003]
```

Cada seed reinicializa posições, comida e trajetória de preços. A configuração
final utiliza 100 seeds (`61001` a `61100`), correspondendo a 800
agente-episódios: 400 de builders e 400 de especuladores.

## Métricas de composição

O MLflow e `population_composition.csv` registram:

- `population_total_agents`;
- `population_builder_count`;
- `population_speculator_count`;
- `population_builder_fraction_configured`;
- `population_builder_fraction_effective`;
- `population_speculator_fraction_effective`;
- `evaluation_seed_count`.

## Métricas comparadas

São calculadas por agente, seed, tipo e população total:

- utilidade acumulada;
- taxa de sobrevivência;
- passos em fome;
- alimento coletado durante o episódio;
- moedas e patrimônio marcado a mercado;
- comida, madeira e pedra;
- ações de construção, compra e venda;
- lucro realizado em trading;
- taxas de transação.

Também é registrada a evolução temporal média, por tipo, de utilidade, moedas,
patrimônio, inventários e fração em fome.

## Artefatos

Cada execução produz:

| Arquivo | Conteúdo |
|---|---|
| `population_composition.csv` | quantidade e proporção dos tipos |
| `agent_seed_metrics.csv` | uma linha por agente e seed |
| `summary_by_role.csv` | média e desvio-padrão por tipo e total |
| `summary_by_seed_and_role.csv` | desempenho de cada grupo em cada seed |
| `mean_timeseries_by_role.csv` | evolução média por step |
| `policy_comparison.png` | utilidade, patrimônio, moedas e fome |
| `economic_comparison_by_seed.png` | lucro, lucro por venda, moedas e sobrevivência por seed |
| `mean_utility_by_group.png` | utilidade média de builders e especuladores ao longo dos steps |
| `mean_food_collected_by_group.png` | alimento coletado médio por grupo |
| `mean_coin_by_group.png` | quantidade média de moedas ao longo do episódio |
| `utility_components_by_group.png` | componentes financeira e de sobrevivência da utilidade |
| `mean_action_frequency_by_group.png` | frequência de NO-OP, coleta, Build, compra e venda |
| `final_resource_inventory_by_group.png` | comida, madeira e pedra médias restantes ao final, comparadas entre os grupos |
| `mean_starvation_by_seed.png` | steps médios em fome para cada seed e grupo |
| `survival_rate_by_seed.png` | proporção de agentes sem fome em cada seed |
| `best_utility_seed_timeline.png` | quatro instantes da seed de maior utilidade média, com papéis coloridos |
| `best_utility_seed_agent_trajectories.png` | trajetória do agente de maior utilidade de cada tipo sobre os recursos iniciais congelados, acrescentando somente suas casas ao final |
| `best_utility_seed_agent_action_frequency.png` | frequência detalhada das dez ações dos agentes destacados na melhor seed |
| `best_utility_seed_agent_action_frequency.csv` | contagens e frequências usadas no gráfico por agente e ação |
| `evaluation_parameters.csv` | parâmetros completos usados na avaliação final |
| `evaluation_parameters.png` | tabela visual dos parâmetros da avaliação final |

## Execução

Depois de preencher os dois checkpoints:

```powershell
.venv\Scripts\python.exe -m src.env.mixed_policy_evaluation.evaluate --config src/env/mixed_policy_evaluation/config.yaml
```

