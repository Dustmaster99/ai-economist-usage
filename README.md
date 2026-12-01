# AI Economist

Estrutura base para experimentos e desenvolvimento de um projeto de AI Economist.

## Requisitos

- Python 3.8
- [uv](https://docs.astral.sh/uv/)

## Configuração

```bash
uv sync --dev
```

## Execução

```bash
uv run python main.py
```

Para usar outro arquivo de configuração:

```bash
uv run python main.py --config configs/default.yaml
```

## Exemplos oficiais

Listar os exemplos disponíveis:

```bash
uv run python main.py --list-examples
```

Executar a versão Python do tutorial básico oficial do AI Economist:

```bash
uv run python main.py --example economic_simulation_basic
```

Tutorial de teoria e simulação de tributação ótima:

```powershell
uv run python main.py --example optimal_taxation_theory_and_simulation
```

O exemplo básico executa dois episódios de 1000 passos. O exemplo de tributação
ótima constrói e inspeciona o ambiente, sem treinar políticas. Ambos abrem suas
visualizações em janelas Matplotlib; feche as janelas para encerrar o processo.

## Treinamento com DQN compartilhada

O exemplo `dqn-2agents`, em `src/env/dqn_2agents`, treina uma única DQN compartilhada
por dois trabalhadores. Os dois agentes negociam no mesmo mercado e armazenam suas
experiências em um replay buffer comum. A configuração do cenário, rede, exploração
e tracking está no `config.yaml` da própria pasta.

```powershell
uv run python -m src.env.dqn_2agents.train
```

Os experimentos MLflow e artefatos locais são gravados em `src/experiments`.
A flag `training.use_gpu` do YAML ativa a execução das operações da DQN em CUDA.

O currículo `dqn-fixed-market`, em `src/env/dqn_fixed_market`, parte de uma política
de sobrevivência e acrescenta compra e venda unitárias de madeira e pedra a preços
fixos, com estoque central finito e patrimônio marcado a mercado.

```powershell
uv run python -m src.env.dqn_fixed_market.train
```

O currículo `dqn-variable-builder-market`, em
`src/env/dqn_variable_builder_market`, introduz preços exógenos com reversão à
média. Ele oferece somente compras limitadas ao déficit de uma casa, usa custo
histórico na recompensa e não permite revenda, isolando o aprendizado de comprar
insumos quando vale a pena construir sem criar uma política especulativa.

```powershell
uv run python -m src.env.dqn_variable_builder_market.train
```

O currículo `dqn-variable-speculator-market`, em
`src/env/dqn_variable_speculator_market`, mantém a arquitetura e os índices das
ações do construtor, acrescenta vendas e treina compra barata/venda cara sem
coleta de insumos nem construção.

```powershell
uv run python -m src.env.dqn_variable_speculator_market.train
```

O avaliador `mixed-policy-evaluation`, em `src/env/mixed_policy_evaluation`,
executa checkpoints congelados de construtores e especuladores em uma população
com proporção configurável e compara os tipos em múltiplas seeds.

```powershell
uv run python -m src.env.mixed_policy_evaluation.evaluate
```

## Qualidade e testes

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Estrutura

```text
.
|-- configs/          # Configurações dos experimentos
|-- docs/             # Documentação técnica
|-- src/
|   |-- env/          # Ambientes e simulações
|   |-- models/       # Modelos e agentes
|   |-- official_examples/ # Tutoriais oficiais convertidos para Python
|   `-- utils/        # Funções compartilhadas
|-- tests/            # Testes automatizados
|-- main.py           # Ponto de entrada
|-- Makefile          # Atalhos de desenvolvimento
`-- pyproject.toml    # Metadados e dependências
```

Os diretórios `artifacts/`, `checkpoints/`, `logs/` e `mlruns/` são reservados para
saídas geradas localmente e não são versionados.
