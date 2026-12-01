# AI Economist — agentes econômicos com restrições de sobrevivência

Este repositório reúne experimentos de aprendizado por reforço profundo inspirados
no [AI Economist](https://github.com/salesforce/ai-economist). O objetivo é treinar
agentes econômicos em um mundo espacial no qual sobreviver é prioritário e, somente
depois, aprender comportamentos de coleta, construção e negociação.

O projeto usa currículos progressivos e transferência de aprendizado. Cada etapa
parte de competências adquiridas anteriormente, amplia as observações ou o espaço
de ações e protege temporariamente os pesos já treinados. A implementação principal
usa uma DQN compartilhada, replay buffer, retornos de múltiplos passos, rede-alvo e
exploração epsilon-greedy. Nos currículos avançados, uma CNN comprime os mapas
espaciais antes da cabeça DQN.

## Visão geral

O fluxo experimental foi dividido nas seguintes etapas:

1. **Sobrevivência com dois agentes:** alimentação, fome, coleta e DQN compartilhada.
2. **Representação convolucional:** CNN para os mapas e espaço latente combinado
   com observações escalares.
3. **Construção:** madeira, pedra, moedas e construção de casas.
4. **Mercado de preço fixo:** compra e venda de recursos com preço fixo.
5. **Mercado variável para construtores:** compra de insumos quando construir é
   economicamente vantajoso.
6. **Mercado variável para especuladores:** tentativa de aprender compra barata e
   venda cara com um adaptador econômico protegido.
7. **Avaliação conjunta:** políticas congeladas de construtores e especuladores em
   100 seeds independentes.

O objetivo hierárquico é evitar fome, preservar uma reserva alimentar e, somente
então, maximizar utilidade econômica sem destruir as competências de sobrevivência.

## Requisitos

- Python 3.8 — exigido pela versão utilizada do AI Economist;
- [uv](https://docs.astral.sh/uv/);
- Git;
- GPU NVIDIA e uma distribuição CUDA do PyTorch são opcionais.

As principais dependências são AI Economist 1.7.1, PyTorch 1.10.2, MLflow 1.30.1
e PyYAML.

## Instalação

~~~bash
git clone https://github.com/Dustmaster99/ai-economist-usage.git
cd ai-economist-usage
uv sync --dev
uv run pytest
~~~

Para usar GPU, instale uma distribuição do PyTorch 1.10.2 compatível com a versão
de CUDA da máquina e altere <code>training.use_gpu</code> no YAML do ambiente.
Use <code>false</code> quando CUDA não estiver disponível.

## Configuração

Cada ambiente possui seu próprio <code>config.yaml</code>. Nele são definidos:

- tamanho do mundo, duração dos episódios e número de agentes;
- cobertura, regeneração e distribuição dos recursos;
- consumo alimentar e penalidades de fome e reserva insuficiente;
- arquitetura da CNN e da cabeça DQN;
- replay buffer, batch, retorno n-step e sincronização da rede-alvo;
- learning rate, epsilon e liberação gradual de camadas;
- seeds, early stopping e critérios de checkpoint;
- caminhos do MLflow, artefatos e checkpoint inicial.

Os YAMLs incluídos já apontam para checkpoints versionados quando uma etapa exige
transferência. Antes de uma run, revise principalmente
<code>load_checkpoint</code>, <code>checkpoint_path</code>,
<code>use_gpu</code>, <code>max_episodes</code> e as seeds.

## Executando os currículos

Execute os comandos na raiz do repositório.

### 1. DQN compartilhada com dois agentes

~~~bash
uv run python -m src.env.dqn_2agents.train
~~~

Treina dois trabalhadores com uma política e um replay buffer comum.
Consulte a [documentação do dqn-2agents](src/env/dqn_2agents/README.md).

### 2. Entrada convolucional

~~~bash
uv run python -m src.env.dqn_conv_input.train
~~~

Mantém o problema alimentar e usa uma CNN para codificar os mapas.
Consulte a [documentação da entrada convolucional](src/env/dqn_conv_input/README.md).

### 3. Comida, recursos e construção

~~~bash
uv run python -m src.env.dqn_food_build.train
~~~

Acrescenta madeira, pedra, moedas e a ação de construir.
Consulte a [documentação de construção](src/env/dqn_food_build/README.md).

### 4. Mercado de preço fixo

~~~bash
uv run python -m src.env.dqn_fixed_market.train
~~~

Introduz compra e venda unitárias com estoque central finito.
Consulte a [documentação do mercado fixo](src/env/dqn_fixed_market/README.md).

### 5. Construtor com preços variáveis

~~~bash
uv run python -m src.env.dqn_variable_builder_market.train
~~~

Treina compras de insumos para construção sob preços exógenos com reversão à média.
Consulte a
[documentação do construtor variável](src/env/dqn_variable_builder_market/README.md).

### 6. Especulador com preços variáveis

~~~bash
uv run python -m src.env.dqn_variable_speculator_market.train
~~~

Treina as ações econômicas por um adaptador sem alterar imediatamente o caminho
alimentar herdado. Consulte a
[documentação do especulador](src/env/dqn_variable_speculator_market/README.md).

### 7. Avaliação conjunta

~~~bash
uv run python -m src.env.mixed_policy_evaluation.evaluate
~~~

A configuração versionada executa oito agentes — quatro de cada tipo — em 100
seeds. Essa etapa não treina as redes: ela carrega políticas congeladas e gera
tabelas, séries temporais, frequências de ações, inventários finais, trajetórias e
imagens da seed de maior utilidade média. Consulte a
[documentação da avaliação conjunta](src/env/mixed_policy_evaluation/README.md).

## MLflow e artefatos

O backend padrão é o SQLite <code>src/experiments/mlflow.db</code>. Artefatos
locais são gravados em <code>src/experiments/mlflow-artifacts</code> e
<code>src/experiments/artifacts</code>.

Inicie a interface:

~~~bash
uv run mlflow ui --backend-store-uri sqlite:///src/experiments/mlflow.db --port 5000
~~~

Depois, acesse [http://localhost:5000](http://localhost:5000).

Resultados brutos, bancos, frames, métricas e checkpoints intermediários são
ignorados pelo Git. O repositório mantém somente READMEs de runs selecionadas e
os cinco checkpoints necessários para reproduzir os currículos e a avaliação.

## Checkpoints reproduzíveis

Os checkpoints versionados representam:

- política alimentar convolucional;
- política de sobrevivência com recursos e construção;
- política segura do construtor variável;
- política-base do currículo especulador;
- política especuladora usada na avaliação conjunta.

Eles ficam em <code>src/experiments/artifacts/&lt;run&gt;/</code>. Para iniciar
pesos aleatórios, defina <code>load_checkpoint: false</code>. Checkpoints de
arquiteturas diferentes não são necessariamente intercambiáveis; o carregador
valida mapas, escalares, ações e formas dos parâmetros.

## Exemplos oficiais convertidos para Python

~~~bash
uv run python main.py --list-examples
uv run python main.py --example economic_simulation_basic
uv run python main.py --example optimal_taxation_theory_and_simulation
~~~

Esses exemplos são independentes dos currículos DQN e podem abrir janelas do
Matplotlib durante a execução.

## Estrutura do repositório

~~~text
ai-economist-usage/
├── configs/                         # Configuração do exemplo-base
├── docs/                            # Arquitetura e organização do projeto
├── relatorio-latex/                 # Artigo, referências e figuras finais
├── src/
│   ├── env/
│   │   ├── dqn_2agents/             # Sobrevivência com DQN compartilhada
│   │   ├── dqn_conv_input/          # Encoder convolucional
│   │   ├── dqn_food_build/          # Recursos, moedas e construção
│   │   ├── dqn_fixed_market/        # Mercado de preços fixos
│   │   ├── dqn_variable_builder_market/
│   │   ├── dqn_variable_speculator_market/
│   │   └── mixed_policy_evaluation/ # Avaliação final
│   ├── experiments/                 # Tracking e artefatos do MLflow
│   ├── models/dqn/                  # Redes, agentes e replay buffer
│   ├── official_examples/           # Tutoriais do AI Economist
│   └── utils/                       # Renderização, logging e análise
├── tests/                           # Testes automatizados
├── main.py                          # Entrada dos exemplos oficiais
├── pyproject.toml                   # Dependências e ferramentas
└── uv.lock                          # Resolução das dependências
~~~

Cada ambiente possui README, YAML e módulos de cenário, ambiente e execução
específicos para a etapa.

## Qualidade e desenvolvimento

~~~bash
uv run pytest
uv run ruff check .
uv run ruff format .
~~~

O estado versionado contém 40 testes cobrindo agentes DQN, replay buffer,
alimentação, construção, mercados e avaliação conjunta.

## Relatório técnico

O artigo está em [relatorio-latex](relatorio-latex/README.md), junto com a
bibliografia e as figuras das arquiteturas e da avaliação final.

## Resultados resumidos

Na avaliação de 100 seeds, os construtores aprenderam a sobreviver, coletar,
comprar insumos e construir, alcançando 92,25% de sobrevivência. Os especuladores
atingiram 91,50%, mas convergiram para coleta e retenção de recursos em vez de
ciclos efetivos de compra barata e venda cara. Esse resultado motiva novos
currículos e a recalibração da recompensa econômica do especulador.

## Referências

- [Salesforce AI Economist](https://github.com/salesforce/ai-economist)
- [Relatório técnico deste projeto](relatorio-latex/main.tex)
