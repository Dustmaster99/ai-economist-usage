# dqn-food-build

Este exemplo é a segunda etapa curricular do `dqn-conv-input`. Ele preserva o
objetivo de sobrevivência e acrescenta madeira, pedra, casas, moedas e a ação
`Build`, ainda sem mercado.

![Arquitetura da DQN convolucional com comida, recursos e construção](assets/conv-dqn-food-build-architecture.png)

## Construção configurável

O componente `ConfigurableBuild` consome recursos e paga moedas:

```yaml
- name: ConfigurableBuild
  config:
    wood_cost: 2
    stone_cost: 2
    payment: 10
```

Uma construção válida executa:

```math
wood\leftarrow wood-x,
\qquad
stone\leftarrow stone-y,
\qquad
coin\leftarrow coin+z,
```

onde $x$, $y$ e $z$ são os três valores do YAML. A casa é colocada na célula atual,
que precisa estar livre, e a ação é mascarada quando faltam recursos.

## Função objetivo

A utilidade combina a política alimentar anterior com uma parcela positiva linear
de moedas:

```math
J_t=
\omega_c c_t
-P H_t
-\lambda\sum_{j=1}^{t}w(\tau_j)d_j.
```

| Símbolo | Significado |
|---|---|
| $c_t$ | moedas acumuladas pelo agente |
| $\omega_c$ | `coin_utility_weight` |
| $P H_t$ | custo acumulado dos passos de fome |
| $\lambda w(\tau_t)d_t$ | custo preventivo da reserva alimentar |

Com os valores iniciais, uma casa paga 10 moedas e adiciona $0{,}2\times10=2$ à
função objetivo. A recompensa continua marginal: $r_t=J_t-J_{t-1}$.

## Observação

Cada observação possui dois caminhos. Os mapas preservam relações espaciais e são
processados pela CNN. Os escalares descrevem o estado econômico e alimentar do
agente e são concatenados diretamente ao vetor latente, sem passar pela CNN.

### Mapas espaciais

Cada mapa é uma matriz $20\times20$. Portanto, um canal contém 400 valores, mas
continua representando uma única categoria espacial. Os seis primeiros canais
permanecem nas mesmas posições do experimento alimentar para viabilizar a
transferência de pesos.

| Canal | Mapa | Significado | Por que é útil |
|---:|---|---|---|
| 1 | `food` | Quantidade de comida disponível em cada célula. | Permite localizar alimento que pode ser coletado imediatamente. |
| 2 | `food_sources` | Capacidade ou intensidade das fontes regenerativas de comida. | Ajuda a distinguir um alimento isolado de uma região que continuará produzindo. |
| 3 | `self_position` | Mapa binário com 1 apenas na posição do próprio agente. | Dá uma referência espacial para interpretar todos os recursos do mundo. |
| 4 | `other_agents` | Posições dos demais agentes. | Permite perceber concorrência, bloqueios e recursos próximos de outro trabalhador. |
| 5 | `relative_row` | Para cada célula, indica se ela está acima, na mesma linha ou abaixo do agente. | Facilita aprender a direção vertical de um alvo sem deduzi-la apenas de dois mapas esparsos. |
| 6 | `relative_column` | Para cada célula, indica se ela está à esquerda, na mesma coluna ou à direita do agente. | Facilita aprender a direção horizontal de comida ou materiais. |
| 7 | `wood` | Quantidade de madeira coletável em cada célula. | Permite planejar o deslocamento até um dos insumos de construção. |
| 8 | `wood_sources` | Intensidade das fontes regenerativas de madeira. | Indica regiões com oferta recorrente de madeira. |
| 9 | `stone` | Quantidade de pedra coletável em cada célula. | Permite localizar o segundo insumo exigido por `Build`. |
| 10 | `stone_sources` | Intensidade das fontes regenerativas de pedra. | Indica regiões com oferta recorrente de pedra. |
| 11 | `houses` | Células que já contêm casas. | Evita tentar construir em células ocupadas e informa a distribuição das construções. |

Os canais de recursos podem conter várias células ativas simultaneamente. Por
exemplo, o mapa `wood` não armazena apenas a quantidade total de madeira: cada um
dos seus 400 valores corresponde à quantidade existente em uma posição específica.

### Features escalares

Os seis primeiros escalares mantêm a interpretação do modelo alimentar. Os quatro
últimos foram acrescentados para representar o novo objetivo econômico.

| Posição | Feature | Definição | Interpretação para a política |
|---:|---|---|---|
| 1 | `food_inventory_ratio` | Comida disponível dividida pela quantidade consumida em cada evento. | Quantos ciclos de consumo o estoque atual aproximadamente cobre. |
| 2 | `is_starving` | 1 quando o agente está sem comida; 0 caso contrário. | Sinal explícito de que a restrição principal de sobrevivência foi violada. |
| 3 | `reserve_shortfall_ratio` | Déficit de comida em relação à reserva necessária, normalizado. | Mede a gravidade da falta preventiva, mesmo antes de o estoque chegar a zero. |
| 4 | `reserve_urgency` | Intensidade da penalidade preventiva conforme o próximo consumo se aproxima. | Diferencia um mesmo déficit distante de um déficit que precisa ser corrigido imediatamente. |
| 5 | `steps_until_consumption_ratio` | Passos restantes até o próximo consumo, normalizados pelo intervalo. | Permite sincronizar coleta e deslocamento com o relógio alimentar. |
| 6 | `episode_progress` | Fração do episódio já concluída. | Ajuda a distinguir estratégias adequadas ao início, meio e final do episódio. |
| 7 | `coin_ratio` | Total de moedas dividido pelo pagamento configurado de uma construção. | Expressa a riqueza em unidades aproximadamente equivalentes a casas construídas. |
| 8 | `wood_build_ratio` | Madeira no inventário dividida pelo custo de madeira de `Build`. | Valor 1 significa madeira suficiente para uma construção; valores maiores indicam reserva adicional. |
| 9 | `stone_build_ratio` | Pedra no inventário dividida pelo custo de pedra de `Build`. | Valor 1 significa pedra suficiente para uma construção. |
| 10 | `can_build` | 1 quando há madeira e pedra suficientes; 0 caso contrário. | Fornece um indicador direto de viabilidade material da ação `Build`. |

Assim, o encoder convolucional transforma os 11 mapas em um vetor latente de 128
valores. Esse vetor é concatenado às 10 features escalares:

```math
128+10=138.
```

Os 138 valores alimentam a cabeça DQN totalmente conectada. A observação original,
antes da compressão convolucional, possui:

```math
11\times20\times20+10=4.410\text{ valores}.
```

## Transferência parcial segura

O checkpoint de origem possui 6 canais, 6 escalares e 5 ações. A nova rede possui
11 canais, 10 escalares e 6 ações. Com `allow_partial_transfer: true`:

- filtros dos seis canais antigos são copiados;
- pesos dos cinco canais novos começam em zero;
- camadas convolucionais posteriores e projeção latente são copiadas integralmente;
- conexões dos seis escalares antigos são copiadas;
- conexões dos quatro escalares novos começam em zero;
- Q-values de `NO-OP` e dos movimentos são copiados;
- a saída de `Build` começa conservadora e é aprendida na nova run.

A ordem `Gather` antes de `ConfigurableBuild` no YAML preserva os índices antigos:

```text
0 NO-OP | 1–4 movimentos | 5 Build
```

## Configuração atual: fase 2A econômica

O YAML está preparado para continuar a partir de `policy_best_survival.pt` da run
`dqn-food-build-finetune-20261129-052932`. Esse checkpoint alcançou 91,5% de
sobrevivência nas 200 seeds finais da fase 1. Como origem e destino possuem a mesma
arquitetura, o carregamento é completo e `allow_partial_transfer` permanece
desativado.

| Parâmetro | Valor | Intenção |
|---|---:|---|
| checkpoint inicial | `policy_best_survival.pt` da fase 1 | preservar a melhor política alimentar encontrada |
| peso das moedas | `0.10` | aumentar moderadamente o incentivo econômico |
| episódios máximos | 3.000 | permitir ajustes locais com interrupção antecipada |
| learning rate | `2e-6` | evitar alterações bruscas na política transferida |
| exploração | 1% → 0,2% | procurar pequenas variações próximas da política conhecida |
| CNN congelada | 50 episódios | estabilizar primeiro a nova cabeça econômica |
| seeds periódicas | 100 | reduzir seleção excessiva sobre poucos mundos |
| seeds finais | 200 | medir generalização com maior confiança |
| paciência | 20 avaliações | parar após 1.000 episódios sem melhora econômica segura |

Nos episódios 0 a 49, os pesos do encoder convolucional online não recebem
gradientes. A cabeça DQN continua sendo treinada normalmente. No início do episódio
50, o encoder é liberado automaticamente e passa a receber atualizações com o mesmo
learning rate conservador. A métrica `encoder_frozen` registra 1 durante o
congelamento e 0 depois da liberação.

### Restrições econômicas de segurança

Na fase 2A, `policy_best_safe_utility.pt` somente é elegível quando as duas condições
são satisfeitas na mesma avaliação:

```math
\text{survival rate}\geq0{,}90
\qquad\text{e}\qquad
\text{full episode survival rate}\geq0{,}80.
```

O *early stopping* agora acompanha a utilidade segura. Ele reinicia quando esse
checkpoint melhora ou quando a sobrevivência melhora dentro da região segura. Uma
melhora econômica que viole qualquer uma das restrições não prolonga o treinamento.

Há ainda uma parada emergencial: se a sobrevivência permanecer abaixo de 85% por
cinco avaliações consecutivas, a run é encerrada e os melhores checkpoints
anteriores permanecem preservados.

## Checkpoints selecionados

Durante as avaliações periódicas são mantidos até quatro checkpoints:

| Arquivo | Critério principal |
|---|---|
| `policy_best_survival.pt` | maior taxa de sobrevivência; a utilidade desempata após os critérios de fome |
| `policy_best_mean_starvation.pt` | menor média de passos com fome |
| `policy_best_utility.pt` | maior utilidade média nas seeds fixas de avaliação |
| `policy_best_safe_utility.pt` | maior utilidade entre políticas com sobrevivência ≥ 90% e sobrevivência conjunta ≥ 80% |

No checkpoint de utilidade, sobrevivência e fome são critérios de desempate. Ele é
útil para comparar a política economicamente mais produtiva com as políticas que
priorizam segurança alimentar. O *early stopping* continua dependendo apenas da
melhora dos dois critérios de sobrevivência, evitando prolongar o treinamento por
ganhos econômicos que não reduzam a fome.

O checkpoint seguro somente é criado depois que alguma avaliação satisfaz as duas
restrições. A ausência do arquivo indica que a região segura não foi alcançada; o
treinamento não substitui esse resultado por uma política abaixo dos limites.

## Execução

```powershell
.venv\Scripts\python.exe -m src.env.dqn_food_build.train `
  --config src/env/dqn_food_build/config.yaml
```
