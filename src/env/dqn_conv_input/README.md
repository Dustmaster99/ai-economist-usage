# dqn-conv-input

O exemplo `dqn-conv-input` treina uma DQN compartilhada por dois agentes em um problema mínimo de sobrevivência. O mundo possui apenas comida: não há madeira, pedra, construção ou mercado. Cada agente escolhe entre `NO-OP` e quatro movimentos e aprende a coletar comida antes dos eventos periódicos de consumo.

A principal diferença em relação ao `dqn-2agents` é o tratamento da observação espacial. Os mapas não são entregues diretamente a uma camada totalmente conectada. Um encoder convolucional preserva a topologia do tabuleiro e os comprime em um vetor latente antes do cálculo dos Q-values.

## Visão geral da arquitetura

![Arquitetura da DQN convolucional compartilhada](assets/conv-dqn-architecture.png)

```text
6 mapas de 20 × 20 → encoder convolucional → latente de 128 valores
6 escalares ────────────────────────────────┘
→ concatenação com 134 valores → 256 → 256 → 5 Q-values
```

Os dois agentes usam os mesmos pesos e alimentam um único replay buffer. A rede-alvo possui a mesma arquitetura da rede online, mas permanece congelada entre sincronizações.

## Cenário simplificado

| Elemento | Presença no problema |
|---|---|
| Comida coletável e fontes de regeneração | sim |
| Madeira, pedra, construção e mercado | não |
| Utilidade de moedas e custo econômico do trabalho | não |

O framework ainda mantém entidades técnicas como `Coin` e `Labor`, pois o componente `Gather` depende delas. Neste experimento, a moeda permanece zerada, os custos de movimento e coleta são zero e essas variáveis não participam da observação ou da recompensa.

## Espaço de ações

A política produz cinco Q-values: `NO-OP`, esquerda, direita, cima e baixo. A máscara do ambiente invalida movimentos que atravessariam as bordas ou células ocupadas. Antes do `argmax`:

```math
\widetilde Q(s,a)=
\begin{cases}
Q(s,a), & a\text{ válida},\\
-\infty, & a\text{ inválida}.
\end{cases}
```

## Estado de entrada

| Bloco | Forma | Valores |
|---|---:|---:|
| mapas espaciais | $6\times20\times20$ | 2.400 |
| estado vetorial | 6 escalares | 6 |
| **observação armazenada** |  | **2.406** |

Os números são contíguos no replay buffer. Dentro da rede, os primeiros 2.400 são reconstruídos como `[6, 20, 20]`; a CNN não os interpreta como características independentes e sem posição.

## Convenções, variáveis e símbolos

As tabelas abaixo apresentam os símbolos antes de seu uso nas fórmulas. Um índice
$t$ indica o passo atual do ambiente. Quando não houver esse índice, a variável
descreve uma dimensão, um parâmetro fixo ou uma configuração do treinamento.

### Mundo, mapas e coordenadas

| Símbolo ou nome | Tipo | Significado |
|---|---:|---|
| $H$ | inteiro | altura do tabuleiro em células |
| $W$ | inteiro | largura do tabuleiro em células |
| $r$ | inteiro | linha da célula que está sendo representada |
| $c$ | inteiro | coluna da célula que está sendo representada |
| $r_a$ | inteiro | linha ocupada pelo agente observado |
| $c_a$ | inteiro | coluna ocupada pelo agente observado |
| $R_{r,c}$ | escalar | valor de `relative_row` na célula $(r,c)$ |
| $C_{r,c}$ | escalar | valor de `relative_column` na célula $(r,c)$ |
| $M_t$ | tensor | conjunto dos seis mapas espaciais no passo $t$ |
| `food` | matriz | quantidade de comida disponível em cada célula |
| `food_sources` | matriz | células que podem regenerar comida |
| `self_position` | matriz binária | posição do próprio agente |
| `other_agents` | matriz binária | posições dos outros agentes |

Para a configuração padrão, $H=W=20$, $0\le r,r_a<20$ e
$0\le c,c_a<20$.

### Estado alimentar e função objetivo

| Símbolo ou nome | Tipo | Significado |
|---|---:|---|
| $f_t$ | escalar | comida disponível no inventário no passo $t$ |
| $I$ | inteiro | intervalo, em passos, entre eventos de consumo |
| $q$ | escalar | quantidade retirada do inventário em cada consumo |
| $\tau_t$ | inteiro | quantidade de passos restante até o próximo consumo |
| $h$ | inteiro | horizonte em que o alerta preventivo fica ativo |
| $d_t$ | escalar | déficit entre o estoque atual e o próximo consumo |
| $w(\tau_t)$ | escalar em $[0,1]$ | urgência preventiva no passo $t$ |
| $P$ | escalar | penalidade aplicada em cada passo de fome |
| $\lambda$ | escalar | peso da penalidade preventiva de reserva |
| $H_t$ | inteiro | total acumulado de passos de fome até $t$ |
| $J_t$ | escalar | valor acumulado da função objetivo no estado atual |
| $r_t$ | escalar | recompensa marginal produzida pelo ambiente |
| $s$ | escalar positivo | fator `reward_scale` aplicado antes do treinamento |

O símbolo $H$ sem índice representa a **altura do mapa**. Já $H_t$, com índice de
tempo, representa o **total de passos de fome**. Essa distinção é mantida nas
fórmulas seguintes.

### Representação neural

| Símbolo ou nome | Forma | Significado |
|---|---:|---|
| $M_t$ | $6\times H\times W$ | tensor espacial recebido pelo encoder |
| $v_t$ | $6$ | vetor com as seis features escalares |
| $z_t$ | $128$ | representação latente produzida pela CNN |
| $h_t$ | $134$ | concatenação $[z_t;v_t]$ entregue à cabeça DQN |
| $Q_\theta(s,a)$ | escalar | valor previsto para executar $a$ no estado $s$ |
| $\theta$ | vetor de parâmetros | pesos treináveis da rede online |
| $\bar\theta$ | vetor de parâmetros | cópia congelada dos pesos da rede-alvo |
| $\widehat q_t$ | escalar | Q-value previsto para a ação realmente executada |
| $y_t$ | escalar | target usado para treinar a previsão |
| $\delta_t$ | escalar | erro TD, calculado por $y_t-\widehat q_t$ |

Neste documento, $h_t$ minúsculo representa a entrada da cabeça DQN e não deve ser
confundido com $h$, o horizonte preventivo da alimentação.

### Transição e treinamento

| Símbolo ou nome | Significado |
|---|---|
| $s_t$ | estado completo observado no passo $t$ |
| $a_t$ | ação escolhida no passo $t$ |
| $s_{t+1}$ | estado observado depois da execução da ação |
| $d_t^{\mathrm{terminal}}$ | indicador que vale 1 quando o episódio terminou |
| $m_{t+1}$ | máscara de ações válidas no próximo estado |
| $n$ | quantidade máxima de passos agregada pelo retorno n-step |
| $R_t^{(n)}$ | retorno descontado acumulado durante até $n$ passos |
| $\gamma$ | fator de desconto das recompensas futuras |
| $\varepsilon$ | probabilidade de selecionar uma ação exploratória |
| $B$ | quantidade de transições amostrada em um minibatch |

Para evitar ambiguidade, o indicador terminal será escrito como
$d_t^{\mathrm{terminal}}$. A letra $d_t$ sem sobrescrito permanece reservada ao
déficit alimentar.

### Os seis mapas espaciais

| Canal | Intervalo | Significado |
|---|---:|---|
| `food` | $[0,1]$ | comida disponível para coleta agora |
| `food_sources` | $[0,1]$ | células capazes de regenerar comida |
| `self_position` | $\{0,1\}$ | posição do agente observado |
| `other_agents` | $\{0,1\}$ | posições dos demais agentes |
| `relative_row` | aproximadamente $[-1,1]$ | deslocamento vertical relativo |
| `relative_column` | aproximadamente $[-1,1]$ | deslocamento horizontal relativo |

Se existirem várias unidades de comida, várias células do canal `food` estarão ativas. `food` e `food_sources` são separados porque uma fonte recém-coletada pode ter `food = 0` e `food_sources = 1`: está vazia agora, mas pode regenerar.

`self_position` é *one-hot*. `other_agents` permite reconhecer competição, bloqueios e caminhos alternativos.

## Mapas `relative_row` e `relative_column`

Esses canais acrescentam um sistema de coordenadas relativo ao agente. Eles não indicam onde está um objeto específico: cada célula informa seu deslocamento em relação ao observador.

Para um tabuleiro de altura $H$, largura $W$ e agente em $(r_a,c_a)$:

```math
R_{r,c}=\frac{r-r_a}{H-1},
\qquad
C_{r,c}=\frac{c-c_a}{W-1}.
```

Logo:

- `relative_row = 0` na linha do agente, negativo acima e positivo abaixo;
- `relative_column = 0` na coluna do agente, negativo à esquerda e positivo à direita.

Os limites exatos dependem da posição. Em 20 × 20:

```math
R_{r,c}\in\left[-\frac{r_a}{19},\frac{19-r_a}{19}\right],
\qquad
C_{r,c}\in\left[-\frac{c_a}{19},\frac{19-c_a}{19}\right].
```

A imagem usa $-1$, $0$ e $+1$ conceitualmente; o ponto do agente é sempre zero, mas os extremos reais variam com sua posição.

### Exemplo 5 × 5

Com o agente em $(2,1)$, o denominador é 4:

```text
relative_row
-0,50  -0,50  -0,50  -0,50  -0,50
-0,25  -0,25  -0,25  -0,25  -0,25
 0,00   0,00   0,00   0,00   0,00  ← linha do agente
 0,25   0,25   0,25   0,25   0,25
 0,50   0,50   0,50   0,50   0,50

relative_column
-0,25   0,00   0,25   0,50   0,75
-0,25   0,00   0,25   0,50   0,75
-0,25   0,00   0,25   0,50   0,75  ← coluna do agente = 0
-0,25   0,00   0,25   0,50   0,75
-0,25   0,00   0,25   0,50   0,75
```

Para uma comida em $(0,4)$, a célula combina:

```text
food = 1, relative_row = -0,50, relative_column = +0,75
```

Portanto, ela está acima e à direita. Para comida em $(3,0)$:

```text
food = 1, relative_row = +0,25, relative_column = -0,25
```

Ela está abaixo, à esquerda e mais próxima nas duas dimensões.

### Por que eles ajudam

Uma CNN reconhece padrões locais, mas não recebe automaticamente a relação entre o agente e cada recurso distante. Sem esses canais, teria de combinar repetidamente `food` e `self_position` para inferir direção e distância.

Os mapas relativos fornecem:

1. **direção assinada:** acima/abaixo e esquerda/direita;
2. **distância aproximada:** o módulo cresce com o afastamento;
3. **generalização:** “comida à direita” tem descrição semelhante em diferentes regiões;
4. **planejamento:** alimento, direção e ação podem ser associados diretamente;
5. **informação de borda:** os intervalos assimétricos indicam o espaço disponível;
6. **interação:** com `other_agents`, representam se outro agente ocupa o caminho.

Eles são semelhantes a canais *CoordConv*, mas centrados semanticamente no agente. Não calculam a comida mais próxima, o menor caminho nem a ação correta; essas relações ainda precisam ser aprendidas.

## Estado vetorial

| Variável | Definição |
|---|---|
| `food_inventory_ratio` | estoque dividido pela quantidade de um consumo |
| `is_starving` | 1 com estoque zero; 0 caso contrário |
| `reserve_shortfall_ratio` | déficit dividido pelo consumo |
| `reserve_urgency` | peso preventivo atual entre 0 e 1 |
| `steps_until_consumption_ratio` | passos restantes divididos pelo intervalo |
| `episode_progress` | passo atual dividido pela duração |

Os mapas respondem principalmente **onde**; o vetor responde **quanto** estoque existe e **quando** ocorrerá o próximo evento.

## Encoder convolucional

```text
[batch, 6, 20, 20]
→ Conv2d(6, 16, kernel=3, stride=1, padding=1) + ReLU
→ [batch, 16, 20, 20]
→ Conv2d(16, 32, kernel=3, stride=2, padding=1) + ReLU
→ [batch, 32, 10, 10]
→ flatten de 3.200 valores
→ Linear(3.200, 128) + ReLU
→ [batch, 128]
```

A primeira camada aprende padrões locais. A segunda os combina e reduz a resolução. A projeção gera uma única representação latente de 128 valores.

```yaml
model:
  input_encoder: conv
  conv_encoder:
    channels: [16, 32]
    kernels: [3, 3]
    strides: [1, 2]
    paddings: [1, 1]
    latent_dim: 128
  hidden_dims: [256, 256]
```

As quatro listas convolucionais devem ter o mesmo tamanho; cada posição descreve uma camada.

### Inicialização aleatória ou por checkpoint

O bloco `model.initialization` controla a origem dos pesos:

```yaml
model:
  initialization:
    load_checkpoint: true
    checkpoint_path: src/experiments/artifacts/<run>/policy_best_survival.pt
```

| Campo | Significado |
|---|---|
| `load_checkpoint: false` | inicializa online e target com pesos aleatórios |
| `load_checkpoint: true` | carrega os pesos da rede online do arquivo indicado |
| `checkpoint_path` | caminho do checkpoint `.pt` usado como ponto inicial |

Quando o checkpoint é usado, a rede-alvo recebe imediatamente uma cópia desses
pesos. O replay buffer, o contador de atualizações e o estado interno do Adam
começam vazios. Portanto, trata-se de **fine-tuning dos pesos**, e não da retomada
exata do processo anterior.

Antes de carregar, a implementação valida `observation_dim`, `action_dim` e todas
as formas dos parâmetros. Um checkpoint incompatível com o encoder ou com a cabeça
DQN encerra a execução com uma mensagem explícita.

O MLflow registra `initialization_mode`, `initialization_checkpoint` e uma cópia do
arquivo de origem nos artefatos da nova run.

Antes do primeiro episódio de fine-tuning, a política carregada é avaliada no banco
periódico de seeds e salva como baseline dos dois checkpoints. Uma política nova só
a substitui quando melhora a respectiva hierarquia. Assim, se os gradientes iniciais
degradarem o comportamento, a run ainda preserva os pesos de origem como melhor
candidato, com `selected_at_episode: -1`.

Para uma busca fina ao redor de uma política já boa, é apropriado combinar o
checkpoint com taxa de aprendizado e exploração menores. A configuração fornecida
com este exemplo parte do melhor checkpoint de sobrevivência da run
`conv-dqn-food-20261127-124624`.

## Cabeça DQN

O latente $z_t\in\mathbb R^{128}$ é concatenado ao vetor $v_t\in\mathbb R^6$:

```math
h_t=[z_t;v_t]\in\mathbb R^{134}.
```

```text
134 → Linear(134, 256) → ReLU
    → Linear(256, 256) → ReLU
    → Linear(256, 5) → 5 Q-values
```

```math
\boxed{(6\times20\times20)\xrightarrow{CNN}128;quad128+6\rightarrow256\rightarrow256\rightarrow5}
```

A rede online possui aproximadamente 516.885 parâmetros treináveis. A rede-alvo replica a topologia, mas não recebe gradientes.

## Comida e planejamento preventivo

Com estoque $f_t$, intervalo $I$ e consumo $q$:

```math
f_t\leftarrow\max(0,f_t-q)
```

nos eventos de consumo. A fome produz custo recorrente:

```math
r_t^{\mathrm{fome}}=
\begin{cases}-P,&f_t=0,\\0,&f_t>0.\end{cases}
```

O déficit e a urgência preventiva são:

```math
d_t=\max(0,q-f_t),
\qquad
w(\tau_t)=\max\left(0,1-\frac{\tau_t}{h}\right).
```

O custo preventivo é $-\lambda w(\tau_t)d_t$. Assim, estoque insuficiente torna-se progressivamente pior quando o consumo se aproxima. Não há bônus por acumular além do necessário.

## Função objetivo e recompensa

```math
\boxed{J_t=-P H_t-\lambda\sum_{j=1}^{t}w(\tau_j)d_j}
```

O ambiente entrega a variação:

```math
r_t=J_t-J_{t-1},
\qquad
r_t^{\mathrm{DQN}}=s\,r_t.
```

`training.reward_scale` controla $s$: ele altera magnitudes, mas não a ordem das trajetórias preferidas.

### Exemplo numérico entre iterações

Considere, apenas para tornar o cálculo concreto, os valores usados na configuração
atual:

| Parâmetro | Valor usado no exemplo |
|---|---:|
| próximo consumo $q$ | 5 unidades |
| penalidade de fome $P$ | 20 |
| peso preventivo $\lambda$ | 4 |
| horizonte preventivo $h$ | 50 passos |
| escala da recompensa $s$ | 0,05 |

Suponha que, antes do passo 40, o agente nunca tenha passado fome e já tenha
acumulado custo preventivo igual a 40. Portanto:

```math
H_{39}=0,
\qquad
\lambda\sum_{j=1}^{39}w(\tau_j)d_j=40,
```

```math
J_{39}=-20\cdot0-40=-40.
```

No passo 40, faltam 10 passos para o próximo consumo e o agente possui 3 unidades
de comida:

```math
f_{40}=3,
\qquad
\tau_{40}=10.
```

O déficit é:

```math
d_{40}=\max(0,5-3)=2.
```

A urgência preventiva é:

```math
w(\tau_{40})=
\max\left(0,1-\frac{10}{50}\right)
=0{,}8.
```

O novo custo preventivo acrescentado nessa iteração é:

```math
\lambda w(\tau_{40})d_{40}
=4\cdot0{,}8\cdot2
=6{,}4.
```

Como ainda existe comida, $H_{40}=0$. O objetivo passa de $-40$ para:

```math
J_{40}=-40-6{,}4=-46{,}4.
```

A recompensa marginal é exatamente a variação entre os dois estados:

```math
r_{40}=J_{40}-J_{39}
=-46{,}4-(-40)
=-6{,}4.
```

Depois da escala aplicada ao treinamento:

```math
r_{40}^{\mathrm{DQN}}
=0{,}05\cdot(-6{,}4)
=-0{,}32.
```

Agora suponha que, no passo 41, o agente colete uma unidade de comida. Seu estoque
sobe para 4, faltam 9 passos para o consumo e ele continua sem fome:

```math
f_{41}=4,
\qquad
\tau_{41}=9,
\qquad
H_{41}=0.
```

O déficit e a urgência tornam-se:

```math
d_{41}=\max(0,5-4)=1,
```

```math
w(\tau_{41})=1-\frac{9}{50}=0{,}82.
```

O custo acrescentado no passo 41 é menor:

```math
4\cdot0{,}82\cdot1=3{,}28.
```

Logo:

```math
J_{41}=J_{40}-3{,}28=-49{,}68,
```

```math
r_{41}=J_{41}-J_{40}=-3{,}28,
```

```math
r_{41}^{\mathrm{DQN}}=0{,}05\cdot(-3{,}28)=-0{,}164.
```

A coleta não produziu um bônus positivo, mas reduziu o custo marginal de $-6{,}4$
para $-3{,}28$. Se o agente coletar mais uma unidade no passo seguinte, então
$f_{42}=5$, o déficit será zero e não haverá novo custo preventivo:

```math
d_{42}=\max(0,5-5)=0,
```

```math
r_{42}=0,
\qquad
r_{42}^{\mathrm{DQN}}=0.
```

O processo pode ser resumido pela tabela:

| Passo | Estoque $f_t$ | Até o consumo $\tau_t$ | Déficit $d_t$ | Urgência $w$ | Novo custo | $J_t$ | $r_t$ | $r_t^{\mathrm{DQN}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 39 | — | — | — | — | — | −40,00 | — | — |
| 40 | 3 | 10 | 2 | 0,80 | 6,40 | −46,40 | −6,40 | −0,320 |
| 41 | 4 | 9 | 1 | 0,82 | 3,28 | −49,68 | −3,28 | −0,164 |
| 42 | 5 | 8 | 0 | 0,84 | 0,00 | −49,68 | 0,00 | 0,000 |

O ponto principal é que $J_t$ é acumulado e, por isso, continua negativo mesmo
depois que o estoque fica seguro. A DQN recebe $J_t-J_{t-1}$: somente o **novo
custo produzido naquela transição**. Uma ação é vantajosa quando evita custos
futuros, mesmo que não gere imediatamente uma recompensa positiva.

Se o estoque fosse zero, além do custo preventivo haveria a penalidade de fome. Por
exemplo, com $f_t=0$:

```math
r_t=-P-\lambda w(\tau_t)q.
```

Com $\tau_t=10$, os mesmos parâmetros produziriam:

```math
r_t=-20-4\cdot0{,}8\cdot5=-36,
```

antes da aplicação de `reward_scale`.

## Replay buffer e retorno n-step

Os agentes geram transições
$(s_t,a_t,r_t,s_{t+1},d_t^{\mathrm{terminal}},m_{t+1})$ para um replay buffer
compartilhado. O acumulador combina até $n$ recompensas:

```math
R_t^{(n)}=\sum_{i=0}^{n-1}\gamma^i r_{t+i}.
```

Isso propaga mais rapidamente o benefício futuro de coletar comida para os movimentos que o prepararam.

## Previsão, target e perda

```math
\widehat q_t=Q_\theta(s_t,a_t),
```

```math
y_t=R_t^{(n)}+\gamma^n(1-d_{t+n-1}^{\mathrm{terminal}})
\max_{a'\in\mathcal A_{válida}}Q_{\bar\theta}(s_{t+n},a').
```

A rede-alvo fica congelada e é sincronizada periodicamente por $\bar\theta\leftarrow\theta$. O erro TD é $\delta_t=y_t-Q_\theta(s_t,a_t)$ e a perda é Huber:

```math
\mathcal L(\delta)=
\begin{cases}
\frac12\delta^2,&|\delta|\le1,\\
|\delta|-\frac12,&|\delta|>1.
\end{cases}
```

Ela reduz a influência de targets extremos. Adam atualiza a rede online após o *gradient clipping*.

## Exploração epsilon-greedy

Com probabilidade $\varepsilon$, sorteia-se uma ação válida. Caso contrário:

```math
a_t=\arg\max_{a\in\mathcal A_{válida}(s_t)}Q_\theta(s_t,a).
```

Neste cenário, `balance_action_groups` deve normalmente ser `false`. Se fosse `true`, `NO-OP` receberia 50% da exploração e cada movimento somente 12,5%. No sorteio direto entre cinco ações, cada uma recebe aproximadamente 20% quando todas são válidas.

## Avaliação e checkpoints

As avaliações usam `epsilon = 0` e seeds fixas. Para evitar ambiguidades, defina:

| Símbolo | Significado |
|---|---|
| $A$ | quantidade de agentes em cada episódio |
| $E$ | quantidade de episódios de avaliação |
| $H_{i,e}$ | total de passos de fome do agente $i$ no episódio $e$ |
| $N=A\,E$ | total de observações agente-episódio |
| $N_0$ | observações agente-episódio que terminaram com fome total igual a zero |

O número de sobreviventes individuais é:

```math
N_0=
\sum_{e=1}^{E}
\sum_{i=1}^{A}
\mathbb{1}\!\left[H_{i,e}=0\right].
```

A taxa de sobrevivência é então:

```math
\boxed{
\text{survival rate}=\frac{N_0}{N}=\frac{N_0}{A\,E}
}
```

Por exemplo, com dois agentes avaliados em 20 episódios, existem
$N=2\times20=40$ observações agente-episódio. Se 33 agentes terminarem seus
episódios sem nenhum passo de fome:

```math
\text{survival rate}=\frac{33}{40}=0{,}825=82{,}5\%.
```

`full_episode_survival_rate` exige que todos os agentes do mundo tenham $H=0$. O treinamento mantém `policy_best_survival.pt`, `policy_best_mean_starvation.pt` e `policy_final.pt`. O *early stopping* reinicia quando um dos checkpoints intermediários melhora; ao final, todos são avaliados em seeds independentes.

## Métricas e arquivos

São registrados estoque, consumo, coleta, fome, déficit, sobrevivência, recompensa, Huber, erro TD, Q médio, gradiente, ações, throughput e GPU. Os artefatos incluem pesos, CSVs, avaliação independente, frames e gráficos.

```text
src/env/dqn_conv_input/
├── assets/conv-dqn-architecture.png
├── config.yaml
├── environment.py
├── food_only_scenario.py
├── README.md
└── train.py

src/models/dqn/
├── conv_agent.py
└── conv_network.py
```

## Execução

```powershell
.venv\Scripts\python.exe -m src.env.dqn_conv_input.train `
  --config src/env/dqn_conv_input/config.yaml
```

## Carregamento da política

```python
from pathlib import Path
from src.models.dqn import ConvSharedDQNAgent

policy = ConvSharedDQNAgent.load(
    Path("src/experiments/artifacts/<run>/policy_best_survival.pt")
)
```

A política restaura o encoder, a dimensão latente, a cabeça DQN e os pesos treinados.
