# dqn-2agents

O exemplo `dqn-2agents` treina uma política DQN compartilhada por trabalhadores
economicamente ativos. Os agentes podem coletar recursos, construir, comprar e
vender no mercado. As transições de todos eles alimentam o mesmo replay buffer e
atualizam uma única rede.

Este README descreve de forma paramétrica os valores econômicos e de treinamento.
Esses valores pertencem ao [`config.yaml`](config.yaml) e devem ser repetidos nos
READMEs dos experimentos que os utilizaram. A arquitetura neural, por outro lado,
é fixa neste exemplo e está documentada numericamente abaixo.

## Execução

```powershell
uv run python -m src.env.dqn_2agents.train
```

Para usar outra configuração:

```powershell
uv run python -m src.env.dqn_2agents.train --config caminho/config.yaml
```

O YAML controla cenário, componentes econômicos, replay buffer, exploração,
avaliação e dispositivo de treinamento. A arquitetura neural descrita abaixo é
mantida fixa. O planner permanece em `NO-OP`; a política fiscal não é treinada
neste exemplo.

Para habilitar CUDA:

```yaml
training:
  use_gpu: true
  gpu_device: <índice-do-dispositivo>
```

O ambiente econômico continua sendo simulado na CPU. A GPU executa as operações
neurais, como inferência, cálculo da perda e atualização dos pesos.

### Controles principais do treinamento

| Parâmetro | Papel |
|---|---|
| `training.episodes` | orçamento máximo de episódios de treinamento |
| `training.learning_rate` | tamanho dos passos do Adam |
| `training.reward_scale` | escala aplicada somente à recompensa entregue à DQN |
| `training.evaluation_interval` | intervalo entre avaliações sem exploração |
| `training.evaluation_episodes` | quantidade de seeds fixas avaliadas por checkpoint |
| `training.evaluation_seed_offset` | origem do banco reproduzível de seeds |
| `training.final_evaluation_episodes` | seeds independentes na avaliação final |
| `training.final_evaluation_seed_offset` | origem do banco final independente |
| `training.early_stopping_patience_evaluations` | avaliações sem melhora antes de parar |
| `replay_buffer.n_step` | alcance do retorno de múltiplos passos |
| `exploration.balance_action_groups` | ativa exploração uniforme por grupo válido |
| `environment.safety.block_food_sales_below_reserve` | bloqueia vendas inseguras |
| `environment.safety.food_reserve_amount` | reserva protegida; nulo usa um consumo |

Os episódios de avaliação não atualizam pesos, não usam exploração e não entram no
replay buffer. Seus valores concretos são escolhas do experimento e permanecem no
YAML, não na definição geral da arquitetura.

O número de episódios é um limite máximo. Quando a paciência de early stopping é
positiva, cada avaliação sem melhora incrementa um contador; qualquer melhora na
hierarquia de sobrevivência ou no critério de fome média o reinicia. Ao atingir a
paciência, o treinamento para e ainda exporta `policy_final.pt`, os dois melhores
checkpoints, métricas e artefatos.
Usando avaliações espaçadas por $E$ episódios e paciência $K$, a espera máxima sem
progresso corresponde a aproximadamente $E\times K$ episódios de treinamento.

## Estado observado

Para cada trabalhador, o encoder concatena os seguintes blocos fixos:

| Bloco | Forma | Features escalares |
|---|---:|---:|
| mapas do mundo | `7 × 20 × 20` | 2.800 |
| posições dos agentes | `2 × 20 × 20` | 800 |
| inventário, mercado, habilidade e demais variáveis | vetor | 176 |
| tempo acrescentado pelo encoder | escalar | 1 |
| **Entrada total** |  | **3.777** |

Os sete canais do mundo são `Stone`, `Wood`, `House`, `Food`,
`StoneSourceBlock`, `WoodSourceBlock` e `FoodSourceBlock`.

Cada posição de cada canal é uma feature escalar. Em um canal binário de recurso:

$$
x_{r,c}=
\begin{cases}
1, & \text{se o recurso está na posição }(r,c),\\
0, & \text{caso contrário}.
\end{cases}
$$

Várias unidades no mundo produzem vários valores ativos no mesmo canal; elas não
são comprimidas em um único número.

O encoder concatena separadamente o campo de tempo que já está presente no vetor
`flat`. A dimensão de 3.777 preserva essa duplicação da implementação atual.

## Arquitetura da política compartilhada

![Arquitetura da DQN compartilhada com comida](assets/dqn-shared-architecture.png)

A rede é um perceptron multicamada com topologia fixa:

```text
3.777 features → Linear(3.777, 256) → ReLU
               → Linear(256, 256)   → ReLU
               → Linear(256, 72)    → 72 Q-values
```

Em notação compacta:

$$
\boxed{3777\rightarrow256\rightarrow256\rightarrow72}
$$

As 72 saídas pertencem às famílias `Build`, `Trade` e `Gather`, além do `NO-OP`
global. O mercado inclui madeira, pedra e comida:

```text
1 NO-OP + 1 Build + (3 recursos × 22 ações de mercado) + 4 Gather = 72
```

A `action_mask` não faz parte das 3.777 features. Ela é aplicada aos 72 Q-values
depois da inferência, atribuindo $-\infty$ às ações inválidas antes da seleção.

## Comida, consumo e fome

`Food` é um recurso coletável e negociável. Ele possui um canal para unidades
disponíveis, outro para fontes, pode ser obtido por `Gather` e participa do
`ContinuousDoubleAuction`.

Os parâmetros relevantes são:

| Parâmetro | Papel |
|---|---|
| `starting_agent_food` | estoque inicial de cada trabalhador |
| `food_consumption_interval` | intervalo entre eventos de consumo |
| `food_consumption_amount` | quantidade retirada em cada evento |
| `starvation_penalty` | penalidade por passo com estoque disponível igual a zero |
| `food_reserve_shortfall_weight` | peso do déficit em relação à reserva mínima |
| `food_reserve_warning_horizon` | passos anteriores ao consumo em que o alerta cresce |
| `starting_food_coverage` | cobertura inicial de comida no mapa |
| `food_regen_halfwidth` | alcance espacial da regeneração |
| `food_regen_weight` | intensidade da regeneração |
| `food_max_health` | limite de unidades em cada fonte |
| `food_clumpiness` | grau de concentração espacial |

Denote o estoque inicial por $f_0$, o intervalo por $I$, o consumo por evento por
$q$, a penalidade por fome por $P$, o peso preventivo por $\lambda$ e a janela de
alerta por $h$. Nos passos de consumo, o inventário é atualizado por:

$$
f_t\leftarrow\max(0,f_t-q).
$$

Em passos sem consumo, o estoque somente muda por coleta, compra, venda e gestão
de ordens.

A penalidade de fome é constante e recorrente:

$$
r_t^{\mathrm{fome}}=
\begin{cases}
-P, & f_t=0,\\
0, & f_t>0.
\end{cases}
$$

Entrar em fome gera $-P$, e cada novo passo ainda com estoque zero gera novamente
$-P$. Voltar a ter comida interrompe as novas penalidades, mas não devolve custos
anteriores.

Além da fome, existe agora uma penalidade preventiva quando o inventário não
cobre uma unidade completa do próximo consumo. O déficit de reserva é:

$$
d_t=\max(0,q-f_t),
$$

Se $\tau_t$ é o número de passos até o próximo consumo, a urgência preventiva é:

$$
w(\tau_t)=\max\left(0,1-\frac{\tau_t}{h}\right).
$$

Seu custo recorrente é:

$$
r_t^{\mathrm{reserva}}=-\lambda w(\tau_t)d_t.
$$

Fora da janela de alerta, $w=0$ e não há custo preventivo. Dentro dela, o peso
cresce linearmente conforme o consumo se aproxima. Assim, um estoque positivo,
mas inferior a $q$, fornece um sinal cada vez mais forte para coletar ou comprar
comida sem pressionar o agente a trabalhar continuamente quando o consumo ainda
está distante. Comida em escrow não entra em $f_t$, pois não está disponível para
consumo.

Comida em uma ordem de venda fica em escrow e não está disponível para consumo.
Assim, comprometer todo o estoque no mercado pode provocar fome antes mesmo da
ordem ser executada.

Para proteger a reserva alimentar, o adaptador pode mascarar todas as ações
`SellFood` quando a venda de uma unidade faria o inventário ficar abaixo da
reserva configurada. A opção `environment.safety.block_food_sales_below_reserve`
ativa a proteção. Quando `food_reserve_amount` é nulo, a reserva protegida é igual
à quantidade de um evento de consumo. A restrição considera somente o inventário
disponível; comida já em escrow não conta como reserva.

Não existe bônus por acumular comida acima da reserva $q$. Estoques maiores têm
apenas valor instrumental: protegem contra consumos futuros e podem ser negociados.

## Função objetivo

A função objetivo possui quatro parcelas:

1. utilidade isoelástica das moedas;
2. custo linear do trabalho acumulado;
3. custo acumulado dos passos com ausência de comida;
4. custo acumulado do déficit da reserva necessária para o próximo consumo.

| Símbolo | Significado |
|---|---|
| $c_t$ | moedas no passo $t$ |
| $l_t$ | trabalho acumulado até $t$ |
| $f_t$ | comida disponível após as ações e o consumo de $t$ |
| $\eta$ | elasticidade da utilidade das moedas |
| $k$ | coeficiente efetivo do trabalho |
| $P$ | penalidade por passo de fome |
| $\lambda$ | peso preventivo do déficit da reserva |
| $\tau_t$ | passos restantes até o próximo consumo |
| $h$ | tamanho da janela de alerta preventivo |
| $H_t$ | quantidade acumulada de passos com comida ausente |
| $D_t$ | déficit de reserva acumulado |

O contador de fome é:

$$
H_t=\sum_{\tau=1}^{t}\mathbb{1}[f_\tau=0].
$$

O déficit acumulado é:

$$
D_t=\sum_{j=1}^{t}w(\tau_j)\max(0,q-f_j).
$$

O ambiente mantém dois contadores distintos:

- `starvation_steps`: tamanho da sequência consecutiva de fome no estado atual;
  volta a zero quando o agente recupera comida;
- `total_starvation_steps`: quantidade total de passos com comida igual a zero no
  episódio; nunca é reduzido durante o episódio.

Portanto, o total de fome é observado diretamente e não precisa ser inferido por
$\text{starvation\_penalty}/P$.

A função objetivo de estado é:

$$
\boxed{
J_t=
\frac{c_t^{1-\eta}-1}{1-\eta}
-k l_t
-P H_t
-\lambda D_t
}
$$

O ambiente entrega a variação da função objetivo:

$$
r_t=J_t-J_{t-1}.
$$

Expandindo apenas as parcelas alimentares da recompensa marginal:

$$
r_t^{\mathrm{alimentação}}=
-P\mathbb{1}[f_t=0]
-\lambda w(\tau_t)\max(0,q-f_t).
$$

Antes dessa alteração, o agente só recebia sinal alimentar quando $f_t=0$. Agora
ele recebe um custo progressivo ainda com estoque positivo quando a reserva não
cobre o próximo consumo e esse evento está dentro da janela de alerta. Em
$f_t=0$, a fome sempre custa $P$; o custo adicional do déficit varia de zero a
aproximadamente $\lambda q$ conforme o próximo consumo se aproxima.

Logo, ganhar moedas pode melhorar a recompensa, novo trabalho produz custo, um
estoque insuficiente produz custo preventivo e cada passo de fome acrescenta a
penalidade adicional $-P$. O objetivo passa a favorecer preparação antecipada sem
premiar acúmulo acima da reserva necessária.

## Transições e replay buffer

Cada ação produz inicialmente uma transição de um passo:

$$
(s_t,a_t,r_t,s_{t+1},d_t),
$$

em que $d_t$ informa se o episódio terminou. As experiências de todos os agentes
são armazenadas no mesmo replay buffer. A cada atualização, um minibatch de
tamanho $B$ é amostrado uniformemente, reduzindo correlações temporais e
reutilizando experiências anteriores.

Antes de inserir a experiência, o acumulador pode combinar até $n$ transições
consecutivas do mesmo agente:

$$
R_t^{(n)}=\sum_{i=0}^{n-1}\gamma^i r_{t+i}.
$$

Se o episódio terminar antes, a soma é truncada no último passo disponível. O
target armazenado mantém o estado e a máscara correspondentes ao fim desse
intervalo. Isso faz uma consequência futura — como evitar fome ao coletar comida
antes do próximo consumo — alcançar mais rapidamente as ações que a prepararam.
O tamanho da janela é definido por `replay_buffer.n_step`; o valor concreto deve
ser registrado no experimento.

## Escala da recompensa usada pela DQN

A função objetivo e as métricas do ambiente permanecem em suas unidades originais.
Antes de uma recompensa entrar no acumulador n-step e no replay buffer, ela é
multiplicada por uma constante positiva $s$:

$$
r_t^{\mathrm{DQN}}=s\,r_t.
$$

O parâmetro `training.reward_scale` controla $s$. Como todas as recompensas são
multiplicadas pelo mesmo valor positivo, a prioridade relativa entre sobrevivência,
moedas e trabalho é preservada. A escala reduz apenas a magnitude dos Q-values,
targets, erros TD e gradientes. `episode_reward_mean` registra a recompensa bruta;
`episode_scaled_reward_mean` registra a escala entregue ao treinamento.

## Previsão e target do DQN simples

A rede online, parametrizada por $\theta$, produz um Q-value por ação:

$$
\mathbf q_t=Q_\theta(s_t).
$$

Para a ação realmente executada, a previsão usada na perda é:

$$
\widehat q_t=Q_\theta(s_t,a_t).
$$

A rede-alvo, parametrizada por $\bar\theta$, calcula o target:

$$
y_t=R_t^{(n)}+
\gamma^n(1-d_{t+n-1})
\max_{a'\in\mathcal A_{\mathrm{válida}}(s_{t+n})}
Q_{\bar\theta}(s_{t+n},a').
$$

A recompensa e o próximo estado vêm da execução real no ambiente. A rede-alvo
estima somente o retorno posterior ao próximo estado. Quando $d_t$ indica término,
o termo futuro desaparece.

## Erro TD e perda Huber

O erro de diferença temporal é:

$$
\delta_t=y_t-Q_\theta(s_t,a_t).
$$

O log `td_error` registra a média de $|\delta|$ no minibatch:

$$
\operatorname{TD\ error}_{\mathrm{médio}}
=\frac{1}{B}\sum_{i=1}^{B}|\delta_i|.
$$

Com limiar Huber $\beta$, a perda individual pode ser escrita como:

$$
\mathcal L_i=
\begin{cases}
\frac{\delta_i^2}{2\beta}, & |\delta_i|\leq\beta,\\[4pt]
|\delta_i|-\frac{\beta}{2}, & |\delta_i|>\beta.
\end{cases}
$$

A perda do minibatch é:

$$
\mathcal L(\theta)=\frac{1}{B}\sum_{i=1}^{B}\mathcal L_i.
$$

Para erros pequenos, a Huber se comporta de forma quadrática; para erros grandes,
cresce linearmente e reduz a influência de targets extremos.

## Rede-alvo congelada

Se a mesma rede produzisse a previsão e um target atualizado instantaneamente,
ela tentaria perseguir uma referência que seus próprios gradientes alteram. A
rede-alvo reduz essa instabilidade.

- $Q_\theta$ é a rede online e recebe gradientes;
- $Q_{\bar\theta}$ é a rede-alvo e permanece congelada entre sincronizações.

Inicialmente e a cada intervalo configurado $N_{\mathrm{sync}}$:

$$
\bar\theta\leftarrow\theta.
$$

O target é calculado sem propagação de gradientes através da rede-alvo. O valor de
$N_{\mathrm{sync}}$ usado em uma execução deve ser documentado no experimento.

## Atualização dos pesos

O objetivo do minibatch é:

$$
\min_\theta\frac{1}{B}\sum_{i=1}^{B}
\operatorname{Huber}\left(y_i-Q_\theta(s_i,a_i)\right).
$$

O backpropagation calcula:

$$
g_k=\nabla_\theta\mathcal L(\theta_k).
$$

Uma atualização genérica por gradiente seria:

$$
\theta_{k+1}=\theta_k-\alpha g_k,
$$

em que $\alpha$ é a taxa de aprendizado. A implementação usa Adam, que mantém
médias móveis do gradiente e de seu quadrado:

$$
m_k=\beta_1m_{k-1}+(1-\beta_1)g_k,
$$

$$
v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2,
$$

$$
\theta_{k+1}=
\theta_k-alpha
\frac{\widehat m_k}{\sqrt{\widehat v_k}+\varepsilon_{\mathrm{Adam}}}.
$$

Antes do passo do otimizador, a norma global do gradiente é limitada pelo valor
configurado $G_{\max}$:

$$
g_k\leftarrow
g_k\min\left(1,\frac{G_{\max}}{\lVert g_k\rVert_2}\right).
$$

O ciclo geral é:

```text
amostrar um minibatch do replay buffer
→ calcular a previsão da rede online
→ calcular o target com a rede-alvo congelada
→ calcular erro TD e perda Huber
→ executar backpropagation
→ limitar o gradiente
→ atualizar a rede online com Adam
→ sincronizar a rede-alvo no intervalo configurado
```

## Exploração epsilon-greedy

Com probabilidade $\varepsilon$, a exploração ocorre em duas etapas: sorteia-se
uniformemente um grupo válido entre `NO-OP`, `Build`, `Trade` e `Gather`; depois,
sorteia-se uma ação válida dentro desse grupo. Assim, as muitas combinações de
preço e recurso do mercado não dominam os quatro movimentos apenas por serem mais
numerosas. Grupos sem nenhuma ação válida naquele estado são ignorados.

Com probabilidade $1-\varepsilon$, escolhe-se normalmente:

$$
a_t=\arg\max_{a\in\mathcal A_{\mathrm{válida}}(s_t)}Q_\theta(s_t,a).
$$

Os valores inicial, final e a duração do decaimento de $\varepsilon$ pertencem à
configuração de cada experimento. A ativação da amostragem hierárquica é controlada
por `exploration.balance_action_groups`.

## Métricas detalhadas de comida e mercado

Para distinguir sobrevivência, coleta e negociação, o treinamento registra por
agente e episódio:

| Métrica | Interpretação |
|---|---|
| `BuyFood` | ordens de compra de comida escolhidas pela política |
| `SellFood` | ordens de venda de comida escolhidas pela política |
| `OtherMarket` | compras e vendas de outros recursos |
| comida em inventário | estoque imediatamente disponível ao agente |
| comida em escrow | estoque reservado por ordens de venda abertas |
| comida coletada | unidades obtidas efetivamente por eventos de `Gather` |
| déficit de reserva | diferença atual entre o próximo consumo e o inventário |
| penalidade de reserva | custo preventivo acumulado no episódio |
| urgência da reserva | peso temporal atual dentro da janela preventiva |
| passos até o consumo | distância temporal para o próximo evento de consumo |
| `starvation_steps` | sequência de fome ainda ativa no fim do episódio |
| `total_starvation_steps` | todos os passos de fome ocorridos no episódio |

Comida em escrow é separada do inventário porque ela não pode ser consumida. Já a
comida coletada é calculada a partir dos eventos do componente `Gather`, evitando
confundir coleta com compra no mercado.

As contagens e frequências de ação são enviadas ao MLflow e ao CSV de análise. As
demais métricas aparecem no histórico de treinamento e no MLflow. Os valores dos
pesos econômicos e dos hiperparâmetros pertencem ao YAML e devem ser documentados
no experimento correspondente.

O fluxo completo usado atualmente é:

```text
estado + máscara econômica
→ máscara de segurança para SellFood
→ exploração balanceada por grupo ou argmax dos Q-values
→ execução real da ação no ambiente
→ recompensa econômica e alimentar bruta
→ multiplicação por reward_scale
→ agregação do retorno n-step
→ replay buffer compartilhado
→ atualização da DQN
→ avaliação periódica no banco fixo de seeds
→ seleção lexicográfica do melhor checkpoint de sobrevivência
→ early stopping após a paciência configurada sem melhora
```

## Avaliação reproduzível e seleção da política

As avaliações usam `epsilon = 0` e um banco fixo de seeds derivado de
`training.evaluation_seed_offset`. Em cada avaliação, os ambientes são reconstruídos
com as mesmas seeds. Assim, checkpoints diferentes enfrentam os mesmos mapas,
posições e parâmetros aleatórios, sem contaminar a aleatoriedade do treinamento.

A taxa principal de sobrevivência é calculada por **agente-episódio**. Cada agente
em cada episódio de avaliação conta como uma observação separada. Se $N$ é o
número total dessas observações e $N_0$ é a quantidade que terminou sem nenhum
passo de fome, então:

$$
\boxed{
\text{evaluation\_survival\_rate}
=
\frac{N_0}{N}
}
$$

Equivalentemente:

$$
N_0=\sum_{e=1}^{E}\sum_{i=1}^{A}
\mathbb{1}\!\left[H_{i,e}=0\right],
\qquad
N=A\,E,
$$

onde:

| Símbolo | Significado |
|---|---|
| $A$ | número de agentes por episódio |
| $E$ | número de episódios de avaliação |
| $H_{i,e}$ | total de passos de fome do agente $i$ no episódio $e$ |
| $\mathbb{1}[H_{i,e}=0]$ | vale 1 quando esse agente não passou fome e 0 caso contrário |

Por exemplo, com dois agentes avaliados em dez episódios, existem $2\times10=20$
observações agente-episódio. Se 15 terminarem com $H_{i,e}=0$:

$$
\text{evaluation\_survival\_rate}
=
\frac{15}{20}
=0{,}75=75\%.
$$

Essa métrica não exige que os dois agentes sobrevivam simultaneamente no mesmo
mundo. Essa condição mais rigorosa é registrada separadamente por
`evaluation_full_episode_survival_rate`: um episódio só conta como sucesso quando
**todos** os seus agentes terminam com zero passos de fome.

Também são registradas a fome média e o pior número de passos de fome observado.
O checkpoint `policy_best_survival.pt` é escolhido lexicograficamente por:

1. maior `evaluation_survival_rate`;
2. menor `evaluation_max_starvation_steps`;
3. menor `evaluation_total_starvation_steps_mean`;
4. maior `evaluation_utility_mean`.

Como `evaluation_survival_rate` é discreta, um único sobrevivente pode dominar a
comparação mesmo quando os demais agentes passam mais fome. Por isso, o treinamento
mantém também `policy_best_mean_starvation.pt`, escolhido por:

1. menor `evaluation_total_starvation_steps_mean`;
2. menor `evaluation_max_starvation_steps`;
3. maior `evaluation_survival_rate`;
4. maior `evaluation_utility_mean`.

O early stopping reinicia sua paciência quando **qualquer um** desses checkpoints
melhora. A política final continua sendo salva separadamente em `policy_final.pt`.

Depois do treinamento, as três políticas são avaliadas novamente em um segundo
banco de seeds, independente do banco periódico. A configuração padrão reserva ao
menos 100 seeds para essa etapa. Os resultados são enviados ao MLflow com prefixos
`final_final_*`, `final_best_survival_*` e `final_best_mean_starvation_*`, além de
serem gravados em `final_evaluation_<N>_seeds.csv`.

## Saídas

O treinamento produz:

- tracking e artefatos no MLflow;
- pesos finais da política;
- checkpoint `policy_best_survival.pt`, selecionado pela hierarquia de sobrevivência
  documentada acima;
- checkpoint `policy_best_mean_starvation.pt`, selecionado pela menor fome média;
- avaliação final independente das três políticas e sua tabela comparativa;
- histórico tabular das métricas;
- quadros de episódios distribuídos ao longo do treinamento;
- métricas de recompensa, utilidade, moedas, trabalho, comida em inventário,
  comida em escrow, comida coletada, sequência final de fome e total de passos
  de fome;
- recompensa bruta e recompensa escalada entregue ao treinamento;
- taxa de sobrevivência por agente, taxa de mundos integralmente sobreviventes,
  fome média e pior caso de fome no banco fixo de avaliação;
- métricas de perda, erro TD, gradientes e valores Q;
- métricas de throughput e uso de dispositivo;
- frequências de `NO-OP`, `Build`, `Trade` e `Gather`, além da separação entre
  `BuyFood`, `SellFood` e outras ações de mercado.

Os caminhos concretos e os resultados observados devem ser registrados no README
da execução correspondente.

A política exportada pode ser reconstruída com:

```python
from pathlib import Path

from src.models.dqn import SharedDQNAgent

policy = SharedDQNAgent.load(Path("caminho/policy_final.pt"))
```
