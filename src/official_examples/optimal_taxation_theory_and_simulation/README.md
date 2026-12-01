# Exemplo oficial: teoria e simulação de tributação ótima

Este diretório contém uma versão Python do tutorial oficial
[`optimal_taxation_theory_and_simulation.ipynb`](https://github.com/salesforce/ai-economist/blob/master/tutorials/optimal_taxation_theory_and_simulation.ipynb).
O tutorial conecta a teoria de tributação ótima a um ambiente do AI Economist no
qual trabalhadores produzem, negociam e respondem a impostos definidos por um
planner social.

> Escopo importante: este exemplo cria e inspeciona o ambiente, mas não executa um
> episódio nem treina políticas. A única visualização calculada durante a execução é
> a curva teórica de utilidade. As comparações entre regimes tributários mostradas no
> notebook original vêm de políticas previamente treinadas.

## Problema econômico

A tributação ótima procura uma política fiscal que concilie dois objetivos:

- **produtividade:** preservar os incentivos para trabalhar e produzir renda;
- **igualdade:** reduzir a concentração de renda por meio de impostos e
  redistribuição.

Impostos podem financiar transferências e aumentar a igualdade, mas também reduzem
o retorno líquido do trabalho. Se os trabalhadores ajustarem seu comportamento, a
base tributável e a produção total podem cair. O objetivo, portanto, não é
simplesmente aplicar a maior alíquota, mas encontrar taxas que produzam o melhor
resultado segundo uma métrica explícita de bem-estar social.

## Configuração do ambiente

O cenário é uma grade de `25 x 25` posições com quatro trabalhadores, madeira,
pedra, casas e moedas. O episódio é configurado para 1.000 passos, embora este
script pare logo depois de `reset()`.

| Parâmetro | Valor | Significado |
|---|---:|---|
| `scenario_name` | `layout_from_file/simple_wood_and_stone` | Economia espacial de madeira, pedra e casas |
| `n_agents` | `4` | Quantidade de trabalhadores |
| `world_size` | `25 x 25` | Dimensão da grade |
| `episode_length` | `1000` | Limite de passos de um episódio |
| `fixed_four_skill_and_loc` | `True` | Usa quatro habilidades e posições predefinidas, permutadas no reset |
| `multi_action_mode_agents` | `False` | Cada trabalhador escolhe uma ação global por passo |
| `multi_action_mode_planner` | `True` | O planner escolhe uma ação para cada faixa tributária |
| `flatten_observations` | `False` | Preserva observações como campos nomeados |
| `flatten_masks` | `True` | Concatena máscaras para consumo por uma política |

## Participantes

### Trabalhadores

Os quatro agentes móveis representam indivíduos economicamente ativos. Eles podem:

1. mover-se pela grade;
2. coletar madeira ou pedra ao entrar em uma célula com o recurso;
3. comprar e vender recursos;
4. consumir uma madeira e uma pedra para construir uma casa;
5. receber moedas pela construção;
6. pagar imposto sobre a renda do período;
7. receber uma parcela igual da arrecadação redistribuída.

Cada trabalhador tenta maximizar sua própria utilidade. Ele não otimiza diretamente
igualdade, produtividade agregada ou o bem-estar dos demais.

### Habilidade e especialização

No modelo teórico, habilidade é a renda produzida por unidade de trabalho:

```text
renda = trabalho * habilidade
```

No ambiente espacial, a habilidade é representada principalmente por
`build_payment`: as moedas recebidas ao construir uma casa. O componente `Build`
usa uma distribuição de Pareto e limita o multiplicador máximo a três. Agentes
diferentes podem, portanto, receber pagamentos diferentes pelo mesmo custo material
e pelo mesmo trabalho de construção.

Essa heterogeneidade cria incentivos à especialização: um agente de alta habilidade
pode preferir comprar materiais e construir, enquanto outro pode coletar e vender
recursos.

### Planner social

O planner é um quinto agente, identificado pela chave `"p"`. Ele não ocupa uma
posição no mapa, não coleta e não constrói. Sua função é escolher as alíquotas
marginais das sete faixas tributárias.

Para a API de aprendizado por reforço, ele continua sendo um agente: recebe
observações, possui ações, recebe recompensa e poderia ter uma política. A diferença
é o objetivo: trabalhadores maximizam utilidade individual; o planner maximiza
bem-estar social.

Neste exemplo nenhuma política treinada toma decisões pelo planner. O objeto é
criado para que seu estado e espaço de ações possam ser inspecionados.

## Componentes e dinâmica econômica

### `Gather`: movimento e coleta

O trabalhador pode ficar parado ou tentar mover-se para esquerda, direita, cima ou
baixo. Um deslocamento válido adiciona custo de trabalho. Se o destino contiver
madeira ou pedra, a coleta acontece automaticamente após o movimento e também
adiciona trabalho. Não existe uma ação separada de coleta.

### `Build`: produção e renda

Quando uma construção é válida, o ambiente:

1. remove uma madeira e uma pedra do inventário;
2. cria uma casa na posição do trabalhador;
3. adiciona `build_payment` moedas;
4. adiciona o custo de trabalho da construção.

### `ContinuousDoubleAuction`: mercado

O mercado permite ofertas de compra e venda de madeira e pedra. Cada lado tem
preços discretos e o agente pode manter até cinco ordens. Recursos e moedas
comprometidos ficam em `escrow`, evitando seu uso simultâneo em outra transação.

### `PeriodicBracketTax`: tributação e redistribuição

O episódio é dividido em períodos fiscais de 100 passos. O componente usa sete
faixas de renda com limites inspirados no imposto federal dos Estados Unidos:

1. no primeiro dia, as alíquotas marginais são escolhidas e anunciadas;
2. os trabalhadores observam essas taxas e agem durante o período;
3. o componente acompanha a renda nova;
4. no último dia, calcula e recolhe os impostos;
5. a arrecadação é dividida igualmente entre os trabalhadores;
6. um novo período começa.

Uma alíquota marginal aplica-se somente à parcela da renda dentro de sua faixa, e
não à renda inteira.

## Estado interno do ambiente

Estado é toda a informação necessária para continuar a simulação. Ele não deve ser
confundido com observação: um agente pode receber apenas uma transformação ou um
subconjunto do estado global.

O estado de um trabalhador contém:

| Campo | Conteúdo |
|---|---|
| `loc` | Linha e coluna atuais |
| `inventory` | Moedas, madeira e pedra disponíveis |
| `escrow` | Bens e moedas comprometidos em ordens |
| `endogenous.Labor` | Trabalho acumulado por suas atividades |
| `build_payment` | Moedas recebidas por casa |
| `build_skill` | Habilidade interna amostrada |
| `bonus_gather_prob` | Probabilidade de bônus de coleta |

O estado global também inclui mapas de recursos e casas, localização dos agentes,
livro de ofertas, histórico de negócios, posição no ciclo fiscal, renda do período,
alíquotas e métricas usadas para calcular recompensas.

## Espaço de observações

Com `flatten_observations=False`, cada observação é um dicionário nomeado.
`env.reset()` retorna as chaves `"0"`, `"1"`, `"2"`, `"3"` e `"p"`.

### Observação dos trabalhadores

| Grupo | Exemplos de campos | Interpretação |
|---|---|---|
| Mundo | `world-map`, `world-idx_map`, `world-loc-row`, `world-loc-col` | Mapa, identidades e posição |
| Patrimônio | `world-inventory-Coin`, `Stone`, `Wood` | Recursos disponíveis |
| Tempo | `time` | Progresso do episódio |
| Produção | `Build-build_payment`, `Build-build_skill` | Habilidade e pagamento por casa |
| Mercado | `market_rate`, `price_history`, `available_asks`, `available_bids`, `my_asks`, `my_bids` | Preços, liquidez e ordens |
| Coleta | `Gather-bonus_gather_prob` | Chance de bônus |
| Tributação | `is_tax_day`, `is_first_day`, `tax_phase`, `last_incomes`, `curr_rates`, `marginal_rate` | Situação fiscal e imposto enfrentado |
| Validade | `action_mask` | Ações permitidas no estado atual |

Os trabalhadores observam as taxas vigentes. Isso permite que uma futura política
altere trabalho, comércio e produção em resposta aos incentivos fiscais.

### Observação do planner

O planner recebe informações agregadas e fiscais necessárias para decidir taxas,
incluindo progresso do ciclo, rendas e alíquotas. Também recebe uma máscara de
ações. Fora do início do período, ela impede novas taxas e força NO-OP.

### Estado, observação e dense log

- **Estado:** verdade interna usada pelo simulador para avançar.
- **Observação:** informação entregue a um agente para escolher uma ação.
- **Dense log:** cópia temporal de estados e eventos para análise posterior.

Este exemplo possui estado e observações iniciais, mas não dense log de trajetória,
pois não executa passos.

## Espaço de ações e máscaras

### Trabalhadores: uma ação global

Como `multi_action_mode_agents=False`, os subespaços dos componentes são combinados
em um espaço discreto global. Em cada passo o trabalhador escolhe apenas uma
alternativa; ele não se move, constrói e envia ordens simultaneamente.

| Subespaço | Ações não nulas |
|---|---:|
| `Build` | 1 |
| `Buy_Stone` | 11 |
| `Sell_Stone` | 11 |
| `Buy_Wood` | 11 |
| `Sell_Wood` | 11 |
| `Gather` | 4 |

Além delas existe o NO-OP global. `action_mask` desabilita opções impossíveis, como
construir sem materiais ou comprar sem moedas.

### Planner: sete ações simultâneas

Com `multi_action_mode_planner=True`, existe um subespaço para cada faixa. Cada
subespaço tem dimensão 22:

- índice `0`: NO-OP, mantendo a taxa anterior;
- índices `1` a `21`: uma das 21 alíquotas discretizadas.

No início do período, uma política poderia escolher as sete alíquotas em conjunto.
Nos demais passos, as máscaras mantêm o planner inativo.

## Política efetivamente utilizada

O script não cria rede neural, algoritmo de RL ou heurística. Ele chama `reset()`
e encerra antes do primeiro `step()`. Portanto:

- trabalhadores não escolhem ações;
- o planner não escolhe novas taxas por política;
- nenhuma trajetória é coletada;
- nenhum parâmetro é atualizado;
- não há inferência de uma política ótima.

Nos experimentos completos, trabalhadores e planner são treinados em dois níveis:
os trabalhadores respondem ao regime fiscal, e o planner aprende considerando essa
resposta comportamental.

## Recompensas e objetivos de otimização

### Trabalhadores

As variáveis da função de utilidade são:

| Símbolo | Significado |
|---|---|
| \(u(c,l)\) | Utilidade do trabalhador dado seu estoque de moedas e trabalho acumulado |
| \(c\) | Estoque de moedas do trabalhador |
| \(l\) | Quantidade total de trabalho realizado |
| \(\eta\) | Parâmetro de elasticidade que controla quanto a utilidade marginal das moedas diminui; varia entre 0 e 1 |
| \(k\) | Custo de cada unidade de trabalho em termos de utilidade |

Para \(\eta \neq 1\), a utilidade do trabalhador é:

$$
u(c,l) = \frac{c^{1-\eta}-1}{1-\eta} - k l
$$

A função combina dois efeitos. O primeiro termo representa o benefício de possuir
moedas: aumentar \(c\) sempre eleva a utilidade, mas cada moeda adicional tende a
gerar um benefício menor do que a anterior. Quanto maior \(\eta\), mais forte é
essa utilidade marginal decrescente. Quando \(\eta = 0\), o benefício das moedas é
linear; quando \(\eta = 1\), usa-se o caso limite logarítmico.

O segundo termo, \(-kl\), representa a desutilidade do trabalho. Cada unidade
adicional de trabalho reduz a utilidade em \(k\). Assim, o trabalhador enfrenta um
trade-off: trabalhar mais pode aumentar sua renda e seu estoque de moedas, mas
também impõe um custo direto. A ação é atraente quando o benefício esperado das
moedas obtidas compensa esse custo de trabalho.

A recompensa de um passo é incremental:

```text
recompensa_t = utilidade_t - utilidade_(t-1)
```

Sem desconto, a soma dessas recompensas equivale à utilidade final menos a inicial.

### Planner

Antes de analisar a função do planner, é útil definir as grandezas usadas pelo
ambiente.

#### Produtividade

Se \(c_i\) é o total de moedas do trabalhador \(i\), incluindo moedas disponíveis
e comprometidas em `escrow`, a produtividade total é:

$$
P_{\mathrm{total}} = \sum_{i=1}^{n} c_i
$$

Na função de bem-estar, esse total é dividido pelo número \(n\) de trabalhadores:

$$
P = \frac{1}{n}\sum_{i=1}^{n} c_i
$$

Assim, a produtividade usada pelo planner é o estoque médio de moedas da economia,
e não uma medida de casas produzidas por unidade de trabalho.

#### Fator de igualdade

O fator de igualdade \(E\) é o complemento do coeficiente de Gini normalizado:

$$
E = 1-G
$$

Para os quatro trabalhadores deste exemplo, o Gini é calculado por:

$$
G = \frac{\displaystyle\sum_i\sum_j |c_i-c_j|}
         {\displaystyle 2(n-1)\sum_i c_i}
$$

O fator vale \(1\) quando todos possuem a mesma quantidade de moedas e \(0\)
quando um único trabalhador concentra todas as moedas. Por exemplo, a distribuição
\([10,10,10,10]\) tem igualdade \(E=1\), enquanto \([40,0,0,0]\) tem
igualdade \(E=0\).

#### Trabalho

O trabalho \(l_i\) é acumulado separadamente para cada trabalhador. Cada ação
válida acrescenta um custo predefinido:

| Ação | Trabalho adicionado |
|---|---:|
| Mover uma célula | 1 |
| Coletar um recurso | 1 |
| Construir uma casa | 10 |
| Criar uma ordem de compra ou venda | 0,25 |
| Não fazer nada | 0 |

Mover-se para uma célula com um recurso normalmente acrescenta duas unidades: uma
pelo movimento e outra pela coleta. O trabalho não aparece diretamente na função
do planner, mas reduz a utilidade dos trabalhadores e influencia suas decisões de
produção e comércio.

Com essas definições, o planner combina produtividade e igualdade:

$$
W = P E
$$

A recompensa do planner em cada passo é a variação desse bem-estar:

$$
r_t^{\mathrm{planner}} = W_t - W_{t-1}
$$

| Participante | Objetivo |
|---|---|
| Trabalhador `i` | Maximizar sua utilidade esperada de moedas e trabalho |
| Planner | Maximizar bem-estar esperado de produtividade e igualdade |

O desafio nasce da interação: uma taxa redistribui renda, mas também altera os
incentivos e a trajetória escolhida pelos trabalhadores.

## Curva teórica produzida

O exemplo avalia 501 níveis de trabalho entre 0 e 1.000 para habilidades 10, 15, 20
e 30. Uma estrela marca o máximo discreto de cada curva. Habilidade maior aumenta a
renda por unidade de trabalho e tende a deslocar o ponto ótimo para mais trabalho e
maior utilidade. Isso ilustra o mecanismo alterado pela tributação: reduzir o retorno
líquido pode modificar o esforço escolhido.

## Fluxo de execução

```mermaid
flowchart TD
    A[main.py recebe --example] --> B[Consulta EXAMPLES]
    B --> C[Importa o pacote do tutorial]
    C --> D[run define seed 42]
    D --> E[Calcula curvas de utilidade]
    E --> F[Cria o cenário Foundation]
    F --> G[Instala Build, mercado, Gather e imposto]
    G --> H[env.reset]
    H --> I[Inicializa mundo, trabalhadores e planner]
    I --> J[Produz observações e máscaras]
    J --> K[Imprime estados, habilidades e ações]
    K --> L{output_dir?}
    L -- sim --> M[Salva utility_by_skill.png]
    L -- não --> N{show_plots?}
    M --> N
    N -- sim --> O[Exibe Matplotlib]
    N -- não --> P[Fecha figuras]
```

O fluxo termina após a inspeção. Não ocorre o ciclo
`observar -> agir -> transicionar -> recompensar`, pois não há `env.step()`.

## Dinâmica de um episódio treinável

```mermaid
sequenceDiagram
    participant P as Planner
    participant W as Trabalhadores
    participant E as Ambiente
    E->>P: observação fiscal e máscara
    E->>W: economia, taxas e máscaras
    P->>E: alíquotas no início do período
    loop passos do período
        W->>E: movimento, ordem ou construção
        E->>E: atualiza recursos, renda e trabalho
        E-->>W: variação de utilidade
    end
    E->>E: recolhe impostos e redistribui
    E-->>P: variação de bem-estar
```

Esse diagrama explica o ambiente preparado pelo tutorial, não uma trajetória
realmente executada pelo script.

## Saídas e visualizações

O script imprime trabalhadores, estado inicial, chaves das observações, pagamentos
por casa, planner e dimensões dos espaços de ação. Também mostra a figura de
utilidade e pode salvar `utility_by_skill.png`.

Não existem mapas sequenciais porque não há trajetória: depois de `reset()`, há
somente o estado inicial. Mapas em `t=0`, `t=250` e outros instantes exigiriam
uma política, chamadas repetidas a `env.step()` e dense logging.

## Reprodutibilidade

`run()` usa `seed=42` para `random` e NumPy antes de criar o ambiente. Isso
estabiliza a amostragem e permutação de habilidades. Se forem adicionadas políticas
ou bibliotecas com outras fontes de aleatoriedade, suas seeds também precisarão ser
configuradas.

## Limitações

- Criar o ambiente não demonstra que uma política tributária seja ótima.
- Habilidades são abstrações produtivas, não estimativas de pessoas reais.
- A grade e o mercado representam uma economia experimental simplificada.
- A função de bem-estar incorpora uma escolha normativa.
- O exemplo não reproduz as comparações do artigo, que dependem de treinamento e
  checkpoints não incluídos no notebook executável.

## Como executar

```powershell
uv run python main.py --example optimal_taxation_theory_and_simulation
```

Para salvar o gráfico sem abrir uma janela:

```powershell
uv run python -c "from pathlib import Path; from src.official_examples.optimal_taxation_theory_and_simulation import run; run(show_plots=False, output_dir=Path('src/official_examples/optimal_taxation_theory_and_simulation/assets'))"
```

## Arquivos relacionados

- `example.py`: fórmulas, configuração e fluxo executável;
- `__init__.py`: exporta `run()`;
- `../__init__.py`: catálogo utilizado pelo `main.py`;
- `../../../main.py`: entrada e seleção via `--example`.

## Referências

- [Tutorial oficial](https://github.com/salesforce/ai-economist/blob/master/tutorials/optimal_taxation_theory_and_simulation.ipynb)
- [Artigo The AI Economist](https://arxiv.org/abs/2004.13332)
- [Código do PeriodicBracketTax](https://github.com/salesforce/ai-economist/blob/master/ai_economist/foundation/components/redistribution.py)
