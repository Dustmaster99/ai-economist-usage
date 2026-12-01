# dqn-fixed-market

Este currículo acrescenta um mercado simples de madeira e pedra ao cenário de
sobrevivência e construção. O mercado possui preços fixos, quantidade unitária e
estoque central finito. Não há negociação de comida, livro de ordens ou escolha de
preço.

## Ações

| Índice | Ação |
|---:|---|
| 0 | `NO-OP` |
| 1–4 | movimentos e coleta |
| 5 | `Build` |
| 6 | `BuyWood` |
| 7 | `SellWood` |
| 8 | `BuyStone` |
| 9 | `SellStone` |

Cada ação de mercado movimenta uma unidade. Os preços iniciais são:

```yaml
wood_price: 1
stone_price: 1
```

Uma venda transfere o recurso do agente para o estoque central e paga moedas. Uma
compra transfere o recurso do estoque central para o agente e cobra moedas. O mercado
começa sem recursos, de modo que toda madeira e pedra comprada precisa ter sido
coletada e vendida anteriormente.

Cada agente começa com quatro moedas. Vendas somente são permitidas sobre o excedente
além dos dois recursos reservados para uma casa. Todas as ações de mercado são
mascaradas quando o inventário de comida não cobre o próximo consumo.

## Patrimônio e recompensa

O valor econômico não é apenas o saldo em moedas. Madeira e pedra são marcadas pelos
mesmos preços fixos do mercado:

```math
W_t=c_t+p_w\,wood_t+p_s\,stone_t.
```

| Símbolo | Significado |
|---|---|
| $c_t$ | moedas do agente |
| $p_w$ | preço fixo da madeira |
| $wood_t$ | madeira no inventário |
| $p_s$ | preço fixo da pedra |
| $stone_t$ | pedra no inventário |

A função objetivo preserva as penalidades alimentares:

```math
J_t=\alpha W_t-PH_t-\lambda\sum_{j=1}^{t}w(\tau_j)d_j.
```

O ambiente fornece a diferença $r_t=J_t-J_{t-1}$. Comprar ou vender pelo preço justo
não altera $W_t$: apenas muda a composição do patrimônio. O ganho econômico ocorre
quando quatro recursos avaliados em quatro moedas são convertidos por `Build` em uma
casa que paga dez moedas.

## Observação

Os 11 mapas do cenário anterior permanecem inalterados. O vetor escalar cresce de 10
para 16 features:

| Feature nova | Significado |
|---|---|
| `market_wood_stock_ratio` | madeira disponível no mercado, normalizada |
| `market_stone_stock_ratio` | pedra disponível no mercado, normalizada |
| `can_buy_wood` | há madeira no mercado e moedas suficientes |
| `can_sell_wood` | existe madeira vendável além da reserva |
| `can_buy_stone` | há pedra no mercado e moedas suficientes |
| `can_sell_stone` | existe pedra vendável além da reserva |

A CNN continua produzindo 128 valores latentes. A cabeça DQN recebe:

```math
128+16=144\text{ valores}.
```

A observação completa antes da CNN possui:

```math
11\times20\times20+16=4.416\text{ valores}.
```

## Transferência e estratégia de treinamento

O checkpoint inicial é `policy_best_survival.pt` da run
`dqn-food-build-finetune-20261129-052932`. Na transferência parcial:

- os 11 canais e todo o encoder convolucional são copiados;
- as 10 features escalares antigas mantêm seus pesos;
- as seis conexões escalares novas começam em zero;
- os seis Q-values antigos são copiados;
- os quatro Q-values do mercado começam conservadores.

O encoder fica congelado por 500 episódios porque nenhum mapa mudou. Nesse período,
a cabeça aprende a interpretar o estado do mercado e as novas ações. Depois, toda a
rede é liberada com learning rate `2e-6`.

A exploração é balanceada entre `NO-OP`, `Gather`, `Build` e `Trade`; somente depois
de escolher `Trade` é sorteada uma das quatro operações. O checkpoint econômico
seguro exige sobrevivência por agente de 85% e sobrevivência conjunta de 75%. Se a
sobrevivência permanecer abaixo de 80% por cinco avaliações, o treinamento termina
preservando a política anterior.

## Execução

```powershell
.venv\Scripts\python.exe -m src.env.dqn_fixed_market.train `
  --config src/env/dqn_fixed_market/config.yaml
```

