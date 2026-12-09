# dqn-variable-builder-market

O componente mantém o nome padrão `Gather` e habilita explicitamente
`collectible_resources: [Food, Wood, Stone]`. Isso torna esta configuração uma
referência para ambientes em que movimento sobre qualquer um dos três recursos
deve realizar a coleta automática.

Este ambiente treina dois construtores a decidir **quando comprar madeira ou pedra
para construir**, sob preços exógenos variáveis, sem oferecer uma estratégia de
especulação.

## O que impede a especulação

- O espaço de ações possui `NO-OP`, quatro movimentos/coletas, `Build`, compras
  e vendas de madeira e pedra.
- Recursos comprados não podem ser revendidos: seu único destino é a construção.
- A venda só é liberada para unidades coletadas acima da reserva necessária para
  uma casa.
- Uma compra só é válida enquanto faltar aquele recurso para **uma casa**. O
  agente não consegue formar um estoque comprado arbitrariamente grande.
- A riqueza é calculada pelo custo histórico, não pelo preço corrente. Uma alta
  do mercado não gera recompensa apenas porque o agente manteve um recurso.
- A sobrevivência alimentar continua tendo prioridade e compras são bloqueadas
  abaixo da reserva mínima de comida.

O agente ainda precisa aprender o momento da compra. Por padrão, uma compra com
margem projetada negativa não é mascarada: ela permanece como experiência ruim.
Se for desejada uma restrição rígida, use `block_unprofitable_purchases: true`.

## Dinâmica dos preços

Para cada recurso, o preço segue um processo com reversão à média:

```math
p_{t+1}=\operatorname{clip}\left(
p_t+\kappa(\bar p-p_t)+\varepsilon_t,
p_{\min},p_{\max}
\right),
\qquad \varepsilon_t\sim\mathcal N(0,\sigma^2).
```

| Símbolo | Configuração | Significado |
|---|---|---|
| $p_t$ | estado interno | preço corrente |
| $\bar p$ | `*_fundamental_price` | preço fundamental ao qual o processo retorna |
| $\kappa$ | `mean_reversion` | velocidade de retorno ao preço fundamental |
| $\sigma$ | `volatility` | intensidade dos choques aleatórios |
| $p_{\min},p_{\max}$ | `minimum_price`, `maximum_price` | limites dos preços |

Os preços não são escolhidos pelos agentes. Isso isola o aprendizado da decisão
de compra antes de introduzir um mercado estratégico.

## Função objetivo e custo contábil

A riqueza contábil é:

```math
W_t^{book}=c_t+B_{w,t}+B_{s,t},
```

em que $c_t$ são moedas e $B_{w,t},B_{s,t}$ são os valores contábeis dos
estoques. Um recurso comprado entra pelo preço efetivamente pago. Mudanças
posteriores no preço não alteram esse valor.

O objetivo acumulado usado para produzir a recompensa marginal é:

```math
J_t=\alpha W_t^{book}-S_t-R_t,
\qquad r_t=J_t-J_{t-1},
```

onde $S_t$ é a penalidade acumulada por fome e $R_t$ é a penalidade preventiva
por reserva alimentar insuficiente. Os pesos permanecem configuráveis no YAML.

Ao construir, o valor contábil dos insumos sai do estoque e o pagamento entra em
moedas. Assim, a variação econômica da construção é seu lucro realizado:

```math
\Delta W^{book}=z-C_{inputs}.
```

## Recursos coletados: custo zero ou preço fundamental fixo

O campo `collected_resource_valuation` aceita duas alternativas.

### `zero`

O recurso coletado entra no livro com custo zero.

**Vantagens**

- É a interpretação mais literal quando não há custo de trabalho ou de coleta.
- A margem da casa mostra somente o gasto monetário efetivo.
- Evita conceder recompensa imediata apenas por recolher madeira ou pedra.

**Desvantagens**

- Trata um recurso escasso como se não tivesse custo de oportunidade.
- Uma casa feita com recursos coletados parece ter margem igual ao pagamento
  inteiro, enquanto uma casa idêntica com recursos comprados parece muito menos
  lucrativa.
- Pode fazer o agente preferir longos deslocamentos para coletar mesmo quando uma
  compra barata seria economicamente melhor.

### `fundamental_price`

O recurso coletado entra pelo preço fundamental configurado, independentemente
do preço corrente.

**Vantagens**

- Reconhece o custo de oportunidade do material coletado.
- Torna comparáveis as casas feitas com recursos coletados e comprados.
- O valor não oscila com o mercado; portanto, não cria recompensa especulativa.
- Produz uma medida de margem mais conservadora e útil para decidir entre coletar,
  comprar e construir.

**Desvantagens**

- A coleta aumenta imediatamente a riqueza contábil, podendo incentivar acúmulo
  de recursos mesmo antes de construir.
- O preço fundamental é uma hipótese de modelagem e precisa ser calibrado.
- Se o custo real da coleta for quase zero, a margem econômica será subestimada.

Para este primeiro experimento, o padrão é `fundamental_price`: ele representa
melhor o custo de oportunidade sem usar o preço corrente. Se aparecer acúmulo de
materiais sem construção, `zero` é o teste de ablação mais importante.

## Observação

Os 11 mapas do cenário `dqn_food_build` são preservados. Ao vetor escalar base
são adicionados 18 sinais:

| Sinal | Interpretação |
|---|---|
| razões dos preços | preço corrente dividido pelo fundamental |
| estoques do mercado | disponibilidade externa normalizada |
| `can_buy_*` | validade corrente de cada compra |
| déficits de madeira/pedra | fração que falta para uma casa |
| custo dos itens faltantes | desembolso necessário agora |
| custo projetado total | custo contábil completo da próxima casa |
| margem projetada | pagamento menos custo projetado |
| construção lucrativa | indicador de margem positiva |
| quantidades compradas | parcela da próxima casa adquirida no mercado |
| custos médios | custo histórico médio de cada recurso em estoque |
| lucros não realizados | diferença entre preço corrente e custo do estoque |

Dimensões padrão: 11 mapas de $20\times20$, 28 escalares e 10 ações.

## Inicialização pela política de sobrevivência

O treinamento parte do melhor checkpoint alimentar/construtor já avaliado:

```yaml
initialization:
  load_checkpoint: true
  allow_partial_transfer: true
  checkpoint_path: src/experiments/artifacts/dqn-food-build-finetune-20261129-052932/policy_best_survival.pt
```

A transferência parcial preserva sobrevivência, navegação, mapas e ações antigas.
As novas entradas e saídas de mercado são inicializadas de forma conservadora.

Para toda nova ação de mercado, os pesos da saída `NO-OP` são copiados e o bias
recebe a margem configurada:

```math
Q_{nova}(s)=Q_{NO-OP}(s)-\delta.
```

O YAML usa `new_action_delta: 1.0`. Assim, nenhuma ação desconhecida domina a
política transferida antes de produzir evidência pelo replay buffer.

O treinamento econômico é liberado gradualmente:

| Fase | Episódios | Parâmetros treináveis | Taxa de aprendizado |
|---|---:|---|---:|
| adaptação ao mercado | 0–499 | somente as quatro linhas novas: `BuyWood`, `BuyStone`, `SellWood` e `SellStone` | `1e-5` |
| integração | 500–999 | cabeça DQN completa; CNN ainda congelada | `3e-6` |
| ajuste global | a partir de 1000 | cabeça DQN e encoder convolucional | `3e-6` |

Na primeira fase, as camadas compartilhadas e as linhas das ações antigas não
recebem gradientes. Isso impede que o aprendizado inicial de mercado altere
diretamente os Q-values responsáveis por navegação, coleta, construção já
conhecida e sobrevivência. A liberação posterior usa passos menores para reduzir
o esquecimento catastrófico.

Um checkpoint econômico só é elegível quando mantém sobrevivência mínima e fome
média abaixo do teto configurado. Violações mais graves e consecutivas acionam a
parada de segurança.

O teto de elegibilidade é `7.5` steps médios de fome. Ele foi calibrado após a
nova transferência produzir 90% de sobrevivência e 6,33 steps médios em 20 seeds.

Nesta primeira fase econômica, cada agente começa com 30 unidades de comida. Como
o consumo total do episódio é 50, ainda precisa coletar, mas dispõe de maior folga
para experimentar compra, venda e construção.

## Execução

```powershell
.venv\Scripts\python.exe -m src.env.dqn_variable_builder_market.train --config src/env/dqn_variable_builder_market/config.yaml
```

