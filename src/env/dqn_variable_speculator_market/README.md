# dqn-variable-speculator-market

Este ambiente treina uma política especializada em **comprar barato, manter uma
posição e vender mais caro**. Ele é compatível com
`dqn-variable-builder-market`, mas remove os incentivos de construção durante
este currículo.

## Arquitetura da política

![Arquitetura da DQN convolucional com adaptador econômico exclusivo](assets/economic-adapter-architecture.png)

Em azul está a política herdada de sobrevivência: os mapas passam pela CNN e o
vetor completo entra na cabeça DQN compartilhada. Em verde está o novo caminho
econômico, que lê somente as 18 features de mercado e produz quatro correções
residuais para `BuyWood`, `BuyStone`, `SellWood` e `SellStone`. Durante a fase
protegida, o gradiente atualiza apenas esse adaptador; a CNN, o caminho alimentar
e os Q-values das ações antigas permanecem congelados.

As correções econômicas não substituem os valores herdados. Elas são somadas às
quatro saídas de mercado, enquanto as saídas de índices 0 a 5 permanecem iguais
às produzidas pela cabeça compartilhada. Isso permite aprender negociação sem
destruir imediatamente a navegação, a coleta de comida e a sobrevivência já
presentes no checkpoint inicial.

## Compatibilidade com o construtor

Os dois ambientes possuem:

- os mesmos 11 mapas espaciais, na mesma ordem;
- os mesmos 28 escalares, na mesma ordem;
- a mesma CNN e o mesmo MLP;
- os mesmos índices para `NO-OP`, movimentos, `Build`, `BuyWood` e `BuyStone`.

O especulador acrescenta `SellWood` e `SellStone` ao final da saída da rede:

| Índice | Ação |
|---:|---|
| 0 | `NO-OP` |
| 1–4 | movimento/coleta |
| 5 | `Build`, sempre mascarada neste currículo |
| 6 | `BuyWood` |
| 7 | `BuyStone` |
| 8 | `SellWood` |
| 9 | `SellStone` |

Essa organização permite transferência parcial entre as políticas e facilita um
ambiente futuro com uma população mista de construtores e especuladores.

## Como o cenário isola a especulação

- Madeira e pedra não aparecem efetivamente no mapa e não regeneram. O YAML usa
  uma cobertura residual inferior a uma célula apenas porque o cenário-base exige
  um número estritamente positivo.
- O componente `Gather` aceita `collectible_resources` e mantém suas ações e
  máscaras de movimento; neste currículo coleta exclusivamente `Food`. Mesmo que madeira
  ou pedra apareça numa célula, o agente atravessa a região sem coletar ou remover
  o recurso. Ambientes futuros podem liberar esses recursos por configuração.
- `Build` continua ocupando o índice compatível, mas sua máscara é sempre falsa.
- Não é permitida venda a descoberto: só se vende o que está no inventário.
- Cada recurso possui um limite máximo de posição.
- Cada compra ou venda paga uma pequena taxa.
- Os preços são exógenos: um agente individual não consegue manipulá-los.

Portanto, lucro econômico só pode vir da diferença temporal entre o preço de
compra e o preço de venda.

## Preços

Cada preço segue o mesmo processo com reversão à média do ambiente construtor:

```math
p_{t+1}=\operatorname{clip}\left(
p_t+\kappa(\bar p-p_t)+\varepsilon_t,
p_{\min},p_{\max}
\right),
\qquad \varepsilon_t\sim\mathcal N(0,\sigma^2).
```

Como existe reversão à média, preços muito abaixo do fundamental tendem a subir e
preços muito acima tendem a cair. A rede precisa aprender essa regularidade sem
receber uma regra explícita de negociação.

Neste currículo, `volatility: 0.10` significa que o choque aleatório de cada
atualização é sorteado de uma normal centrada em zero com desvio-padrão de 0,10:

```math
\varepsilon_t\sim\mathcal N(0,0.10^2).
```

Com preço fundamental igual a 1, isso representa uma escala típica de 10% tanto
para cima quanto para baixo, e não uma variação fixa de 10%. Aproximadamente 68%
dos choques ficam entre -10% e +10%, e aproximadamente 95% entre -20% e +20%. A
reversão à média é somada ao choque, e o resultado final continua limitado por
`minimum_price` e `maximum_price`.

## Função objetivo

O patrimônio contábil preserva o custo histórico do estoque ainda não vendido:

```math
B_t=c_t+C_{w,t}+C_{s,t}.
```

A função acumulada é:

```math
J_t=\alpha B_t-S_t-R_t,
\qquad r_t=J_t-J_{t-1}.
```

$S_t$ continua sendo a penalidade acumulada de fome e $R_t$ continua sendo a
penalidade preventiva de reserva alimentar. A única troca em relação à versão
anterior é o patrimônio marcado a mercado por $B_t$. Uma oscilação de cotação
não gera recompensa enquanto o recurso permanece no inventário; o resultado
econômico é reconhecido quando ocorre a venda.

Em uma transação, a taxa é:

```math
fee=\phi\,p_t q.
```

Ela impede que compras e vendas repetidas sem vantagem esperada sejam gratuitas.
Neste currículo inicial, `transaction_fee_rate: 0.0` remove as taxas para que a
rede aprenda primeiro a relação comprar-baixo/vender-alto. Taxas positivas devem
ser reintroduzidas gradualmente em currículos posteriores.

## Features importantes

Além dos mapas e sinais alimentares, a política observa:

- preço corrente relativo ao fundamental;
- estoque disponível no mercado;
- validade das compras;
- quantidade mantida de cada recurso;
- custo histórico médio de aquisição;
- lucro não realizado pelo preço corrente;
- progresso do episódio e situação alimentar.

As features relacionadas à construção permanecem no vetor para manter
compatibilidade estrutural, embora `Build` esteja desativada neste currículo.

## Métricas

O MLflow recebe, entre outras:

- preço médio de compra e venda por recurso;
- quantidade de compras e vendas;
- lucro realizado;
- lucro não realizado;
- patrimônio contábil pelo custo histórico;
- patrimônio marcado a mercado apenas como diagnóstico;
- taxas de transação pagas;
- inventário e custo médio por recurso;
- sobrevivência e passos em fome.

Uma política especulativa útil deve apresentar preço médio de compra inferior ao
preço médio de venda, lucro líquido positivo após taxas e sobrevivência dentro do
limite configurado.

## Inicialização pela política de sobrevivência

O especulador também parte da melhor política `dqn-food-build`, pois aprender o
mercado não deve exigir reaprender navegação e alimentação:

```yaml
initialization:
  load_checkpoint: true
  allow_partial_transfer: true
  checkpoint_path: src/experiments/artifacts/dqn-food-build-finetune-20261129-052932/policy_best_survival.pt
```

O encoder fica inicialmente congelado. As novas ações econômicas são aprendidas
com exploração moderada, enquanto limites de sobrevivência e fome controlam a
seleção de checkpoints, o early stopping e a parada de segurança.

O ajuste é gradual e condicionado ao desempenho:

| Fase | Episódios | Parâmetros treináveis | Taxa de aprendizado |
|---|---:|---|---:|
| adaptação ao mercado | no mínimo 1.000 episódios | somente as quatro linhas de saída de compra e venda | `1e-5` |
| integração | após satisfazer os critérios por 3 avaliações | cabeça DQN completa; CNN ainda congelada | `3e-6` |
| ajuste global | pelo menos 500 episódios depois da cabeça e nunca antes do episódio 2.000 | cabeça DQN e encoder convolucional | `3e-6` |

Na primeira fase, as camadas compartilhadas e as linhas das ações antigas não
recebem atualização de gradiente. Assim, aprender mercado não altera diretamente
os Q-values que já sustentavam navegação, coleta e sobrevivência. A liberação
posterior permite integrar as decisões econômicas à política, usando passos
menores para reduzir esquecimento catastrófico. A cabeça só é liberada quando,
em três avaliações consecutivas, a sobrevivência é de pelo menos 90%, o lucro
realizado médio atinge o mínimo positivo do YAML e o preço líquido de venda
supera o custo líquido de compra incluindo as duas taxas.

Para que o congelamento não impeça a observação dos preços, existe um adaptador
econômico exclusivo:

```text
18 features econômicas
        ↓
MLP 18 → 64 → 64 → 4
        ↓
correções residuais em BuyWood, BuyStone, SellWood e SellStone
```

Sua última camada começa zerada. Portanto, no primeiro estado ele não altera a
inicialização `Q_nova = Q_NO-OP - 1`. Durante a fase protegida, somente esse MLP
recebe gradientes; CNN, caminho alimentar, cabeça compartilhada e seis ações
antigas permanecem exatamente congelados.

O checkpoint `policy_best_safe_trading_profit.pt` maximiza lucro realizado médio
somente entre políticas que também respeitam os limites configurados de
sobrevivência, fome e vantagem líquida de venda.

As quatro novas saídas começam como cópias da saída `NO-OP`, com uma margem
negativa configurável:

```math
Q_{nova}(s)=Q_{NO-OP}(s)-\delta,
\qquad \delta=1.0.
```

Isso preserva as decisões alimentares do checkpoint até que experiências de
mercado tornem alguma compra ou venda realmente preferível.

## Currículo econômico reforçado

Depois da primeira execução com o adaptador, o currículo passa a carregar
`policy_best_safe_utility.pt` da run `dqn-variable-speculator-market-20261130-124317`.
Essa política preserva a sobrevivência aprendida e continua o ajuste do caminho
econômico, em vez de reiniciar a partir do currículo de construção.

A exploração econômica possui um $\varepsilon_{mercado}$ independente. Assim, o
$\varepsilon$ geral pode permanecer baixo para não degradar alimentação e
navegação, enquanto compras e vendas continuam sendo experimentadas quando suas
máscaras são válidas. Negociação só é permitida com pelo menos 15 unidades de
comida.

O replay buffer também deixa de ser puramente uniforme. Cada batch tenta
reservar 40% das amostras para compras e 20% para vendas válidas, interpretadas
como encerramentos de posição. Quando ainda não existem transições suficientes
de uma categoria, as vagas restantes são completadas com experiências gerais.
Não há duplicação de uma mesma transição dentro do batch.

Durante esta etapa, cada agente pode manter no máximo duas unidades de madeira e
duas de pedra. O limite reduz o risco e simplifica o primeiro objetivo para
`comprar → esperar → vender`; ele deverá ser aumentado apenas depois que ciclos
lucrativos forem reproduzidos de forma consistente.

Uma venda com lucro recebe um pequeno bônus configurável, acumulado somente
quando o ciclo é efetivamente encerrado. Ao final do episódio, posições que
continuarem abertas recebem uma penalidade por unidade:

```math
r_t^{econ}=\Delta B_t
+\beta\,\mathbb{1}[\text{venda lucrativa}]
-\lambda L_T\,\mathbb{1}[t=T].
```

No primeiro currículo reforçado, $\beta=0{,}02$ e $\lambda=0{,}01$. O lucro
realizado continua sendo o critério econômico principal; o bônus apenas torna o
evento raro de completar corretamente um ciclo mais visível para a DQN.

O checkpoint de negociação segura passa a ser elegível com lucro realizado
médio de pelo menos 0,01. A cabeça compartilhada continua protegida até que o
lucro médio alcance 0,03 por três avaliações consecutivas, além dos requisitos
de sobrevivência e vantagem líquida de venda.

A política econômica segura só é elegível com pelo menos 90% de sobrevivência
por agente, 85% de episódios integralmente sem fome e no máximo 5 steps médios
de fome. Lucro econômico não pode compensar a violação desses limites.

Nesta fase, cada agente começa com 30 unidades de comida. Ele ainda precisa
coletar para cobrir o consumo total de 50, mas pode dedicar mais ações à descoberta
de ciclos de compra e venda.

## Execução

```powershell
.venv\Scripts\python.exe -m src.env.dqn_variable_speculator_market.train --config src/env/dqn_variable_speculator_market/config.yaml
```

