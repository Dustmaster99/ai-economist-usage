# `dqn-variable-builder-market-20261130-003910`

## Resumo executivo

Este experimento treinou uma DQN construtora com mercado variável a partir do
checkpoint alimentar seguro `dqn-food-build-finetune-20261129-052932`. A
transferência foi bem-sucedida: durante os primeiros 500 episódios, somente as
quatro saídas novas de compra e venda receberam gradientes, e a rede encontrou
uma política economicamente melhor sem sacrificar sobrevivência.

O melhor resultado foi `policy_best_safe_utility.pt`, selecionado no episódio
299. Em 200 seeds independentes, ele apresentou 96,25% de sobrevivência por
agente, 93% de mundos com os dois agentes sem fome, 0,7525 step médio de fome e
utilidade média de −26,738. O indicador econômico aumentou de 76,2 na baseline
periódica para 95,43 na avaliação independente do checkpoint.

A liberação da cabeça completa no episódio 500 não trouxe benefício adicional:
a atividade econômica aumentou, mas a sobrevivência caiu. A CNN foi liberada no
episódio 1.000, quando a regressão já estava estabelecida. O treinamento terminou
no episódio 1.049 após cinco avaliações abaixo do piso de segurança.

## Configuração relevante

| Item | Valor |
|---|---:|
| Agentes compartilhando a DQN | 2 |
| Mundo | 20 × 20 |
| Duração do episódio | 500 steps |
| Episódios máximos | 5.000 |
| Último episódio | 1.049 |
| Comida inicial | 30 por agente |
| Consumo | 5 a cada 50 steps |
| Penalidade por step em fome | 20 |
| Peso preventivo da reserva | 4 |
| Peso do patrimônio contábil | 0,05 |
| `reward_scale` | 0,05 |
| `gamma` | 0,99 |
| Retorno n-step | 30 |
| Replay buffer | 100.000 transições |
| Batch | 128 |
| Rede-alvo | sincronização a cada 1.000 atualizações |
| Avaliação periódica | 100 seeds a cada 50 episódios |
| Avaliação final | 200 seeds independentes |
| Exploração | ε de 0,10 até 0,01 |

## Função objetivo

O construtor utiliza patrimônio pelo custo histórico:

```math
B_t=c_t+C_{w,t}+C_{s,t},
```

em que $c_t$ representa moedas e $C_{w,t}$ e $C_{s,t}$ representam o custo
contábil da madeira e da pedra ainda no inventário. A função acumulada preserva
as penalidades de fome e reserva preventiva:

```math
J_t=0{,}05B_t-S_t-R_t,
\qquad r_t=J_t-J_{t-1}.
```

A recompensa entregue ao otimizador ainda é multiplicada por
`reward_scale = 0.05`. Oscilações de cotação não geram recompensa por si só. A
construção aumenta moedas, enquanto compras e vendas alteram o patrimônio pelo
custo efetivamente registrado.

## Inicialização e fases do treinamento

As quatro ações novas foram inicializadas de forma conservadora:

```math
Q_{nova}(s)=Q_{NO-OP}(s)-1.
```

| Fase | Episódios | Parâmetros treináveis | Learning rate |
|---|---:|---|---:|
| adaptação ao mercado | 0–499 | somente `BuyWood`, `BuyStone`, `SellWood` e `SellStone` | `1e-5` |
| integração | 500–999 | cabeça DQN completa; CNN congelada | `3e-6` |
| ajuste global | 1.000–1.049 | cabeça DQN e CNN | `3e-6` |

Na primeira fase, navegação, coleta, construção e representação espacial
permaneceram iguais ao checkpoint seguro. O mercado pôde ser aprendido sem
reescrever imediatamente os Q-values responsáveis pela alimentação.

## Seleção dos checkpoints

As avaliações periódicas encontraram:

| Checkpoint | Episódio de seleção | Observação |
|---|---:|---|
| `policy_best_survival.pt` | 249 | maior sobrevivência no banco periódico |
| `policy_best_safe_utility.pt` | 299 | maior utilidade entre políticas seguras |
| `policy_best_utility.pt` | 299 | mesmo checkpoint da utilidade segura |
| `policy_best_mean_starvation.pt` | 399 | menor fome no banco periódico |

No episódio 299, a avaliação periódica apresentou 96% de sobrevivência, 93% de
sobrevivência conjunta, 0,82 step médio de fome e utilidade −28,576. O resultado
foi obtido enquanto todos os pesos antigos ainda estavam congelados.

## Sobrevivência e fome

![Sobrevivência e fome](analysis_images/survival_and_starvation.png)

As faixas coloridas representam as três fases. A sobrevivência permaneceu perto
de 95% durante a fase restrita. Logo após liberar a cabeça, caiu para 76,5% na
avaliação do episódio 599. A recuperação observada perto do episódio 749 não se
sustentou, e as cinco últimas avaliações acionaram a parada de segurança.

| Janela | Sobrevivência nos episódios | Fome média |
|---|---:|---:|
| saídas novas, 0–499 | **94,10%** | **1,039** |
| cabeça completa, 500–999 | 83,00% | 4,687 |
| CNN liberada, 1.000–1.049 | 74,00% | 4,890 |

## Evolução da utilidade

![Utilidade em janela temporal](analysis_images/utility_rolling.png)

A linha principal é uma média móvel de 50 episódios. A utilidade próxima de zero
indica episódios sem fome relevante e com resultado econômico positivo. A janela
melhor e mais estável ocorreu antes do episódio 500. Depois da liberação da
cabeça, a variância e a magnitude das penalidades cresceram, acompanhando a queda
de sobrevivência nas avaliações fixas.

## Fatores econômicos

![Fatores econômicos](analysis_images/economic_factors.png)

| Janela | Moedas/agente | Casas | Compras de mercado |
|---|---:|---:|---:|
| saídas novas, 0–499 | 75,30 | 15,70 | 48,99 |
| cabeça completa, 500–999 | **80,65** | 18,75 | 74,55 |
| CNN liberada, 1.000–1.049 | 79,23 | **19,12** | 72,14 |

O aumento de construções e compras após o episódio 500 não compensou a piora da
fome. Todas as casas tiveram margem positiva, com margem média próxima de seis,
porque o pagamento de construção é superior ao custo máximo possível dos
insumos. Assim, este currículo ensinou a completar insumos e construir, mas não
exigiu decidir se uma casa específica era economicamente inviável.

## Frequência das ações

![Frequência das ações](analysis_images/action_frequencies.png)

| Janela | NO-OP | Build | Trade | Gather |
|---|---:|---:|---:|---:|
| saídas novas, 0–499 | 7,31% | 1,57% | 4,90% | **86,22%** |
| cabeça completa, 500–999 | 7,79% | 1,88% | 7,46% | 82,88% |
| CNN liberada, 1.000–1.049 | 9,06% | 1,91% | 7,22% | 81,81% |

O checkpoint seguro utiliza mercado como complemento da construção. Depois da
liberação, o crescimento de `Trade` e `Build` deslocou parte das ações de coleta,
criando o conflito observado com a sobrevivência.

## Erro de treinamento

![Erro de treinamento](analysis_images/training_error.png)

| Janela | Huber | Erro TD | Norma do gradiente |
|---|---:|---:|---:|
| saídas novas, 0–499 | **0,199** | **0,391** | **0,114** |
| cabeça completa, 500–999 | 0,514 | 0,670 | 15,960 |
| CNN liberada, 1.000–1.049 | 0,426 | 0,578 | 16,321 |

Não houve `NaN` ou explosão numérica. A mudança de escala do gradiente ocorre
porque a primeira fase atualiza apenas quatro linhas da saída. Ao liberar a
cabeça, muitas camadas passam a receber gradientes, e os targets incluem
trajetórias mais distintas. A regressão é comportamental, não uma falha numérica.

## Avaliação final em 200 seeds independentes

![Avaliação final](analysis_images/final_evaluation.png)

| Política | Sobrevivência | Conjunta | Fome média | Pior caso | Utilidade | Indicador econômico |
|---|---:|---:|---:|---:|---:|---:|
| `policy_final.pt` | 69,25% | 53,0% | 8,5175 | 151 | −335,286 | 110,88 |
| `policy_best_survival.pt` | 95,50% | 92,0% | 1,0100 | **52** | −33,936 | 90,63 |
| `policy_best_mean_starvation.pt` | 95,50% | 92,0% | 0,7550 | 53 | −28,665 | 90,94 |
| `policy_best_utility.pt` | **96,25%** | **93,0%** | **0,7525** | 101 | **−26,738** | **95,43** |
| `policy_best_safe_utility.pt` | **96,25%** | **93,0%** | **0,7525** | 101 | **−26,738** | **95,43** |

O checkpoint final tem maior indicador econômico, mas falha no objetivo
lexicográfico: o ganho não compensa a queda de sobrevivência. Entre as políticas
seguras, `policy_best_safe_utility.pt` oferece o melhor equilíbrio e foi reservado
como política construtora da futura população mista.

## Estratégia aprendida

A política selecionada pode ser resumida assim:

1. priorizar movimento e coleta, principalmente comida;
2. coletar madeira e pedra disponíveis no mapa;
3. comprar apenas os insumos ausentes para completar a próxima casa;
4. construir e receber moedas;
5. vender somente excedentes coletados, preservando a reserva de construção;
6. nunca comprar recursos para revenda especulativa.

O construtor está pronto para uma simulação conjunta. A principal limitação é que
todas as construções ainda são lucrativas na faixa de preços usada; sensibilidade
real à margem deverá ser introduzida em um currículo posterior.

## Integração com `mixed_policy_evaluation`

O placeholder do construtor foi atualizado para:

```yaml
policies:
  builder:
    checkpoint_path: src/experiments/artifacts/dqn-variable-builder-market-20261130-003910/policy_best_safe_utility.pt
```

O checkpoint especulador continua em HOLD. A avaliação mista só deve ser iniciada
quando existir um `policy_best_safe_trading_profit.pt` aprovado.

## Artefatos

- `policy_best_safe_utility.pt`: checkpoint recomendado;
- `final_evaluation_200_seeds.csv`: generalização independente;
- `training_metrics.csv`: métricas por episódio;
- `evaluation_metrics.csv`: avaliações periódicas extraídas do MLflow;
- `analysis_images/`: gráficos deste relatório;
- `generate_analysis.py`: geração reprodutível dos gráficos.
