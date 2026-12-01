# `shared-dqn-20261126-210227`

## Resumo executivo

Este experimento treinou uma DQN compartilhada por dois agentes, priorizando a sobrevivência e, somente depois, a utilidade econômica. O treinamento foi encerrado por *early stopping* no episódio **6.024**, após 40 avaliações consecutivas sem melhora em nenhum dos dois critérios de seleção.

O treinamento produziu aprendizado real, mas ainda não encontrou uma política robusta capaz de zerar a fome:

- a menor fome média no banco periódico foi **129,2 passos por agente-episódio**, no episódio 4.074;
- a maior taxa periódica de sobrevivência foi **10%**, no episódio 5.024;
- nenhum mundo do banco periódico terminou com os dois agentes sem fome;
- nas **100 seeds independentes**, nenhum checkpoint apresentou sobrevivência robusta;
- entre os três checkpoints, `policy_best_survival.pt` generalizou melhor quanto à fome média: **163,945 passos**, contra 168,845 do melhor por fome e 182,195 da política final.

Portanto, a política aprendeu a buscar mais comida e a reduzir parcialmente a exposição à fome, mas o resultado de 10% observado durante a seleção não se sustentou em mundos novos.

## Configuração relevante

| Item | Valor |
|---|---:|
| Agentes | 2 |
| Mundo | 20 × 20 |
| Duração do episódio | 500 passos |
| Episódios máximos | 10.000 |
| Episódio efetivamente concluído | 6.024 |
| Comida inicial | 20 por agente |
| Consumo | 5 unidades a cada 50 passos |
| Penalidade por passo com fome | 20 |
| Peso preventivo de reserva | 4 |
| Horizonte de aviso | 25 passos |
| Cobertura inicial de comida | 0,15 |
| Taxa de regeneração de comida | 0,03 |
| `isoelastic_eta` | 0,35 |
| Custo de trabalho | 0,21 |
| Escala da recompensa | 0,05 |
| `gamma` | 0,99 |
| Retorno n-step | 20 passos |
| *Learning rate* | 0,0001 |
| Replay buffer | 100.000 transições |
| Batch | 128 |
| Sincronização da rede-alvo | 1.000 atualizações |
| Exploração | ε de 0,70 até 0,05; grupos balanceados |
| Avaliação periódica | 10 seeds fixas a cada 25 episódios |
| Avaliação final | 100 seeds independentes |
| Paciência do *early stopping* | 40 avaliações = 1.000 episódios |

A venda de comida era bloqueada quando o inventário ficava abaixo da reserva de segurança correspondente ao próximo consumo.

## Objetivo e recompensa

A prioridade pretendida é lexicográfica:

1. reduzir a fome e maximizar a sobrevivência;
2. depois, maximizar a utilidade econômica.

A utilidade econômica do trabalhador segue a forma isoelástica:

```math
U_t^{econ}=
\frac{c_t^{1-\eta}-1}{1-\eta}-k\,l_t,
```

em que `c` representa moedas, `l` representa trabalho acumulado, `η` controla a curvatura da utilidade do consumo e `k` é o custo do trabalho.

O ambiente acrescenta:

- uma penalidade recorrente enquanto o agente está sem comida;
- uma penalidade preventiva quando a reserva não cobre adequadamente o próximo consumo;
- maior urgência preventiva quanto mais próximo estiver o instante de consumo.

A recompensa usada pela DQN é a variação do objetivo entre estados consecutivos, multiplicada por `reward_scale = 0,05`. Essa escala altera a magnitude numérica dos *targets*, mas não muda qual trajetória é preferida.

## Seleção das políticas

Foram mantidos dois checkpoints com critérios diferentes:

- `policy_best_survival.pt`: prioriza a taxa de sobrevivência; em caso de empate, considera fome média, pior caso e utilidade;
- `policy_best_mean_starvation.pt`: prioriza a menor fome média; em caso de empate, considera pior caso, sobrevivência e utilidade.

![Seleção das políticas](analysis_images/policy_selection.png)

| Checkpoint | Episódio | Sobrevivência periódica | Fome média | Pior agente-episódio | Comida coletada média |
|---|---:|---:|---:|---:|---:|
| Melhor fome média | 4.074 | 0% | **129,2** | 235 | 14,5 |
| Melhor sobrevivência | 5.024 | **10%** | 145,0 | 236 | 13,8 |
| Última avaliação | 6.024 | 0% | 167,6 | 308 | 11,4 |

Como cada avaliação periódica contém 10 episódios e 2 agentes, há 20 observações agente-episódio. Assim, a taxa de 10% corresponde a apenas **2 sobrevivências em 20 casos**. Isso explica por que essa melhora deve ser confirmada em um banco muito maior antes de ser considerada estável.

## Evolução da sobrevivência e da fome

![Sobrevivência e fome](analysis_images/survival_and_starvation.png)

| Faixa de treinamento | Avaliações | Melhor sobrevivência | Fome média das avaliações | Menor fome média | Menor pior caso |
|---|---:|---:|---:|---:|---:|
| 0–999 | 40 | 0% | 193,11 | 152,05 | 227 |
| 1.000–2.499 | 60 | 5% | 175,67 | 133,75 | **216** |
| 2.500–3.999 | 60 | 5% | 174,38 | 132,50 | 223 |
| 4.000–5.024 | 41 | **10%** | **173,75** | **129,20** | 235 |
| 5.025–6.024 | 40 | 0% | 178,43 | 148,85 | 239 |

Há três fases visíveis:

1. forte redução inicial da fome média;
2. melhora mais lenta até aproximadamente o episódio 4.000;
3. oscilação e regressão após os melhores checkpoints.

O agente aprendeu algo útil, porque a fome média caiu de aproximadamente 193 para 174 passos nas avaliações intermediárias. Entretanto, o pior caso não melhorou junto: seu mínimo ocorreu antes, entre os episódios 1.000 e 2.499. Isso indica uma política que ajuda alguns agentes ou mundos, mas ainda falha severamente em outros.

## Cenários terminais

![Cenários terminais](analysis_images/terminal_scenarios.png)

O gráfico separa os mundos de avaliação em três resultados: nenhum agente sobrevive, apenas um sobrevive ou ambos sobrevivem. A maior parte dos episódios permanece na primeira categoria. O experimento não encontrou um cenário periódico em que os dois agentes atravessassem todo o episódio sem fome.

Abaixo está a sequência visual mais tardia capturada, no episódio 5.000. Não existe sequência do episódio 10.000 porque o treinamento parou antecipadamente no episódio 6.024.

![Sequência do episódio 5.000](episode_frames/meio_sequence.png)

## Evolução da utilidade

![Utilidade com janela temporal](analysis_images/utility_rolling.png)

A linha suavizada usa uma janela temporal para tornar visível a tendência em meio à grande variação causada pela aleatoriedade dos mundos e pela exploração. A utilidade continua fortemente negativa porque cada passo com fome acumula penalidade. Portanto, neste experimento, uma utilidade menos negativa geralmente significa menor exposição à fome, mas também contém os efeitos de moedas e trabalho.

O crescimento da variância e a piora perto do final são coerentes com a regressão observada nas avaliações periódicas. A política final, por isso, não é necessariamente a melhor política produzida durante o treinamento.

## Erro de treinamento

![Erro e gradiente](analysis_images/training_error.png)

A perda de Huber, o erro TD e a norma do gradiente permaneceram finitos; não há sinal de explosão numérica ou `NaN`. O problema principal, portanto, não parece ser uma falha numérica do otimizador. A oscilação decorre mais provavelmente de:

- *targets* não estacionários em um ambiente multiagente;
- recompensa atrasada, apesar do retorno de 20 passos;
- grande espaço de ações e estados;
- diferentes configurações do mundo levando a trajetórias de sobrevivência muito distintas;
- conflito entre alcançar comida, negociar, trabalhar e preservar a reserva.

## Frequência dos grupos de ação

![Frequência dos grupos de ação](analysis_images/action_frequencies.png)

Comparando aproximadamente os 100 primeiros e os 100 últimos episódios:

| Grupo | Início | Final |
|---|---:|---:|
| NO-OP | 27,15% | 25,52% |
| Build | 0,71% | 0,36% |
| Trade | 35,01% | 30,70% |
| Gather | 37,13% | **43,42%** |

A mudança mais clara foi o aumento de `Gather`, acompanhado da redução de ações de mercado e construção. Dentro de `Trade`, `BuyFood` caiu de aproximadamente 6,22% para 5,23% das ações, enquanto `SellFood` caiu de 4,70% para 4,08%. Isso sugere que a principal adaptação foi coletar mais diretamente, e não construir uma estratégia comercial confiável de abastecimento.

Ainda assim, cerca de um quarto das ações permaneceu como NO-OP e quase um terço como mercado. Como a sobrevivência continuou baixa, existe espaço para simplificar ou hierarquizar o espaço de ações durante a fase de aprendizado de sobrevivência.

## Avaliação final em 100 seeds independentes

![Avaliação final dos checkpoints](analysis_images/final_evaluation.png)

| Política | Sobrevivência por agente-episódio | Mundos com ambos vivos | Fome média | Pior caso | Comida coletada | Utilidade média |
|---|---:|---:|---:|---:|---:|---:|
| `policy_best_survival.pt` | 0% | 0% | **163,945** | 305 | **11,980** | **−4.265,372** |
| `policy_best_mean_starvation.pt` | 0% | 0% | 168,845 | **304** | 11,315 | −4.365,984 |
| `policy_final.pt` | 1% | 0% | 182,195 | 308 | 9,720 | −4.713,167 |

O único sobrevivente da política final corresponde a 1 entre 200 agente-episódios e não foi acompanhado por nenhum mundo com sobrevivência conjunta. Isso não constitui uma política robusta.

Embora o checkpoint chamado `best_mean_starvation` tenha vencido no banco fixo de seleção, `best_survival` obteve menor fome média nas 100 seeds novas. Essa inversão é evidência de variância e adaptação ao pequeno banco periódico. Para uso posterior com o objetivo atual, `policy_best_survival.pt` é o melhor dos três checkpoints avaliados, mas ainda deve ser tratado como ponto de partida, não como solução final.

## O que foi aprendido

A estratégia aprendida pode ser resumida assim:

1. aumentar a frequência de coleta;
2. coletar, em média, mais comida do que no início do treinamento;
3. reduzir parcialmente os períodos de fome;
4. usar menos construção e um pouco menos de mercado;
5. evitar parte das vendas perigosas por meio da máscara de segurança.

O que **não** foi aprendido de forma confiável:

- manter estoque suficiente durante todo o episódio;
- coordenar os dois agentes para que ambos sobrevivam;
- generalizar os raros casos de sobrevivência para novas seeds;
- impedir regressão depois do melhor checkpoint.

## Diagnóstico

O treinamento estava melhorando até a região dos episódios 4.000–5.000, mas já mostrava um platô ruidoso. O *early stopping* se comportou como planejado:

- a melhora por fome média no episódio 4.074 reiniciou a paciência;
- a melhora de sobrevivência no episódio 5.024 reiniciou novamente a paciência;
- após mais 40 avaliações, o treinamento terminou no episódio 6.024.

Remover apenas o *early stopping* provavelmente aumentaria o custo computacional sem garantir progresso. O limitante principal é a dificuldade de aprender uma política de sobrevivência robusta com a recompensa e o espaço de ações atuais, e não a duração máxima de 10.000 episódios.

## Próximos passos recomendados

Na ordem de maior impacto esperado:

1. treinar em currículo: primeiro apenas coleta e sobrevivência; depois liberar mercado; por último adicionar utilidade econômica e trabalho;
2. selecionar checkpoints usando um banco periódico maior, ou alternar subconjuntos de seeds, para reduzir adaptação às 10 seeds fixas;
3. usar uma regra de sucesso realmente lexicográfica: fome média e pior caso antes da utilidade enquanto a sobrevivência conjunta for zero;
4. reduzir temporariamente o espaço de ações de mercado durante a fase de sobrevivência;
5. manter `policy_best_survival.pt` como inicialização do próximo estágio, em vez de `policy_final.pt`;
6. somente depois comparar arquiteturas com encoder convolucional ou algoritmos diferentes.

## Artefatos

- `policy_best_survival.pt`: checkpoint selecionado por sobrevivência;
- `policy_best_mean_starvation.pt`: checkpoint selecionado por fome média;
- `policy_final.pt`: pesos ao encerrar o treinamento;
- `training_metrics.csv`: métricas por episódio;
- `evaluation_metrics.csv`: avaliações periódicas extraídas do MLflow;
- `final_evaluation_100_seeds.csv`: avaliação independente dos três checkpoints;
- `action_analysis/action_group_frequencies.csv`: ações por episódio e agente;
- `analysis_images/`: gráficos utilizados neste relatório;
- `generate_analysis.py`: script reprodutível que gera os gráficos.

## Conclusão

O experimento não colapsou para inatividade como os treinamentos iniciais: a política passou a coletar mais e reduziu a fome média. Contudo, também não resolveu o objetivo principal. A sobrevivência de 10% observada no pequeno banco periódico foi rara e não generalizou às 100 seeds independentes. O resultado deve ser interpretado como uma etapa intermediária útil para um treinamento curricular, e não como uma política ótima de sobrevivência.
