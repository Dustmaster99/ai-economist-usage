# `conv-dqn-food-20261127-124624`

## Resumo executivo

Este experimento treinou uma DQN compartilhada por dois agentes com um encoder
convolucional para o mapa. O cenário contém somente comida e cinco ações: `NO-OP`
e quatro movimentos. A recompensa considera exclusivamente a falta de comida e o
risco preventivo de chegar ao próximo consumo com estoque insuficiente.

O treinamento terminou por *early stopping* no episódio **3.374**. A melhor política
foi encontrada no episódio **2.024** e generalizou para as 100 seeds independentes:

- **82,5%** dos agente-episódios terminaram sem nenhum passo de fome;
- **74%** dos mundos terminaram com os dois agentes sem fome;
- a fome média foi de apenas **8,58 passos** em episódios de 500 passos;
- a política coletou em média **35,45 unidades de comida por agente**.

O resultado representa uma melhora substancial em relação à run convolucional
anterior. Entretanto, o treinamento regrediu depois dos melhores checkpoints, de
modo que `policy_final.pt` não deve ser usado no lugar de
`policy_best_survival.pt`.

## Configuração relevante

| Item | Valor |
|---|---:|
| Agentes | 2 |
| Mundo | 20 × 20 |
| Duração do episódio | 500 passos |
| Episódios máximos | 5.000 |
| Último episódio | 3.374 |
| Dispositivo | CPU |
| Comida inicial | 20 por agente |
| Consumo | 5 unidades a cada 50 passos |
| Penalidade por passo com fome | 20 |
| Peso preventivo da reserva | 4 |
| Horizonte preventivo | 50 passos |
| Cobertura inicial de comida | 0,15 |
| Regeneração de comida | 0,03 |
| Escala da recompensa | 0,05 |
| Algoritmo | DQN simples |
| *Learning rate* | 0,00005 |
| `gamma` | 0,99 |
| Retorno n-step | 30 |
| Replay buffer | 100.000 transições |
| Batch | 128 |
| Rede-alvo | sincronização a cada 1.000 atualizações |
| Exploração | ε de 0,70 até 0,05 em 500.000 passos |
| Exploração por grupos | desativada |
| Avaliação periódica | 20 seeds fixas a cada 25 episódios |
| Avaliação final | 100 seeds independentes |
| Paciência | 40 avaliações = 1.000 episódios |

## Arquitetura

Cada agente observa seis mapas de 20 × 20:

1. comida disponível;
2. fontes de comida;
3. posição do próprio agente;
4. posição do outro agente;
5. deslocamento vertical relativo;
6. deslocamento horizontal relativo.

Também são fornecidos seis valores vetoriais: estoque normalizado, indicador de
fome, déficit de reserva, urgência, tempo até o consumo e progresso do episódio.

```text
6 × 20 × 20
→ Conv2d(6, 16, kernel=3, stride=1, padding=1) + ReLU
→ Conv2d(16, 32, kernel=3, stride=2, padding=1) + ReLU
→ projeção latente de 128 valores
→ concatenação com 6 escalares
→ 256 ReLU → 256 ReLU
→ 5 Q-values
```

A rede convolucional online, a rede-alvo e a cabeça de Q-values são compartilhadas
pelos dois agentes. As experiências dos dois alimentam o mesmo replay buffer.

## Função objetivo

A utilidade acumulada contém apenas os custos relacionados à sobrevivência:

```math
J_t=-P H_t-W\sum_{\tau=1}^{t}D_\tau A_\tau,
```

onde:

- $H_t$ é o total de passos em que o estoque de comida ficou zerado;
- $P$ é a penalidade recorrente por fome;
- $D_t=\max(0,q-f_t)$ é o déficit em relação ao próximo consumo $q$;
- $A_t$ é a urgência, que cresce com a proximidade do consumo;
- $W$ controla o peso da penalidade preventiva.

A recompensa entregue à DQN é marginal:

```math
r_t=s(J_t-J_{t-1}),
```

com escala $s=0{,}05$. Não há utilidade de moeda, trabalho, madeira ou pedra.

## Seleção das políticas

![Seleção das políticas](analysis_images/policy_selection.png)

Foram mantidos dois checkpoints:

| Checkpoint | Episódio | Sobrevivência periódica | Sobrevivência conjunta | Fome média | Pior caso |
|---|---:|---:|---:|---:|---:|
| Melhor sobrevivência | 2.024 | **85%** | **85%** | 4,000 | 100 |
| Melhor fome média | 2.374 | 70% | 55% | **3,425** | **78** |
| Última avaliação | 3.374 | 37,5% | 20% | 45,300 | 255 |

O checkpoint de sobrevivência foi selecionado no episódio 2.024. Embora o episódio
1.974 também tenha alcançado 85% de sobrevivência individual, o episódio 2.024
venceu no desempate por apresentar menor pior caso e menor fome média.

## Evolução da sobrevivência e da fome

![Sobrevivência e fome](analysis_images/survival_and_starvation.png)

| Faixa | Maior sobrevivência | Maior sobrevivência conjunta | Menor fome média | Fome média das avaliações |
|---|---:|---:|---:|---:|
| 0–499 | 20% | 5% | 69,25 | 142,77 |
| 500–999 | 25% | 15% | 79,62 | 114,58 |
| 1.000–1.499 | 32,5% | 15% | 30,10 | 76,85 |
| 1.500–1.999 | **85%** | 75% | 5,825 | 24,39 |
| 2.000–2.499 | **85%** | **85%** | **3,425** | **21,62** |
| 2.500–2.999 | 55% | 40% | 11,88 | 28,32 |
| 3.000–3.374 | 57,5% | 45% | 8,00 | 25,32 |

O aprendizado não foi gradual e uniforme. Houve uma transição marcante entre os
episódios 1.500 e 2.000, quando a política passou a encontrar comida de maneira
consistente. Depois do episódio 2.400, a tendência deixou de melhorar e começou a
oscilar.

## Cenários terminais

![Cenários terminais](analysis_images/terminal_scenarios.png)

O gráfico separa as 20 seeds periódicas em três resultados: nenhum agente sem fome,
apenas um agente sem fome e os dois agentes sem fome. No episódio 2.024, 17 dos 20
mundos terminaram com os dois agentes sem fome; nos outros três, nenhum sobreviveu
sem fome. Isso sugere que o fracasso estava concentrado em configurações de mundo
particularmente difíceis.

Uma sequência visual capturada durante a fase tardia está disponível abaixo. Ela
corresponde ao episódio 2.500, pois o treinamento terminou antes do episódio final
originalmente programado.

![Sequência do episódio 2.500](episode_frames/meio_sequence.png)

## Evolução da utilidade

![Utilidade com janela temporal](analysis_images/utility_rolling.png)

Como a utilidade contém somente penalidades, o melhor valor possível é zero. A
subida da curva em direção a zero entre os episódios 1.500 e 2.400 representa a
redução da fome e do déficit preventivo. A queda posterior mostra que a política
continuou sendo atualizada e se afastou da melhor estratégia já encontrada.

## Erro de treinamento

![Erro e gradiente](analysis_images/training_error.png)

| Faixa | Perda Huber | Erro TD | Norma do gradiente antes do clipping |
|---|---:|---:|---:|
| 0–499 | 2,570 | 2,874 | 26,74 |
| 500–999 | 2,803 | 3,192 | 62,20 |
| 1.000–1.499 | 2,422 | 2,815 | 66,20 |
| 1.500–1.999 | **0,710** | **0,963** | 27,48 |
| 2.000–2.499 | 0,671 | 0,903 | 23,31 |
| 3.000–3.374 | 0,835 | 1,102 | 26,79 |

A redução abrupta da perda e do erro TD coincidiu com o salto de sobrevivência. A
norma registrada é anterior ao truncamento e permaneceu acima do limite 10 na maior
parte das atualizações; portanto, o *gradient clipping* esteve ativamente protegendo
o treinamento. Não houve `NaN` nem explosão numérica.

## Frequência das ações

![Frequência das ações](analysis_images/action_frequencies.png)

| Faixa | NO-OP | Movimento/Gather |
|---|---:|---:|
| 0–499 | 19,8% | 80,2% |
| 500–999 | 13,4% | 86,6% |
| 1.000–1.499 | 8,5% | 91,5% |
| 1.500–1.999 | 7,1% | **92,9%** |
| 2.000–2.499 | 11,2% | 88,8% |
| 3.000–3.374 | 10,9% | 89,1% |

Desativar a exploração balanceada por grupos evitou que `NO-OP` recebesse metade
das decisões exploratórias. A política passou a explorar o espaço com intensidade.
O grupo `Gather`, neste cenário, representa as quatro ações de movimento; portanto,
uma ação registrada nesse grupo não implica necessariamente coleta efetiva.

## Avaliação final em 100 seeds independentes

![Avaliação final](analysis_images/final_evaluation.png)

| Política | Sobrevivência individual | Ambos sobrevivem | Fome média | Pior caso | Comida coletada | Utilidade |
|---|---:|---:|---:|---:|---:|---:|
| `policy_best_survival.pt` | **82,5%** | **74%** | **8,580** | 251 | **35,450** | **−314,283** |
| `policy_best_mean_starvation.pt` | 56% | 41% | 16,270 | **201** | 30,770 | −694,595 |
| `policy_final.pt` | 43,5% | 30% | 33,955 | 301 | 26,920 | −1.301,025 |

Em 100 mundos independentes, os resultados terminais foram:

| Política | Ambos sem fome | Apenas um sem fome | Nenhum sem fome |
|---|---:|---:|---:|
| Melhor sobrevivência | **74** | 17 | **9** |
| Melhor fome periódica | 41 | 30 | 29 |
| Política final | 30 | 27 | 43 |

O checkpoint escolhido pela menor fome no banco fixo generalizou pior que o de
sobrevivência. Isso indica variância e algum grau de adaptação indireta às seeds
usadas repetidamente para seleção. O checkpoint de sobrevivência é a escolha correta
para transferência ou continuação do treinamento.

## Comparação com a run anterior

Comparação dos checkpoints escolhidos por sobrevivência nas mesmas 100 seeds finais:

| Métrica | `103624` | `124624` |
|---|---:|---:|
| Sobrevivência individual | 8% | **82,5%** |
| Sobrevivência conjunta | 0% | **74%** |
| Fome média | 127,975 | **8,580** |
| Comida coletada | 14,980 | **35,450** |

A redução relativa da fome média foi de aproximadamente 93,3%. Como vários
parâmetros mudaram ao mesmo tempo, não é possível atribuir causalidade a apenas um
deles. A combinação de exploração direta, horizonte preventivo de 50 passos,
retorno n-step de 30, menor *learning rate* e maior paciência foi efetiva.

## Early stopping

A tolerância maior foi essencial. Após uma melhora no episódio 149, a próxima
melhora de sobrevivência ocorreu apenas no episódio 924, um intervalo de 775
episódios. Com a paciência anterior de 500 episódios, o treinamento teria terminado
antes de alcançar a fase de forte aprendizado.

Depois da última melhora de fome no episódio 2.374, nenhuma das duas hierarquias de
checkpoint melhorou durante 40 avaliações. O treinamento terminou corretamente no
episódio 3.374.

## Diagnóstico

O experimento demonstra que a arquitetura possui capacidade suficiente para o
problema simplificado. O gargalo deixou de ser descobrir uma estratégia de
sobrevivência e passou a ser conservar essa estratégia durante atualizações
posteriores.

Os principais sinais são:

- forte aumento de desempenho entre 1.500 e 2.000 episódios;
- menor perda e erro TD na mesma região;
- coleta suficiente para sustentar os dois agentes na maioria dos mundos;
- regressão posterior da coleta, fome e sobrevivência;
- política final claramente inferior ao melhor checkpoint.

## Próximos passos

1. usar `policy_best_survival.pt` como política principal;
2. priorizar sobrevivência conjunta na hierarquia de seleção;
3. reduzir o *learning rate* quando a sobrevivência atingir um patamar elevado;
4. avaliar um segundo estágio iniciado pelo melhor checkpoint com taxa próxima de
   `0.00001`;
5. registrar movimentos efetivos, movimentos bloqueados, distância até a comida e
   comida coletada por movimento;
6. repetir a configuração em outras seeds de treinamento antes de considerar o
   resultado definitivo.

## Artefatos

- `policy_best_survival.pt`: melhor política por sobrevivência;
- `policy_best_mean_starvation.pt`: melhor política por fome média periódica;
- `policy_final.pt`: política ao término do treinamento;
- `training_metrics.csv`: métricas por episódio;
- `evaluation_metrics.csv`: avaliações periódicas extraídas do MLflow;
- `final_evaluation_100_seeds.csv`: avaliação independente;
- `action_analysis/action_group_frequencies.csv`: ações por episódio e agente;
- `analysis_images/`: figuras utilizadas neste relatório;
- `generate_analysis.py`: script reprodutível dos gráficos.

## Conclusão

Esta run resolveu grande parte do problema simplificado de sobrevivência. A melhor
política mantém os dois agentes sem fome em 74% dos mundos independentes e limita a
fome média a 1,72% da duração do episódio. O resultado é robusto o suficiente para
servir como base de uma próxima etapa curricular, desde que seja utilizado o
checkpoint de sobrevivência e não a política final.
