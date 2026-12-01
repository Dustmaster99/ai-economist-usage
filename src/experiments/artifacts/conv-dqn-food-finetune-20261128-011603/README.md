# `conv-dqn-food-finetune-20261128-011603`

## Resumo executivo

Esta run realizou fine-tuning da melhor política de sobrevivência encontrada em
`conv-dqn-food-20261127-124624`. O treinamento começou com os pesos de
`policy_best_survival.pt`, learning rate reduzido e exploração baixa.

O fine-tuning melhorou principalmente a **gravidade da fome nos casos de falha**:

- sobrevivência individual nas 100 seeds: **82,5% → 85%**;
- sobrevivência conjunta: **74% → 75%**;
- fome média: **8,58 → 1,55 passo**;
- pior caso: **251 → 56 passos**;
- mundos em que nenhum agente ficou sem fome: **9 → 5**.

Os melhores checkpoints surgiram cedo, nos episódios 74 e 99. Depois disso, a
política regrediu e o treinamento terminou por early stopping no episódio 599.
Para uso posterior, o artefato recomendado é `policy_best_survival.pt`, não
`policy_final.pt`.

## Origem dos pesos

| Campo | Valor |
|---|---|
| Modo de inicialização | checkpoint |
| Run de origem | `conv-dqn-food-20261127-124624` |
| Arquivo | `policy_best_survival.pt` |
| Episódio de origem | 2.024 |
| Sobrevivência independente de origem | 82,5% |
| Sobrevivência conjunta de origem | 74% |
| Fome média de origem | 8,58 |

Somente os pesos da rede foram transferidos. A rede-alvo foi sincronizada com esses
pesos, enquanto Adam, replay buffer e contador de atualizações começaram vazios.
Antes do primeiro episódio, a política carregada foi avaliada e preservada como
baseline com `selected_at_episode: -1`.

## Configuração do fine-tuning

| Item | Valor |
|---|---:|
| Episódios máximos | 3.000 |
| Último episódio | 599 |
| Dispositivo | CPU |
| Learning rate | 0,00001 |
| Exploração inicial | 0,05 |
| Exploração final | 0,01 |
| Decaimento de exploração | 250.000 passos |
| Exploração por grupos | desativada |
| `gamma` | 0,99 |
| Retorno n-step | 30 |
| Replay buffer | 100.000 |
| Batch | 128 |
| Rede-alvo | sincronização a cada 1.000 atualizações |
| Avaliação periódica | 20 seeds a cada 25 episódios |
| Avaliação final | 100 seeds independentes |
| Paciência | 20 avaliações = 500 episódios |

O ambiente, a arquitetura convolucional e a função objetivo foram mantidos iguais
aos da run de origem. Dessa forma, a diferença observada é atribuível ao ajuste dos
pesos a partir do checkpoint, e não a uma alteração do problema.

## Baseline antes do primeiro gradiente

A política carregada foi avaliada no banco periódico antes do fine-tuning:

| Métrica periódica | Baseline |
|---|---:|
| Sobrevivência individual | 85% |
| Sobrevivência conjunta | 85% |
| Fome média | 4,00 |
| Pior caso | 100 |
| Comida coletada | 35,675 |
| Utilidade | −201,988 |

Essa baseline inicializou os dois critérios de checkpoint. Assim, o treinamento só
poderia substituir os pesos de origem se produzisse uma política melhor na
hierarquia correspondente.

## Seleção das políticas

![Seleção das políticas](analysis_images/policy_selection.png)

| Checkpoint | Episódio | Sobrevivência periódica | Conjunta | Fome média | Pior caso |
|---|---:|---:|---:|---:|---:|
| Baseline carregada | −1 | 85% | **85%** | 4,00 | 100 |
| Melhor fome média | 74 | 87,5% | 80% | **1,25** | **33** |
| Melhor sobrevivência | 99 | **90%** | **85%** | 3,60 | 75 |
| Última avaliação | 599 | 75% | 65% | 16,475 | 201 |

No episódio 74, a política reduziu drasticamente fome média e pior caso. No
episódio 99, aumentou a sobrevivência individual sem reduzir a taxa conjunta em
relação à baseline. Nenhuma das avaliações seguintes superou esses checkpoints.

## Evolução da sobrevivência e da fome

![Sobrevivência e fome](analysis_images/survival_and_starvation.png)

A melhora ocorreu nos primeiros 100 episódios, enquanto o replay buffer ainda era
formado principalmente por trajetórias próximas à política de origem. Conforme o
buffer passou a conter experiências da política atualizada, as métricas ficaram
mais instáveis.

Na avaliação final do episódio 599:

- sobrevivência individual: 75%;
- sobrevivência conjunta: 65%;
- fome média: 16,475;
- pior caso: 201;
- comida coletada: 34,675.

Portanto, manter checkpoints intermediários foi essencial.

## Cenários terminais

![Cenários terminais](analysis_images/terminal_scenarios.png)

O gráfico separa as 20 seeds periódicas entre mundos com zero, um ou dois agentes
sem fome. O fine-tuning inicial deslocou rapidamente os episódios para a categoria
de sobrevivência conjunta. A regressão posterior aumentou novamente a frequência
de mundos com falhas.

## Evolução da utilidade

![Utilidade com janela temporal](analysis_images/utility_rolling.png)

Neste cenário, zero é o melhor valor possível. Uma utilidade média igual a zero
significa que os dois agentes não tiveram fome nem penalidade preventiva naquele
episódio específico.

A curva permanece ruidosa porque cada episódio utiliza um mundo aleatório. Ainda
assim, a deterioração na parte final é consistente com o aumento da fome observado
nas avaliações periódicas.

O episódio de treinamento 599 terminou com utilidade média zero. Isso não contradiz
a avaliação periódica ruim: um único mundo pode terminar perfeitamente enquanto a
mesma política falha em outras seeds.

## Perda, erro TD e gradientes

![Erro de treinamento](analysis_images/training_error.png)

| Faixa | Huber | Erro TD | Gradiente antes do clipping |
|---|---:|---:|---:|
| 0–99 | 0,566 | 0,766 | 18,91 |
| 100–199 | 0,670 | 0,869 | 18,83 |
| 200–299 | 0,805 | 1,005 | 26,49 |
| 300–399 | 0,553 | 0,715 | 22,88 |
| 400–499 | 0,679 | 0,857 | 23,22 |
| 500–599 | **1,104** | **1,325** | **32,02** |

A taxa menor de aprendizado permitiu ajustes úteis no começo. No final, a perda, o
erro TD e a norma do gradiente cresceram junto com a regressão comportamental. Não
houve explosão numérica, mas a distribuição aprendida continuou mudando mesmo com
exploração baixa.

## Frequência das ações

![Frequência das ações](analysis_images/action_frequencies.png)

| Faixa | NO-OP | Movimento/Gather |
|---|---:|---:|
| 0–99 | 7,1% | 92,9% |
| 100–199 | 7,3% | 92,7% |
| 200–299 | 6,8% | 93,2% |
| 300–399 | 5,0% | **95,0%** |
| 400–499 | 3,1% | **96,9%** |
| 500–599 | 6,1% | 93,9% |

A política continuou altamente ativa. Entretanto, mais movimentos não implicaram
mais coleta: na faixa final a comida coletada caiu, indicando navegação menos
eficiente em algumas configurações.

## Avaliação final em 100 seeds independentes

![Avaliação final](analysis_images/final_evaluation.png)

| Política | Sobrevivência individual | Conjunta | Fome média | Pior caso | Comida coletada | Utilidade |
|---|---:|---:|---:|---:|---:|---:|
| `policy_best_survival.pt` | 85% | 75% | **1,550** | **56** | 36,635 | **−94,765** |
| `policy_best_mean_starvation.pt` | 77,5% | 63% | 3,905 | 65 | 35,980 | −210,362 |
| `policy_final.pt` | **86%** | **78%** | 9,665 | 201 | **37,800** | −340,788 |

A política final apresentou taxas ligeiramente maiores nas 100 seeds, mas com fome
média aproximadamente seis vezes maior e pior caso quase quatro vezes maior que o
checkpoint de sobrevivência. As diferenças de um a três pontos percentuais nas
taxas também são pequenas para uma amostra de 100 mundos. O checkpoint de
sobrevivência oferece o melhor controle de risco.

## Distribuição nas 100 seeds

| Política | Ambos sem fome | Apenas um sem fome | Nenhum sem fome |
|---|---:|---:|---:|
| Melhor sobrevivência | 75 | 20 | **5** |
| Melhor fome periódica | 63 | 29 | 8 |
| Política final | **78** | 16 | 6 |

O checkpoint recomendado reduziu de nove para cinco os mundos em que nenhum dos
agentes terminou sem fome.

## Comparação direta com a política de origem

| Métrica independente | Antes | Depois | Alteração |
|---|---:|---:|---:|
| Sobrevivência individual | 82,5% | **85%** | +2,5 p.p. |
| Sobrevivência conjunta | 74% | **75%** | +1 p.p. |
| Fome média | 8,580 | **1,550** | −7,030 |
| Pior caso | 251 | **56** | −195 |
| Comida coletada | 35,450 | **36,635** | +1,185 |
| Utilidade | −314,283 | **−94,765** | +219,518 |

A redução relativa da fome média foi de aproximadamente 81,9%, e a redução do pior
caso foi de aproximadamente 77,7%. O fine-tuning melhorou principalmente a robustez
e a severidade dos fracassos, não apenas a taxa binária de sobrevivência.

## Early stopping

A última melhora de sobrevivência ocorreu no episódio 99. A partir desse ponto,
foram executadas 20 avaliações sem novo checkpoint:

```math
20\text{ avaliações}\times25\text{ episódios}=500\text{ episódios}.
```

Por isso, a run terminou no episódio 599. O mecanismo funcionou como pretendido:
permitiu procurar ao redor do ponto inicial e encerrou o processo quando as
atualizações deixaram de produzir progresso.

## O que foi aprendido

O fine-tuning não criou uma estratégia totalmente nova. Ele refinou a política de
origem para:

1. manter um pouco mais de agentes sem fome;
2. reduzir muito a duração da fome quando ela ocorre;
3. diminuir a quantidade de mundos totalmente malsucedidos;
4. coletar ligeiramente mais comida;
5. reduzir os custos preventivos acumulados.

O principal ganho foi tornar a política menos vulnerável a falhas longas.

## Política recomendada

O arquivo recomendado para transferência é:

```text
policy_best_survival.pt
```

Ele combina alta sobrevivência com a menor fome média e o menor pior caso nas seeds
independentes. `policy_final.pt` pode ser interessante para investigação, mas possui
uma cauda de risco muito maior.

## Próximos passos

1. avaliar `policy_best_survival.pt` em 500 ou 1.000 seeds independentes;
2. repetir o fine-tuning com outra seed de treinamento para medir variância;
3. evitar sucessivos ajustes sobre o mesmo banco periódico sem renovar as seeds;
4. usar esse checkpoint como base de uma próxima etapa curricular;
5. registrar distância até comida, movimentos bloqueados e coleta por movimento.

## Artefatos

- `policy_best_survival.pt`: melhor checkpoint por sobrevivência;
- `policy_best_mean_starvation.pt`: melhor checkpoint por fome periódica;
- `policy_final.pt`: política no episódio 599;
- `training_metrics.csv`: métricas por episódio;
- `evaluation_metrics.csv`: avaliações periódicas extraídas do MLflow;
- `final_evaluation_100_seeds.csv`: comparação independente;
- `action_analysis/action_group_frequencies.csv`: frequências por agente;
- `analysis_images/`: gráficos deste relatório;
- `generate_analysis.py`: geração reproduzível das figuras.

## Conclusão

O fine-tuning foi bem-sucedido. Em aproximadamente 100 episódios, encontrou uma
política que preserva a alta sobrevivência da baseline e reduz drasticamente a
gravidade da fome. A regressão posterior confirma a importância dos checkpoints e
do early stopping. O resultado deve ser tratado como uma política mais robusta que
a origem, especialmente pela redução da fome média e do pior caso.
