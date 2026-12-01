# Análise do experimento `shared-dqn-20261126-120137`

## Resumo

Neste treinamento, a DQN compartilhada aprendeu principalmente a evitar trabalho.
Como o trabalho entra na utilidade com penalização linear relativamente alta, a
política melhora a recompensa reduzindo `Gather`, `Trade` e `Build` e escolhendo
`NO-OP` com frequência crescente.

Nos últimos 50 episódios, `NO-OP` correspondeu, em média, a **88,13%** das ações.
Ao mesmo tempo, o trabalho médio caiu e a utilidade saiu de valores fortemente
negativos para valores próximos de zero.

Essa é uma evidência de **colapso da política para inatividade**: a rede aprendeu
uma maneira segura de evitar a penalidade de trabalho, mas não uma economia
produtiva. Os resultados não provam matematicamente que `NO-OP` seja o ótimo
global; mostram que ele foi o ótimo encontrado pelo treinamento sob esta
configuração de recompensa, exploração e dinâmica econômica.

### Repetição com outras seeds

Também foram realizados treinamentos com outras seeds. Nas seeds testadas, o
comportamento qualitativo foi semelhante: conforme o treinamento avançou, os
agentes reduziram ações que acumulam trabalho e passaram a selecionar `NO-OP`
com frequência dominante. Isso indica que o colapso para inatividade não é apenas
uma particularidade da seed `42`, mas um comportamento recorrente produzido pela
combinação atual de função de utilidade, custos das ações e dinâmica econômica.

Em outras palavras, alterar somente a aleatoriedade das posições iniciais, dos
recursos, das habilidades e da exploração não foi suficiente para remover o
incentivo à inatividade. Nas execuções observadas, a DQN encontrou repetidamente
a mesma solução geral: evitar trabalho para impedir que sua penalização reduza a
utilidade.

Essa repetição fortalece o diagnóstico, mas não constitui uma prova de que toda
seed possível necessariamente convergirá para `NO-OP`. A conclusão apropriada é
que **todas as seeds avaliadas até agora apresentaram o mesmo tipo de colapso**.

## Próxima etapa: comida como necessidade de sobrevivência

Este experimento será usado como baseline da próxima etapa. O objetivo da mudança
não é simplesmente proibir `NO-OP`, mas modificar o problema econômico para que
permanecer inativo indefinidamente deixe de ser uma solução segura.

Será introduzido um novo recurso, `Food`, com as seguintes propriedades:

- cada agente começa com um estoque inicial;
- o estoque é consumido periodicamente;
- comida pode aparecer no mapa e ser obtida por `Gather`;
- comida pode ser comprada e vendida no mesmo mercado de madeira e pedra;
- possuir comida acima de zero não produz bônus direto de utilidade;
- permanecer com estoque disponível igual a zero produz uma penalidade alta em
  cada passo.

Essa mudança cria uma necessidade recorrente. Se o agente escolher apenas
`NO-OP`, seu estoque eventualmente será consumido. Depois disso, cada passo sem
comida reduzirá novamente sua recompensa. Para evitar esse resultado, a política
precisará aprender pelo menos uma das seguintes estratégias:

- procurar e coletar comida;
- comprar comida de outro agente;
- obter moedas para financiar compras futuras;
- manter uma reserva em vez de vender todo o estoque;
- negociar excedentes sem comprometer a própria sobrevivência.

### Nova função objetivo planejada

Sejam $c_t$ as moedas, $l_t$ o trabalho acumulado, $f_t$ a comida disponível,
$\eta$ a elasticidade da utilidade das moedas, $k$ o custo do trabalho e $P$ a
penalidade por passo de fome. Defina:

$$
H_t=\sum_{\tau=1}^{t}\mathbb{1}[f_\tau=0].
$$

A função objetivo da próxima etapa será:

$$
\boxed{
J_t=
\frac{c_t^{1-\eta}-1}{1-\eta}
-k l_t
-P H_t
}
$$

O ambiente continuará entregando recompensas marginais:

$$
r_t=J_t-J_{t-1}.
$$

Assim, o agente não recebe recompensa por acumular comida. A comida possui valor
porque evita penalidades futuras e porque pode ser negociada. A penalidade de
fome é recorrente: entrar em fome produz $-P$, e continuar sem comida em um novo
passo produz novamente $-P$.

Essa formulação é preferível a aplicar diretamente uma punição a `NO-OP`. Um
agente alimentado ainda pode escolher não agir quando isso for racional, mas não
pode usar inatividade permanente para escapar de todos os custos.

> **Escopo atual:** “morrer de fome” é representado por penalidades recorrentes e
> severas. O episódio não é encerrado e o agente não é removido do mundo quando o
> estoque chega a zero. Uma condição literal de morte seria uma extensão separada.

### Hipótese a ser testada

A hipótese para o próximo experimento é:

> A necessidade de repor comida deverá reduzir o colapso para `NO-OP` e aumentar
> ações de coleta e comércio, pois a inatividade passa a produzir um custo futuro
> inevitável.

Isso ainda precisa ser verificado empiricamente. Uma penalidade excessiva pode
gerar recompensas muito negativas e dificultar o aprendizado; comida escassa pode
tornar a fome inevitável; comida abundante pode não alterar a política. Por isso,
os parâmetros concretos deverão ser registrados no README da nova execução, e não
tratados como conclusão deste baseline.

### Comparação com este baseline

O próximo experimento deverá comparar, entre várias seeds:

- frequência de `NO-OP`, `Gather`, `Trade` e `Build`;
- estoque médio de comida;
- quantidade de passos em fome;
- penalidade acumulada de fome;
- comida coletada, comprada e vendida;
- moedas, trabalho e utilidade;
- número de construções e negociações;
- sobrevivência alimentar ao longo de cada episódio.

O critério de sucesso não será apenas obter utilidade maior. A nova política deve
reduzir a inatividade sem substituir o colapso anterior por fome inevitável ou
trabalho excessivo.

## Configuração utilizada

### Utilidade e cenário

| Parâmetro | Valor | Papel |
|---|---:|---|
| `isoelastic_eta` | `0.35` | Curvatura da utilidade das moedas |
| `energy_cost` | `0.21` | Custo-base aplicado ao trabalho |
| coeficiente efetivo do trabalho, $k$ | `0.21` | Valor observado em `environment_labor_weighted_cost` |
| `energy_warmup_constant` | `0` | Não há redução inicial do custo de trabalho |
| moedas iniciais | `10` | Dotação inicial de cada agente |
| duração do episódio | `500` passos | Horizonte de decisão |
| agentes | `2` | Ambos compartilham a mesma DQN e o replay buffer |
| mapa | `20 × 20` | Mundo espacial totalmente observável |

### Custos e retornos das ações

| Componente | Parâmetro | Valor |
|---|---|---:|
| `Build` | pagamento-base | `10` moedas |
| `Build` | trabalho por construção | `10` |
| `Build` | multiplicador máximo de habilidade | `3` |
| `Gather` | trabalho por movimento | `1` |
| `Gather` | trabalho por coleta | `1` |
| mercado | trabalho por ordem | `0.25` |
| mercado | máximo de ordens | `5` |
| mercado | duração da ordem | `50` passos |

Construir exige, além das 10 unidades de trabalho da construção, obter madeira e
pedra. Isso normalmente acrescenta movimentos e coletas. Portanto, o custo total
de viabilizar uma construção pode ser consideravelmente maior que o
`build_labor` isolado.

### Treinamento

| Parâmetro | Valor |
|---|---:|
| algoritmo | DQN simples |
| episódios | `300` |
| camadas ocultas | `[256, 256]` |
| taxa de aprendizado | `0.0003` |
| desconto $\gamma$ | `0.99` |
| clipping de gradiente | `10.0` |
| frequência de treino | a cada `4` passos |
| sincronização da rede-alvo | a cada `1.000` atualizações |
| capacidade do replay buffer | `100.000` transições |
| batch | `128` |
| início do aprendizado | após `5.000` transições |
| $\varepsilon$ inicial | `0.50` |
| $\varepsilon$ final | `0.05` |
| decaimento de $\varepsilon$ | `100.000` passos |

## Fórmula da utilidade

Para moedas $c$, trabalho acumulado $l$, elasticidade $\eta$ e coeficiente de
trabalho $k$, a utilidade é:

$$
u(c,l)=\frac{c^{1-\eta}-1}{1-\eta}-kl.
$$

Neste experimento, $\eta=0{,}35$ e $k=0{,}21$:

$$
\boxed{
u(c,l)=\frac{c^{0{,}65}-1}{0{,}65}-0{,}21l
}
$$

A utilidade marginal das moedas diminui conforme o agente fica mais rico:

$$
\frac{\partial u}{\partial c}=c^{-0{,}35}.
$$

Já o custo marginal de uma unidade adicional de trabalho é constante:

$$
\frac{\partial u}{\partial l}=-0{,}21.
$$

Uma ação com variações $\Delta c$ e $\Delta l$ só é atraente quando o aumento de
utilidade das moedas compensa a penalidade de trabalho:

$$
\frac{(c+\Delta c)^{0{,}65}-c^{0{,}65}}{0{,}65}
>0{,}21\Delta l.
$$

O lado direito cresce linearmente. O lado esquerdo apresenta retornos marginais
decrescentes. Movimentar, coletar, negociar e construir pode exigir trabalho
antes de produzir moedas; durante esse intervalo, a política recebe o custo, mas
ainda não recebe o benefício econômico completo.

`NO-OP`, por outro lado, tende a produzir:

$$
\Delta l=0,
$$

evitando imediatamente a parcela negativa da recompensa. Isso cria um refúgio
seguro para a DQN: quando os retornos das sequências produtivas são incertos, não
agir possui variância baixa e não acumula custo de trabalho.

## Evidências nos resultados

### Frequência dos grupos de ações

![Heatmap da frequência dos grupos de ações](analysis_images/action_group_heatmap.png)

O heatmap mostra o mesmo padrão nos dois agentes:

- `NO-OP` cresce progressivamente e domina a região final;
- `Gather`, inicialmente frequente, praticamente desaparece;
- `Trade` também diminui;
- `Build` permanece próximo de zero durante quase todo o treinamento.

As médias foram calculadas a partir de
`action_analysis/action_group_frequencies.csv`:

| Janela de episódios | `NO-OP` | `Build` | `Trade` | `Gather` |
|---|---:|---:|---:|---:|
| 0–49 | 39,96% | 0,37% | 29,39% | 30,28% |
| 125–174 | 67,61% | 0,14% | 22,75% | 9,49% |
| 250–299 | **88,13%** | **0,02%** | 9,46% | 2,39% |

Esse deslocamento não é apenas redução de exploração. A rede substitui ações que
acumulam trabalho por uma ação que preserva o estado e evita a penalidade.

### Utilidade média

![Utilidade média ao longo do treinamento](analysis_images/utility_mean.png)

A utilidade começa fortemente negativa e se aproxima de zero. Isoladamente, isso
pareceria uma melhoria desejável. Entretanto, o heatmap mostra que a melhora foi
obtida principalmente pela redução da atividade, e não por maior produtividade.

| Janela | Utilidade média final | Trabalho médio final | Moedas médias finais |
|---|---:|---:|---:|
| episódios 0–24 | −35,37 | 237,62 | 43,82 |
| episódios 275–299 | **0,30** | **28,21** | **13,33** |

As moedas médias também caem de 43,82 para 13,33. Portanto, a política final não
está gerando mais riqueza: ela aceita produzir menos para reduzir ainda mais o
custo de trabalho.

### Perda de treinamento

![Perda ao longo do treinamento](analysis_images/loss.png)

A perda cai aproximadamente da faixa de `0,10–0,16` para perto de `0,02`. Isso
indica que a rede passou a prever melhor os targets produzidos pelo próprio
processo DQN. Perda menor não significa, por si só, uma política economicamente
melhor. A rede pode convergir corretamente para uma política indesejada quando a
função objetivo recompensa a inatividade.

Nos primeiros 25 episódios, a perda média registrada foi `0,09416`; nos últimos
25, `0,01828`.

### Sequência visual do episódio final

![Sequência visual do episódio final](analysis_images/final_sequence.png)

Os quadros dos passos 0, 125, 250, 375 e 500 apresentam pouco deslocamento dos
agentes e poucas alterações no mapa. A sequência é visualmente compatível com o
heatmap: no episódio final, a maior parte das decisões preserva o estado em vez
de explorar recursos, negociar e construir.

## Diagnóstico

O problema principal é de **alinhamento entre objetivo e comportamento desejado**.
A DQN está otimizando a utilidade especificada. Sob os parâmetros atuais:

1. toda ação produtiva exige trabalho imediatamente;
2. o retorno em moedas pode ocorrer somente após uma sequência de ações;
3. a utilidade marginal da moeda é decrescente;
4. o custo marginal do trabalho permanece constante em `0.21`;
5. `NO-OP` evita o custo e fornece uma alternativa de baixo risco;
6. conforme $\varepsilon$ cai, a política explora menos e consolida a escolha de
   `NO-OP`.

Assim, reduzir a perda de treinamento apenas torna a rede mais consistente com
esse incentivo. Alterar somente a arquitetura neural provavelmente não resolverá
o comportamento.

## Alterações propostas

As mudanças devem ser avaliadas uma por vez, com várias sementes, comparando
utilidade, trabalho, moedas, construções, negociações e frequência de ações.

### 1. Reduzir o custo do trabalho

A intervenção mais direta é testar valores menores de `energy_cost`:

```yaml
environment:
  scenario_config:
    energy_cost: 0.10
```

Sweep recomendado:

```text
energy_cost ∈ {0.21, 0.15, 0.10, 0.05}
```

Isso preserva a fórmula original, mas reduz a vantagem imediata do `NO-OP`.

### 2. Reduzir o trabalho exigido pelas ações

Outra alternativa é manter $k=0{,}21$ e diminuir os custos físicos:

```yaml
environment:
  components:
    - name: Build
      config:
        payment: 10
        build_labor: 5
    - name: ContinuousDoubleAuction
      config:
        max_num_orders: 5
        order_labor: 0.10
        order_duration: 50
    - name: Gather
      config:
        move_labor: 0.50
        collect_labor: 0.50
```

Essa opção torna trajetórias produtivas menos caras sem mudar a interpretação da
utilidade.

### 3. Aumentar o retorno das atividades produtivas

É possível aumentar o pagamento-base da construção:

```yaml
- name: Build
  config:
    payment: 15
    build_labor: 10
```

Sweep recomendado:

```text
payment ∈ {10, 15, 20}
```

O pagamento não deve ser aumentado isoladamente sem acompanhar inflação de
preços, concentração de moedas e frequência de construções.

### 4. Normalizar o trabalho pelo horizonte

Se $l$ acumulado em 500 passos estiver dominando a escala, pode-se usar trabalho
normalizado:

$$
u(c,l)=\frac{c^{1-\eta}-1}{1-\eta}
-k\frac{l}{T},
\qquad T=500.
$$

Uma versão menos agressiva usa uma escala $L_{\mathrm{ref}}$ definida a partir de
uma quantidade de trabalho considerada normal:

$$
u(c,l)=\frac{c^{1-\eta}-1}{1-\eta}
-k\frac{l}{L_{\mathrm{ref}}}.
$$

Nesse caso, $k$ precisa ser recalibrado; não se deve reutilizar `0.21`
automaticamente.

### 5. Usar ganho econômico incremental

Se o objetivo operacional for eficiência econômica, pode-se testar uma recompensa
por passo baseada em variações, sem contar as moedas iniciais como produção:

$$
r_t=\Delta c_t-\lambda\Delta l_t.
$$

Ou, para manter a utilidade isoelástica:

$$
r_t=u(c_{t+1},l_{t+1})-u(c_t,l_t).
$$

A segunda fórmula usa a variação de utilidade e facilita atribuir a cada ação sua
contribuição imediata. Se esta já for a recompensa fornecida pelo ambiente, a
mudança relevante continua sendo recalibrar $k$, os custos das ações e os
retornos econômicos.

Não é recomendado otimizar diretamente `moedas / trabalho`, porque o agente pode
novamente explorar o denominador escolhendo trabalho próximo de zero. Uma forma
mais segura seria:

$$
r_{\mathrm{terminal}}
=\frac{c_T-c_0}{1+\lambda l_T},
$$

usando apenas moedas produzidas, com o `1` evitando divisão por zero e métricas
separadas para verificar se a produção não colapsou.

### 6. Introduzir custo pequeno para inatividade persistente

Quando economicamente justificável, pode-se aplicar um custo de oportunidade:

$$
r'_t=r_t-\rho\,\mathbb{1}[a_t=\text{NO-OP}],
$$

com $\rho$ pequeno. Essa alteração força atividade, mas muda explicitamente o
problema econômico. Deve ser usada somente se permanecer inativo realmente tiver
um custo no modelo que se deseja representar.

### 7. Melhorar exploração e aprendizado de sequências longas

Depois de corrigir os incentivos econômicos, testar:

```yaml
exploration:
  start: 0.70
  end: 0.10
  decay_steps: 200000
```

Também podem ser avaliados retornos de múltiplos passos (*n-step returns*) para
propagar mais rapidamente o benefício tardio de coletar, negociar e construir.
Essas mudanças ajudam a descobrir trajetórias produtivas, mas não corrigem uma
função de utilidade que realmente prefira inatividade.

## Ordem recomendada para os próximos experimentos

1. Executar a nova versão com comida usando várias seeds e comparar com este
   baseline.
2. Verificar se a quantidade e a regeneração de comida tornam a sobrevivência
   possível antes de interpretar a qualidade da política.
3. Fazer sweep da penalidade de fome e do intervalo/quantidade de consumo,
   mantendo os demais parâmetros fixos.
4. Avaliar em seguida o custo de trabalho, os custos das ações e os pagamentos.
5. Somente depois ajustar exploração ou adotar *n-step returns*.
6. Selecionar políticas por múltiplas métricas, não apenas utilidade:
   - utilidade média;
   - moedas produzidas, descontando a dotação inicial;
   - trabalho;
   - comida disponível e passos em fome;
   - moedas por unidade de trabalho;
   - construções e negociações;
   - frequência de `NO-OP`;
   - desigualdade entre agentes.

Um resultado desejável deve aumentar a utilidade sem obter essa melhora apenas
pela eliminação da atividade econômica.
