# Relatório LaTeX

Base de artigo técnico-científico em duas colunas para o relatório do projeto.
O texto foi estruturado para ocupar quatro páginas de conteúdo, deixando uma
quinta página para agradecimentos e referências, se necessário.

## Arquivos

- `main.tex`: texto e estrutura principal;
- `references.bib`: referências bibliográficas iniciais;
- `figures/`: figuras finais do artigo.

Os trechos em vermelho são campos que precisam ser substituídos. Antes da
entrega, revise especialmente autores, filiação, parâmetros efetivamente usados,
resultados quantitativos, quantidade de seeds, hardware e disponibilidade do
código.

## Compilação

Com `latexmk` instalado:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Alternativamente:

```powershell
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

O projeto oficial do EADCA 2026 pode ser consultado no
[Overleaf](https://www.overleaf.com/read/wjzfpfphtgjj). Se a disciplina exigir
fidelidade exata à classe ou ao cabeçalho desse template, copie os arquivos de
estilo oficiais para esta pasta e preserve o conteúdo das seções de `main.tex`.

## Controle do limite de páginas

- priorize uma figura de arquitetura e uma figura de resultados;
- concentre hiperparâmetros importantes em uma tabela;
- reporte resultados com média e dispersão sobre seeds independentes;
- não explique em detalhe MLP ou DQN se esses conceitos já foram cobertos em
  aula; justifique as escolhas específicas deste projeto;
- não reduza artificialmente a fonte ou as margens para caber no limite.
