# Project03 — Diplotokens

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Projeto 3 da equipe Diplotokens para a disciplina NLP da Unicamp (2026.2).

## Organização

Este projeto segue a estrutura de organização proposta pelo Cookiecutter Data Science, adaptada para o desenvolvimento, treinamento, avaliação e aplicação de modelos de extração de grafos de conhecimento clínico.

```text
├── LICENSE
├── Makefile
├── README.md
├── data
│   ├── external
│   ├── interim
│   ├── processed
│   └── raw
├── docs
├── models
├── notebooks
├── pyproject.toml
├── references
├── reports
│   └── figures
├── requirements.txt
├── setup.cfg
└── diplo_graph03
    ├── preprocessing
    └── modeling
        ├── seq2tags
        ├── seq2seq
        └── seq2matrix
```

---

## Slides

[Inserir link para os slides da apresentação.]

---

## Demonstração Executável

[Inserir link para a demonstração executável, notebook ou instruções para executar o pipeline e a aplicação.]

---

## Metodologia

### Arquitetura do Projeto

[Inserir imagem da arquitetura geral do projeto, mostrando o fluxo desde o texto clínico até a geração, armazenamento e exploração do grafo.]

![Arquitetura do projeto](docs/arquitetura_projeto3.png)

### 0. Pré-processamento

[Descrever o processamento dos dados, divisão dos casos em conjuntos de treinamento, validação e teste, tokenização, segmentação em janelas e demais procedimentos compartilhados entre as arquiteturas.]

### 1. Seq2Tags — Classificação de nós e arestas

A abordagem Seq2Tags parte da arquitetura desenvolvida no Projeto 2, incorporando um encoder baseado em modelo de linguagem para obter representações contextualizadas dos textos clínicos. A extração é realizada em duas etapas: identificação e classificação dos nós, seguida da classificação das relações entre pares de nós.

[Descrever o encoder utilizado, a arquitetura dos classificadores, as estratégias de treinamento, o processamento e os detalhes de implementação.]

### 2. Seq2Seq — Geração de grafos como sequência

A abordagem Seq2Seq trata a extração de grafos de conhecimento como uma tarefa de geração de sequências. Um modelo de linguagem é ajustado para transformar o texto clínico em uma representação textual estruturada do grafo, permitindo a reconstrução de seus nós e relações.

[Descrever o modelo utilizado, o formato de serialização do grafo, o processo de fine-tuning, a geração e a reconstrução dos grafos.]

### 3. Seq2Matrix — Predição direta de grafos

A abordagem Seq2Matrix busca prever os componentes do grafo diretamente a partir de representações contextualizadas do texto clínico. A arquitetura utiliza um encoder de linguagem e mecanismos de predição conjunta de tipos de nós, spans textuais e relações, representadas por uma matriz de adjacência.

Diferentemente da Seq2Tags, que separa a classificação de nós e arestas em dois classificadores, a Seq2Matrix integra essas tarefas em uma única arquitetura neural.

[Descrever o encoder, a estrutura dos slots, as cabeças de predição, a matriz de adjacência, o pareamento, as funções de perda, o treinamento e os detalhes de implementação.]

### 4. Avaliação dos modelos

[Descrever as métricas utilizadas, o protocolo de avaliação, as divisões de dados, os critérios de comparação, os experimentos realizados e os procedimentos para garantir uma comparação consistente entre as três arquiteturas.]

---

## Modelo Lógico

O modelo lógico do grafo de conhecimento clínico define os tipos de entidades e relações utilizados na representação dos casos. Essa estrutura estabelece o esquema comum utilizado pelas arquiteturas de extração e pela aplicação.

[Inserir imagem do modelo lógico.]

![Modelo lógico de grafos](docs/modelo_grafo.png)

[Descrever os tipos de nós, tipos de arestas, triplas permitidas, regras estruturais e eventuais modificações em relação aos projetos anteriores.]

---

## Análises que podem ser realizadas

A partir das arquiteturas desenvolvidas e dos grafos extraídos, podem ser realizadas diferentes análises, tanto para comparar o desempenho dos modelos quanto para explorar o conhecimento clínico estruturado.

### 1. Comparação entre arquiteturas de extração

[Descrever as comparações entre Seq2Tags, Seq2Seq e Seq2Matrix, considerando as métricas de avaliação, desempenho por classe, limitações e diferenças observadas.]

<!-- Inserir gráficos comparativos -->

![Comparação geral entre modelos](reports/figures/comparison_overall.png)

![Comparação por tipo de nó](reports/figures/comparison_nodes.png)

![Comparação por tipo de aresta](reports/figures/comparison_edges.png)

### 2. Análise qualitativa dos grafos extraídos

[Apresentar exemplos de grafos gerados pelas diferentes arquiteturas a partir de casos clínicos, discutindo acertos, erros, omissões, relações incorretas e diferenças entre as representações.]

<!-- Inserir exemplos de grafos -->

### 3. Exploração do grafo de conhecimento

[Descrever as análises possíveis a partir do grafo de conhecimento, como distribuição de entidades, relações entre doenças e sintomas, exames associados, estruturas anatômicas, medicamentos e demais informações disponíveis.]

---

## Aplicação Gráfica

A aplicação gráfica desenvolvida tem como objetivo facilitar a utilização e exploração do grafo de conhecimento clínico, com foco em uma interface acessível a profissionais da área médica. A ferramenta reúne funcionalidades de busca, visualização de estatísticas, submissão de novos casos e comparação de casos clínicos.

### 1. Busca e exploração de casos clínicos

[Descrever o sistema de busca, os filtros disponíveis e a navegação pelos casos clínicos e seus grafos. A busca pode incluir doenças, sintomas, exames, estruturas anatômicas, medicamentos e outros elementos representados no grafo.]

<!-- Inserir capturas de tela -->

![Interface de busca](reports/figures/app_search.png)

### 2. Visualização de estatísticas

[Descrever os indicadores, gráficos e estatísticas disponibilizados pela aplicação para explorar os casos e o grafo de conhecimento.]

<!-- Inserir capturas de tela -->

![Interface de estatísticas](reports/figures/app_statistics.png)

### 3. Inserção de novos casos clínicos

A aplicação permite que o usuário submeta um novo caso clínico em formato textual. O texto é processado pelo modelo de extração selecionado, que gera uma representação estruturada em grafo, posteriormente armazenada no banco de dados.

[Descrever o fluxo de submissão, o processamento do texto, a integração com o modelo, a geração do grafo e seu armazenamento.]

<!-- Inserir capturas de tela -->

![Interface de inserção de caso](reports/figures/app_submission.png)

### 4. Comparação e busca de casos semelhantes

[Descrever as funcionalidades de comparação de casos clínicos, os métodos de busca de casos semelhantes, os critérios utilizados e as formas de apresentação das comparações.]

<!-- Inserir capturas de tela -->

![Interface de comparação de casos](reports/figures/app_comparison.png)

### 5. Arquitetura da aplicação

[Descrever a arquitetura da aplicação, os componentes de frontend e backend, a integração com os modelos de extração, o banco de dados e os fluxos de comunicação.]

---

## Ferramentas

[Descrever as principais ferramentas, bibliotecas, frameworks, modelos de linguagem, tecnologias de desenvolvimento, banco de dados e ferramentas de visualização utilizados no projeto.]

---

## Resultados

[Apresentar os principais resultados obtidos no projeto, incluindo os resultados dos experimentos com as três arquiteturas, as métricas de avaliação, os resultados da aplicação e as principais observações.]

<!-- Inserir gráficos, tabelas e imagens dos resultados -->

![Resumo dos resultados](reports/figures/results_summary.png)

[Complementar com a discussão dos resultados, limitações observadas e principais aprendizados.]

---

## Como Modelos de Linguagem foram Usados

[Descrever como modelos de linguagem ou ferramentas de IA generativa foram utilizados no desenvolvimento do projeto, incluindo os usos relacionados à programação, experimentação, análise, documentação e demais atividades, conforme aplicável.]

---

## Referências Bibliográficas

[Inserir referências bibliográficas dos artigos, datasets, modelos, ferramentas e demais materiais utilizados no projeto.]
