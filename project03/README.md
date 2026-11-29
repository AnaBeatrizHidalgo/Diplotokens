# project03

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Projeto 3 da matéria NLP da Unicamp 2s2026.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         diplo_graph03 and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── diplo_graph03   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes diplo_graph03 a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    │
    └── plots.py                <- Code to create visualizations
    │
    ├── config.py
    ├── schema.py                 <- compartilhado: tipos de nó/aresta, triplas permitidas, e o objeto Graph
    ├── evaluation.py             <- compartilhado: mesmas métricas para as 3 abordagens
    ├── preprocessing/
    │   ├── dataset.py            <- compartilhado: leitura, divisão por caso, conversão
    │   └── windows.py            <- compartilhado: recorta casos em janelas de k linhas
    │
    └── modeling/
        ├── seq2tags/             <- Adaptação da rede do projeto 2. Duas etapas: classificador de nós --> classificador de arestas
        ├── seq2seq/              <- Modelo de linguagem com decoder para "escrever" o grafo com palavras
        └── seq2matrix/           <- Rede que gera diretamente a matriz de adjacência do grafo

```

--------

