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

Link do Canva : https://www.canva.com/design/DAHcEbrZCFc/jYxZHP8PvEmhrqP0Rs-OQg/edit

---

## Demonstração Executável

[Inserir link para a demonstração executável, notebook ou instruções para executar o pipeline e a aplicação.]

---

## Metodologia

### Arquitetura do Projeto


### Arquitetura Seq2tags:
![Arquitetura do projeto](docs/arquitetura_projeto3.png)

### Arquitetura Seq2seq:
![Arquitetura do projeto](docs/Arquitetura-Seq2seq.jpg)


### Seq2Seq — Geração de grafos como sequência

A abordagem Seq2Seq (*Sequence-to-Sequence*) formula a extração de grafos de conhecimento clínico como uma tarefa unificada de geração autoregressiva de texto estruturado. Diferentemente de arquiteturas em múltiplos estágios (que separam o reconhecimento de entidades da classificação de relações), um Modelo de Linguagem Grande (LLM) é ajustado via *Supervised Fine-Tuning* (SFT) para mapear diretamente o relato clínico bruto em uma sequência JSON válida contendo todos os nós e arestas do grafo.

#### Modelos Utilizados e Plataforma de Treinamento

Para viabilizar o treinamento e a inferência sob restrições de hardware local (GPU com 4 GB de VRAM), foram selecionados três modelos de linguagem compactos e pré-quantizados em 4 bits, ajustados por meio da plataforma open-source [Unsloth](https://unsloth.ai/):

* `Qwen3VL-2B-Instruct-unsloth-bnb-4bit`
* `Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit`
* `Llama-3.2-1B-Instruct-unsloth-bnb-4bit`

#### Pré-processamento e Formato de Serialização do Grafo

Os casos clínicos do dataset **MACCROBAT** (no formato `.txt`/`.ann`) são inicialmente convertidos para o esquema canônico do projeto (`schema.py`) e divididos em nível de documento via `splits.json` em **140 casos de treino (70%)**, **30 de validação (15%)** e **30 de teste (15%)**, evitando vazamento de dados entre conjuntos e garantindo avaliação justa em relação às demais abordagens do grupo.

Cada grafo ouro é instanciado a partir das anotações convertidas (`Graph.from_brat()`) e serializado em um objeto JSON compacto (`Graph.to_dict()`), removendo-se o campo `doc_id` para evitar que o modelo alucine identificadores arbitrários ausentes no texto. A representação serializada contém exclusivamente duas chaves:

* **`nodes`**: lista ordenada pela primeira ocorrência no texto, onde cada nó possui `type` (entre as 8 classes: `PATIENT`, `DISEASE`, `SYMPTOM`, `DRUG`, `EXAM`, `ANATOMY`, `EFFECT` e `RESULT`), `spans` (lista de pares `[início, fim]` em índices de caracteres, preservando menções descontínuas e fundidas) e `text`.


* **`edges`**: lista de relações direcionadas contendo `type` (entre os 10 tipos de aresta definidos no esquema), `src` e `dst`, representados como índices inteiros baseados em zero que referenciam diretamente as posições da lista `nodes`.



Para o treinamento supervisionado por instrução, cada caso é estruturado em uma tripla no formato Alpaca (`instruction`, `input`, `output`), combinando uma instrução fixa com as regras do esquema, o texto clínico integral como entrada e o JSON compactado (sem espaçamentos supérfluos para otimizar o orçamento de tokens) como saída alvo.

#### Processo de Fine-Tuning (QLoRA)

O ajuste fino é realizado com a técnica **QLoRA** (*Quantized Low-Rank Adaptation*), que mantém os pesos originais do modelo base congelados em precisão de 4 bits (preservando o conhecimento linguístico e biomédico pré-treinado) enquanto treina apenas matrizes adaptadoras de baixo posto (A e B) injetadas em todas as camadas lineares de atenção e *feedforward* (`all-linear`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` e `down_proj`).

As configurações principais adotadas incluem posto r = 16, fator de escala alpha = 16, *dropout* igual a `0.00` (habilitando as otimizações de kernel do Unsloth) e janela de contexto de `16384` tokens para comportar a instrução, o relato clínico e o grafo JSON completo. Durante o treinamento nos 140 casos, o desempenho é monitorado no conjunto de validação (`unsloth_val.json`) para controle de *overfitting* e seleção dos melhores hiperparâmetros.

#### Geração e Reconstrução dos Grafos

Na etapa de inferência sobre os 30 casos de teste inéditos, a ideia seria que o modelo ajustado recebe exatamente a mesma `instruction` utilizada no treinamento concatenada ao texto clínico de entrada, gerando assim a string JSON correspondente ao grafo.


### Arquitetura Seq2Matrix:

### 0. Pré-processamento

[Descrever o processamento dos dados, divisão dos casos em conjuntos de treinamento, validação e teste, tokenização, segmentação em janelas e demais procedimentos compartilhados entre as arquiteturas.]

### 1. Seq2Tags — Classificação de nós e arestas

A abordagem Seq2Tags parte da arquitetura desenvolvida no Projeto 2, incorporando um encoder baseado em modelo de linguagem para obter representações contextualizadas dos textos clínicos. A extração é realizada em duas etapas: identificação e classificação dos nós, seguida da classificação das relações entre pares de nós.

[Descrever o encoder utilizado, a arquitetura dos classificadores, as estratégias de treinamento, o processamento e os detalhes de implementação.]



### 3. Seq2Matrix — Predição direta de grafos

Diferentemente da Seq2Tags, que separa a classificação de nós e arestas em dois classificadores, e da Seq2Seq, que gera o grafo token a token, a Seq2Matrix prevê o grafo **de uma só vez**: um conjunto de nós e uma matriz de arestas entre eles, produzidos por uma única rede treinada de ponta a ponta.

**Inspiração.** A ideia de representar um grafo como matrizes de tamanho fixo vem de modelos generativos de grafos pequenos. O MolGAN (DE CAO; KIPF, 2018) gera moléculas diretamente como uma matriz de tipos de nó e um tensor de adjacência com o tipo de cada ligação (incluindo "sem ligação"), e o GraphVAE (SIMONOVSKY; KOMODAKIS, 2018) também decodifica um grafo de tamanho máximo pré-definido em um único passo. Aqui o contexto é diferente: o grafo não é gerado a partir de um vetor latente, mas **condicionado a um texto clínico**, e os nós precisam apontar para trechos do texto. Para isso, adotamos do DETR (CARION et al., 2020) o mecanismo de *queries* aprendidas, que "perguntam" ao texto quais entidades existem, e o pareamento húngaro com o gabarito, que dispensa qualquer ordem entre os nós. A Seq2Matrix contrasta com abordagens em duas etapas, como a de MELNYK; DOGNIN; DAS (2022), que gera os nós e só depois classifica as arestas.

**Arquitetura.**
- O texto é dividido em janelas de uma linha, e um encoder BERT (PubMedBERT) gera a representação de cada token.
- Um decoder com um número fixo de *queries* aprendidas (estilo DETR) atende aos tokens. Cada query representa um possível nó e prevê o seu tipo (os 7 tipos de nó ou `EMPTY`, "sem nó") e o início e o fim do trecho do texto a que ele se refere. O paciente ocupa um slot fixo.
- Os estados dos slots alimentam um classificador de arestas sobre **todos os pares**, produzindo a matriz de adjacência do grafo, em que cada par recebe um dos 10 tipos de relação ou `NO_EDGE`.
- Na inferência, uma query vira nó se não for prevista como `EMPTY`, e uma aresta existe se o par não for `NO_EDGE`. Uma máscara de esquema bloqueia relações incompatíveis com os tipos dos nós (como no modelo lógico), e queries que apontam para o mesmo trecho são deduplicadas. Por fim, os grafos das janelas são fundidos no grafo do caso.

```mermaid
flowchart TD
    classDef dado fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#01579b;
    classDef modelo fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#4a148c;
    classDef param fill:#fff9c4,stroke:#f9a825,stroke-width:2px,color:#5d4037;
    classDef treino fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#e65100;
    classDef infer fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#1b5e20;

    subgraph COMUM ["Treino e inferência"]
        T["Janela de texto<br/>string"]:::dado
        ENC["Encoder PubMedBERT<br/>H ∈ ℝ^(L × 768)"]:::modelo

        subgraph DECODER ["Decoder (camadas empilhadas)"]
            Q["Queries aprendidas (entrada do decoder)<br/>Q ∈ ℝ^(N × 768)<br/>slot 0 = paciente<br/>slots 1..N−1 = candidatos a nó"]:::param
            CAM["Em cada camada:<br/>1. self-attention entre as queries<br/>2. cross-attention nos tokens H<br/>saída: U ∈ ℝ^(N × 768)"]:::modelo
            Q --> CAM
        end

        NH["Cabeça de nós (slots 1..N−1)<br/>tipo + VAZIO: ℝ^((N−1) × 8)<br/>início, fim: ℝ^((N−1) × L)"]:::modelo
        EH["Cabeça de arestas (todos os pares)<br/>entrada: u_i ; u_j ; u_i−u_j ; u_i⊙u_j<br/>logits ∈ ℝ^(N × N × 11)"]:::modelo

        T --> ENC
        ENC -->|"H"| CAM
        CAM --> NH
        CAM --> EH
        ENC -.->|"H"| NH
    end

    subgraph TREINO ["Só no treino"]
        G["Gabarito<br/>paciente + M nós (tipo, início, fim)<br/>arestas (i, tipo, j)"]:::dado
        HUN["Húngaro nos slots 1..N−1 vs M nós<br/>(paciente já pareado ao slot 0)<br/>π: slots → nós ou VAZIO"]:::treino
        LOSS["Perda (escalar)<br/>nós: CE tipo (VAZIO com peso baixo) + CE posição<br/>arestas: focal CE em N × N reordenado por π"]:::treino
        G --> HUN --> LOSS
        G --> LOSS
    end

    subgraph INFER ["Só na inferência"]
        DECODE["argmax do tipo; descarta VAZIO<br/>posição: argmax de início e fim<br/>→ n nós: (tipo, texto do span)"]:::infer
        EDGE["Máscara de esquema + argmax<br/>descarta SEM_ARESTA<br/>→ arestas (i, tipo, j)"]:::infer
        GRAF["Grafo da janela → fusão das janelas<br/>→ grafo do caso"]:::infer
        DECODE --> GRAF
        EDGE --> GRAF
    end

    NH --> HUN
    NH --> LOSS
    EH --> LOSS
    LOSS -.->|"backprop"| CAM

    NH --> DECODE
    EH --> EDGE
    DECODE --> EDGE
```

| Símbolo | Significado |
|---|---|
| L | tokens da janela |
| N | slots por janela (1 paciente + N−1 candidatos) |
| M | nós reais no gabarito da janela (sem o paciente) |
| 8 | 7 tipos de nó (DISEASE, SYMPTOM, DRUG, EXAM, ANATOMY, EFFECT, RESULT) + VAZIO |
| 11 | 10 tipos de aresta + SEM_ARESTA |

**Decisões de projeto.**
- **Pareamento húngaro:** as queries não têm ordem natural, então a perda é calculada após alinhá-las ao gabarito de forma ótima. Sem isso, o modelo é forçado a aprender uma ordem arbitrária, e as ablações confirmaram a perda de desempenho.
- **Desbalanceamento:** quase todos os pares de nós não têm relação, e a maioria das queries não corresponde a nenhum nó. Por isso, usamos perda focal nas arestas e um peso reduzido para `EMPTY` na perda dos nós.
- **Encoder ajustado em conjunto:** treinar o encoder junto com o decoder foi a decisão de maior impacto; com poucos casos de treino, isso exige parada antecipada para controlar o *overfitting*.
- **Janelas curtas:** limitam o tamanho da matriz de arestas, ao custo de perder relações entre linhas diferentes.
- **Configuração escolhida em validação:** hiperparâmetros, limiares de decodificação e pesos da perda foram definidos por ablações (uma alteração por vez) no conjunto de validação, e o teste foi usado uma única vez ao final. Os resultados estão na seção *Resultados* e na comparação entre arquiteturas.

**Limitações.** O modelo só vê uma linha por vez, então relações entre linhas são perdidas; o número de nós por janela é limitado pelo de queries; e cada nó é associado a uma única menção por janela.

### 4. Avaliação dos modelos

[Descrever as métricas utilizadas, o protocolo de avaliação, as divisões de dados, os critérios de comparação, os experimentos realizados e os procedimentos para garantir uma comparação consistente entre as três arquiteturas.]

---

## Modelo Lógico

![Modelo lógico de grafos](docs/modelo-logico.png)

Mantivemos a mesmo modelo lógico em relação aos projetos anteriores, mas como usamos o dataset do Maccrobat, fizemos um script para fazer a conversão dos dados anotados para o nosso mode.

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

### Seq2seq

Foi utilizado o dataset **MACCROBAT** para realizar o fine-tuning dos seguintes modelos de linguagem:

* `Qwen3VL-2B-Instruct-unsloth-bnb-4bit`
* `Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit`
* `Llama-3.2-1B-Instruct-unsloth-bnb-4bit`

O processo de fine-tuning foi conduzido utilizando a plataforma open-source [Unsloth](https://unsloth.ai/).

---

## Resultados

### Seq2seq
Conforme apresentado durante a apresentação, essa abordagem não foi capaz de apresentar resultados relevantes dado o poder computacional disponível.

[Apresentar os principais resultados obtidos no projeto, incluindo os resultados dos experimentos com as três arquiteturas, as métricas de avaliação, os resultados da aplicação e as principais observações.]

<!-- Inserir gráficos, tabelas e imagens dos resultados -->

![Resumo dos resultados](reports/figures/results_summary.png)

[Complementar com a discussão dos resultados, limitações observadas e principais aprendizados.]

---

## Como Modelos de Linguagem foram Usados

O principal modelo de linguagem usado foi o Claude (Sonnet 5.5), junto com o Gemini. Este foi usado IA como ajuda para códigos mais manuais e que não dizem respeito à disciplina de NLP.

---

## Referências Bibliográficas

CARION, Nicolas et al. *End-to-End Object Detection with Transformers*. 2020. Disponível em: https://arxiv.org/abs/2005.12872. Acesso em: 30 nov. 2026.

MELNYK, Igor; DOGNIN, Pierre; DAS, Payel. *Knowledge Graph Generation From Text*. 2022. Disponível em: https://arxiv.org/abs/2211.10511. Acesso em: 30 nov. 2026.

SIMONOVSKY, Martin; KOMODAKIS, Nikos. *GraphVAE: Towards Generation of Small Graphs Using Variational Autoencoders*. 2018. Disponível em: https://arxiv.org/abs/1802.03480. Acesso em: 30 nov. 2026.

DE CAO, Nicola; KIPF, Thomas. *MolGAN: An implicit generative model for small molecular graphs*. 2018. Disponível em: https://arxiv.org/abs/1805.11973. Acesso em: 30 nov. 2026.
