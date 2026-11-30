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
![Arquitetura do projeto](docs/fluxo_seq2tags.png)

Pipiline executavel do modelo: notebooks/seq2tags_pipeline.ipynb

#### 0. Representação do texto com embeddings

A principal adaptação da Seq2Tags em relação ao Projeto 2 foi a utilização de embeddings contextuais para representar o texto clínico. Em vez de construir a entrada dos classificadores a partir apenas de características lexicais, como forma das palavras, n-gramas e regras de correspondência, a arquitetura utiliza o PubMedBERT para produzir uma representação vetorial para cada subtoken do relato.

Esses embeddings capturam informações do contexto em que cada termo aparece e permitem que o mesmo modelo seja usado para representar entidades no classificador de nós e pares de entidades no classificador de arestas. O texto é processado pelo modelo `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, pré-treinado em literatura biomédica e clínica. Para textos mais longos, o processo é realizado por janelas com sobreposição, preservando os limites em caracteres dos casos.

A partir dessa representação, os embeddings tornam-se os dados de entrada dos classificadores treinados no Projeto 3. Dessa forma, a Seq2Tags mantém a divisão em duas etapas — extração dos nós e classificação das arestas —, mas substitui parte das regras manuais e das features diretamente definidas pela equipe por representações aprendidas por um modelo de linguagem.

#### 1. Classificador de nós

A abordagem Seq2Tags mantém a estrutura em duas etapas da arquitetura do Projeto 2: primeiro o modelo identifica e classifica as entidades do texto; em seguida, classifica as relações entre elas. O que muda no Projeto 3 é a origem dos dados de treino e a representação utilizada para os textos.

No Projeto 2, o classificador de nós poderia ser treinado com rotulação fraca. Um dicionário baseado em termos MeSH era utilizado para encontrar candidatos no texto e atribuir rótulos aproximados, de modo que um classificador aprendesse a partir dessas referências geradas automaticamente. Essa estratégia podia acelerar a anotação, mas podia introduzir ruído devido às correspondências parciais, às ambiguidades entre termos e às regras utilizadas na geração dos rótulos.

No Projeto 3, essa etapa de supervisão fraca deixou de ser necessária para o classificador de nós. O dataset MACCROBAT já possui anotações manuais de entidades nos arquivos `.ann`, incluindo o texto da menção e seus limites no caso clínico. Assim, as tags utilizadas no treino são obtidas diretamente das entidades anotadas, sem depender da geração aproximada de rótulos por um dicionário.

As classes originais do MACCROBAT são convertidas para o esquema compartilhado do projeto, no qual as entidades previstas pelo classificador são agrupadas em sete tipos:

- `DISEASE`
- `SYMPTOM`
- `DRUG`
- `EXAM`
- `ANATOMY`
- `EFFECT`
- `RESULT`

O nó `PATIENT` também faz parte do modelo lógico, mas não é previsto como um trecho do texto pelo classificador Seq2Tags. O paciente é tratado separadamente na construção do grafo e recebe as relações correspondentes a sua menção ou presença no caso.

Os embeddings produzidos pelo PubMedBERT são utilizados como entrada do classificador de nós. Cada subtoken recebe um vetor contextualizado e é associado a uma tag BIO:

- `B-TIPO` indica o início da entidade;
- `I-TIPO` indica sua continuação;
- `O` indica que o subtoken não pertence a uma entidade.

Depois da classificação, as tags são corrigidas para evitar sequências BIO inválidas e convertidas em entidades por meio dos limites em caracteres do texto. Cada entidade passa a conter seu tipo, texto e posição no caso clínico.

O classificador utilizado foi uma Regressão Logística Multinomial aplicada aos embeddings densos do PubMedBERT. Foi necessário aplicar `StandardScaler` aos vetores antes do treino, além de utilizar pesos balanceados por classe para compensar o grande número de subtokens rotulados como `O`.

Dessa forma, a Seq2Tags continua seguindo uma abordagem baseada em etapas, mas substitui features lexicais e rotuladores fracos por embeddings contextuais pré-treinados em texto biomédico e por uma referência anotada diretamente.

#### 2. Classificador de arestas
No Projeto 2, o classificador de arestas recebia pares candidatos formados pelas entidades extraídas e utilizava uma combinação de tipos, distância, ordem das entidades, n-gramas, contexto textual e PMI. Além disso, o conjunto de treino era produzido por rotulação fraca, com as relações não existentes recebendo o rótulo NONE.

Na Seq2Tags, essa etapa foi adaptada para operar sobre embeddings fornecidos pelo PubMedBERT. Para cada entidade do par, é calculada a média dos embeddings dos subtokens que compõem seu trecho no texto. Cada exemplo de aresta é representado pela concatenação:

```text
[v_a; v_b; |v_a-v_b|; d]
```

onde (v_a) e (v_b) são os vetores das entidades e (d) é uma medida normalizada da distância entre elas no texto.

Os pares positivos são obtidos diretamente das relações anotadas no MACCROBAT. Os pares negativos correspondem a pares de entidades próximas no texto que não possuem uma relação no gabarito. No conjunto de treino, foi possível limitar a quantidade de pares negativos para reduzir o forte desbalanceamento entre arestas reais e pares sem relação.

O classificador de arestas também utiliza Regressão Logística com normalização e pesos balanceados. A saída é um dos dez tipos de relação definidos no modelo lógico ou NO_EDGE:

- `FAMILY_HISTORY`
- `PERSONAL_HISTORY`
- `DIAGNOSED_WITH`
- `HAS_SYMPTOM`
- `TAKES`
- `UNDERGOES`
- `OCCURS_IN`
- `AFFECTS`
- `REVEALS`
- `HAS_EFFECT`

Uma adaptação importante foi a introdução da máscara de esquema. Sem essa restrição, o modelo poderia atribuir a um par uma relação incompatível com os tipos das entidades. Por exemplo, uma aresta UNDERGOES poderia ser prevista entre tipos diferentes de `PATIENT -> EXAM`, mesmo quando não existe essa assinatura no modelo lógico.

A máscara recebe os tipos da origem e do destino e consulta as relações permitidas pelo esquema:

```py
allowed_edge_types(src_type, dst_type)
```

Em seguida, inclui NO_EDGE como opção e mantém apenas as classes permitidas durante a escolha da probabilidade máxima:

```py
allowed = allowed_edge_types(src_type, dst_type) + NO_EDGE
best = argmax(proba[c] para c in allowed)
```

Assim, a máscara não altera o processo de inferência de probabilidades, mas impede que o classificador produza combinações estruturalmente inválidas. Ela também garante coerência entre o classificador de arestas e a representação final como GraphEdge.

Na implementação atual, as arestas são treinadas e avaliadas utilizando as entidades ouro do MACCROBAT. O encadeamento completo entre entidades previstas pelo classificador de nós e arestas previstas ainda constitui uma etapa a ser integrada no pipeline ponta a ponta.

#### 3. Resultados gerais e possíveis melhorias
A avaliação foi realizada em 30 casos de teste separados dos casos utilizados no treinamento e na validação. Para os nós, a correspondência exige igualdade simultânea de tipo e limites exatos da entidade.

O classificador obteve:

- F1 micro de nós: *44,6%* 
- Recall micro de nós: *64,9%*
- Precisão micro de nós: *33,9%*

Os resultados por classe mostram maior estabilidade em tipos frequentes e menos ambíguos, como PATIENT, F1 de 95,1%, e DRUG, F1 de 63,1%. Por outro lado, o modelo produz um número excessivo de entidades: foram previstas 4230 nós, contra 2214 nós no gabarito. Isso indica que o recall é relativamente bom, mas muitos falsos positivos são introduzidos.

Nesse conjunto de teste não existem entidades ouro da classe EFFECT, e o modelo ainda prediz sete menções dessa classe. Isso reforça a necessidade de avaliar tanto o conjunto completo quanto a cobertura real de cada classe.

Para as arestas positivas, o modelo obteve:

- F1 micro: *78,6%*
- Recall micro: *90,6%*
- Precisão micro: *69,5%*

Os melhores resultados foram observados em TAKES, F1 de 100%, UNDERGOES, 99,6% —, HAS_SYMPTOM, 97,8%, e DIAGNOSED_WITH, 94,7%. As relações com menos exemplos ou maior ambiguidade, como PERSONAL_HISTORY, AFFECTS e OCCURS_IN, apresentaram desempenho inferior. PERSONAL_HISTORY, por exemplo, obteve F1 de apenas 40%, enquanto AFFECTS obteve 46,8%.

O uso do MACCROBAT eliminou grande parte da dependência de supervisão fraca na classificação de nós. Ainda assim, os principais desafios permanecem no desbalanceamento das classes, na precisão dos limites das entidades e na propagação de erros entre as duas etapas do pipeline.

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

![](docs/diagrama_seq2matrix.png)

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

Anteriormente, realizamos um teste utilizando o modelo lógico do MACCROBAT. Ao testar o Seq2Tags, o modelo mais leve, na etapa de classificação de nós, notamos que as classes estavam excessivamente fragmentadas, dificultando a obtenção de exemplos suficientes para o treinamento. Por esse motivo, optamos por manter o modelo lógico elaborado pela equipe e realizar o mapeamento das entidades do MACCROBAT para esse modelo.

---

## Análises que podem ser realizadas

A partir das arquiteturas desenvolvidas e dos grafos extraídos, podem ser realizadas diferentes análises, tanto para comparar o desempenho dos modelos quanto para explorar o conhecimento clínico estruturado.

### 1. Comparação entre arquiteturas de extração

<!-- Inserir gráficos comparativos -->

![Comparação geral entre modelos](reports/figures/comparison_overall.png)

![Comparação por tipo de nó](reports/figures/comparison_nodes.png)

![Comparação por tipo de aresta](reports/figures/comparison_edges.png)

De forma geral, o Seq2Matrix obteve melhor desempenho na identificação dos nós, com F1 micro de **68,9%**, contra **44,6%** no Seq2Tags. O modelo Seq2Matrix também apresentou melhor precisão e recall por esse critério. Por tipo de nó, a vantagem do Seq2Matrix foi observada em todas as classes presentes no teste, com destaque para RESULT (**73,2%**, contra **43,3%**), DRUG (**80,2%**, contra **63,1%**) e SYMPTOM (**68,7%**, contra **39,5%**). O Seq2Tags tende a superidentificar entidades: foram previstos 4199 nós sem contar PATIENT, contra 2424 pelo Seq2Matrix, apesar de o número de nós ouro ser semelhante. Essa diferença indica maior recall em algumas classes no Seq2Tags, mas também uma quantidade maior de falsos positivos.

No conjunto positivo de arestas, o Seq2Tags obteve F1 micro de **78,6%**, superior aos **58,9%** do Seq2Matrix. O Seq2Tags apresentou bons resultados em relações frequentes e bem definidas pelo esquema, como TAKES (**100,0%**), UNDERGOES (**99,6%**), HAS_SYMPTOM (**97,8%**) e DIAGNOSED_WITH (**94,7%**). O Seq2Matrix obteve seu melhor desempenho em TAKES (**81,9%**) e UNDERGOES (**67,1%**), mas teve queda relevante em relações semânticas menos frequentes.

Ao separar as relações, o desempenho nas arestas semânticas foi próximo: F1 de **45,6%** no Seq2Tags e **45,9%** no Seq2Matrix. Nas arestas do paciente, o Seq2Tags obteve F1 de **98,0%**, contra **66,7%** no Seq2Matrix. Os melhores exemplos do Seq2Matrix foram as relações HAS_SYMPTOM, TAKES e UNDERGOES, enquanto a maior dificuldade compartilhada pelas duas arquiteturas foi a extração correta das relações menos frequentes, como AFFECTS, OCCURS_IN e PERSONAL_HISTORY.

Esses resultados devem ser interpretados com uma ressalva metodológica. No Seq2Tags, as arestas foram avaliadas a partir dos nós ouro do MACCROBAT, enquanto o Seq2Matrix foi avaliado ponta a ponta a partir do texto. Dessa forma, o desempenho mais alto do Seq2Tags nas arestas não representa necessariamente um pipeline completo mais preciso, pois não considera erros na etapa anterior de identificação dos nós. Uma comparação conclusiva exigirá que as três arquiteturas sejam executadas sobre os mesmos casos e avaliadas com o mesmo processo de reconstrução e comparação dos grafos.

### 2. Análise qualitativa dos grafos extraídos

#### 2.1 Seq2Tags

Como exemplo qualitativo, foi utilizado o documento `24781756` do conjunto de validação. Nesse caso, o grafo previsto contém **94 nós** e **76 arestas**. Todos os nós utilizados nessa reconstrução são nós ouro do MACCROBAT, pois o pipeline atual ainda não encadeia automaticamente a saída prevista pelo classificador de nós com o classificador de arestas. Por esse motivo, a análise a seguir avalia principalmente o comportamento da classificação das arestas e a coerência estrutural da máscara de esquema.

O modelo acertou relações frequentes e explicitamente representadas no texto, como `Apgar -> REVEALS -> 9`, `Metabolic work up -> REVEALS -> normal`, `male -> UNDERGOES -> US`, `male -> HAS_SYMPTOM -> cardiomegaly` e `hemorrhage -> OCCURS_IN -> occipital region`. Essas predições mostram que o classificador conseguiu recuperar associações próximas, com tipos compatíveis com o esquema. Na maioria delas, o tipo de aresta também mantém a assinatura correta entre origem e destino.

A comparação com o grafo ouro permite observar falsos positivos. Por exemplo, o modelo passou a prever `Apgar -> REVEALS -> 32 cm`, `head circumference -> REVEALS -> 9`, `tricuspid regurge -> OCCURS_IN -> cortical` e `cardiomegaly -> OCCURS_IN -> Chest | chest`. Algumas dessas relações ligam entidades realmente presentes no texto, mas fazem associações incorretas ou incluem valores que não devem estar relacionados à menção considerada.

Também existem omissões relevantes: o grafo ouro contém arestas como `male -> UNDERGOES -> Pathology`, `male -> UNDERGOES -> Hearing test`, `male -> DIAGNOSED_WITH -> shunt malfunctioning`, `male -> DIAGNOSED_WITH -> blindness` e `ultrasound -> REVEALS -> normal`, que não aparecem na previsão. Há ainda casos em que uma entidade participa de uma relação correta, mas com associação incompleta, como `ammonia -> REVEALS -> 277 μm` no ouro e `ammonia -> REVEALS -> elevated` na previsão.

Apesar desses erros, o grafo previsto apresentou validação estrutural coerente: não foram encontrados problemas no esquema e todas as 76 arestas respeitaram a combinação de tipos permitida pelo modelo lógico. Esse resultado confirma o efeito da máscara de esquema: ela impede arestas inválidas, mas não elimina falsos positivos ou omissões entre pares estruturalmente válidos.

<!-- Inserir exemplos de grafos -->

### 3. Exploração do grafo de conhecimento

[Descrever as análises possíveis a partir do grafo de conhecimento, como distribuição de entidades, relações entre doenças e sintomas, exames associados, estruturas anatômicas, medicamentos e demais informações disponíveis.]

---

## Aplicação Gráfica

A aplicação gráfica desenvolvida tem como objetivo facilitar a utilização e exploração do grafo de conhecimento clínico, com foco em uma interface acessível a profissionais da área médica. A ferramenta reúne funcionalidades de busca, visualização de estatísticas, submissão de novos casos e comparação de casos clínicos.

### 1. Busca e exploração de casos clínicos

O Diplografo permite explorar os casos carregados a partir das entidades que eles contêm. Na aba de frequência, é possível buscar por nome ou tipo de entidade (doença, sintoma, medicamento, exame etc.), com normalização opcional de acentos e maiúsculas, e combinar a busca com filtros por tipo, número mínimo de aparições e arquivos ativos. Ao selecionar uma entidade, um painel lateral mostra as grafias agrupadas, as relações de entrada e saída e em quais casos ela aparece, permitindo navegar de uma entidade para suas vizinhas.

Cada caso é representado como um grafo, e a aba de visualização o exibe de forma interativa, com zoom, arrastar nós, destaque de vizinhos e busca de nós dentro do grafo. É possível ver um caso isolado (grafo específico) ou a união de vários (grafo global), com a opção de exibir ou ocultar cada caso, além de dois layouts: orgânico e organizado por ontologia clínica. Uma tabela de relações complementa a exploração, listando as triplas únicas (origem, relação, destino) com filtro por tipo de relação.

<!-- Inserir capturas de tela -->

![Interface de busca](reports/figures/app_search.png)

### 2. Visualização de estatísticas

A tela principal apresenta um resumo quantitativo com o número de entidades únicas, o total de ocorrências, os arquivos ativos e a entidade mais frequente. Um gráfico de barras exibe as dez entidades de maior destaque, e o usuário pode alternar a métrica entre ocorrências totais, número de casos distintos em que a entidade aparece e número de conexões no grafo. Uma tabela ordenável detalha esses mesmos indicadores para todas as entidades.

Como todas as estatísticas consideram apenas os arquivos marcados como ativos, é simples recortar a análise por grupo de casos, por exemplo comparando apenas os de uma especialidade. Os resultados da tabela de frequência podem ser exportados em CSV ou JSON, e as relações, em CSV, para análise em outras ferramentas.

<!-- Inserir capturas de tela -->

![Interface de estatísticas](reports/figures/app_statistics.png)

### 3. Inserção de novos casos clínicos

Um conceito futuro seria a aplicação permitir que o usuário submeta um novo caso clínico em formato textual. O texto seria processado pelo modelo de extração selecionado, que geraria uma representação estruturada em grafo, posteriormente armazenada no banco de dados.

Atualmente a aplicação permite apenas a submição de casos já processados no formato JSON, o novo caso inserido entra nas estatísticas gerais, junto dos demais grafos, no grafo global e tem seu grafo próprio montado. A aplicação não armazena os grafos de forma persistente, se ela for fechada, os grafos deverão ser submetidos novamente, também existem 3 grafos pré carregados que se o usuário pode optar por utilizá-los para testar as funcionalidades da ferramenta.
[Descrever o fluxo de submissão, o processamento do texto, a integração com o modelo, a geração do grafo e seu armazenamento.]

<!-- Inserir capturas de tela -->

![Interface de inserção de caso](reports/figures/app_submission.png)

### 4. Comparação e busca de casos semelhantes

A comparação é feita no grafo global, entidades compartilhadas entre casos conectam seus subgrafos, e a tabela de frequência indica em quantos casos cada entidade aparece e em quais. Isso já permite identificar, por exemplo, quais condições e medicamentos são comuns a vários pacientes.

A estrutura de dados atual favorece o cálculo de similaridade entre casos a partir dos conjuntos de entidades e triplas, além de uma visão lado a lado de dois casos. Uma limitação a considerar é que sinônimos clínicos (como "HAS" e "Hipertensão Arterial Sistêmica") só seriam reconhecidos como equivalentes com o uso de terminologias padronizadas.

<!-- Inserir capturas de tela -->

![Interface de comparação de casos](reports/figures/app_comparison.png)

### 5. Arquitetura da aplicação

O Diplografo é uma aplicação web de página única, executada inteiramente no navegador, construída com React, TypeScript, Vite e Tailwind CSS. Não há backend: o código se organiza em tipos de dados, uma camada de domínio com a ontologia médica (tipos de nós e de relações), um módulo de leitura e agregação dos JSONs e os componentes de interface. O estado global fica no componente principal, e as visões derivadas (tabelas, estatísticas e grafos) são recalculadas a partir dos arquivos carregados.

Os componentes de visualização, incluindo o gráfico de barras e o grafo interativo com layout de força, são implementados diretamente em SVG, sem bibliotecas externas de gráficos ou grafos. Isso mantém a aplicação leve, mas o desempenho tende a cair em grafos com muitos nós. A navegação entre as telas é controlada por estado, sem roteador, e a ausência de persistência faz com que a sessão seja volátil.

Observação: a ferramenta foi feita com auxílio da LLM Gemini, através do Google AI Studio, com instruções personalizadas para nosso modelo de grafo e funcionalidades que gostaríamos de implementar.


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
