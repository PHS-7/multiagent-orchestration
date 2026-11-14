# Protocolo Experimental

Comparação entre **baseline stateless acoplado** e a **arquitetura proposta
(MCP + LangGraph)** para pré-processamento de dados em ML. Ambos os cenários
recebem exatamente os mesmos dados ruidosos, as mesmas sementes e as mesmas
partições de treino/teste, de modo que qualquer diferença seja atribuível à
arquitetura — não aos dados.

> O protótipo **não usa LLM real**: o fluxo do orquestrador é determinístico
> (plano declarativo). Nas rodadas comparativas (`run_all`) a decisão humana é
> simulada (`approve`); a pausa HITL real, com checkpoint durável e retomada em
> outro processo, é avaliada no experimento de governança (seção 6.2).

## 0. Preparação dos dados brutos

Os CSVs brutos não são versionados. Antes de qualquer execução, prepare-os:

```bash
poetry run python -m src.experiments.prepare_raw_datasets
```

O script garante `datasets/raw/` e grava:

- `california.csv` e `california_housing.csv` (mesmo conteúdo; o primeiro é o
  nome canônico esperado por `run_all --dataset california`), obtidos via
  `sklearn.datasets.fetch_california_housing`;
- `titanic.csv`, que **não** possui fonte automática confiável configurada.
  Para o Titanic, escolha:
  - `--titanic-source <CAMINHO_CSV>`: copia um Titanic real existente;
  - `--synthetic-titanic`: gera um Titanic **sintético** (semente fixa),
    sinalizado no relatório como destinado **apenas a smoke test** — nunca a
    resultados finais.

Arquivos já presentes não são sobrescritos (use `--force` para forçar). O script
não baixa dados de URLs arbitrárias.

## 1. Datasets

| Dataset | Tarefa | Coluna alvo |
|---|---|---|
| Titanic | Classificação | `Survived` |
| California Housing | Regressão | `MedHouseVal` |

Os datasets brutos ficam em `datasets/raw/<dataset>.csv`. Os scripts são
genéricos: qualquer CSV pode ser usado informando `--input`, `--target` e
`--task`. Os datasets reais não são versionados no repositório.

## 2. Sementes (seeds)

Uma semente inteira (`--seed`, padrão `42`) governa **toda** a aleatoriedade:

- geração de ruído sintético (`numpy.random.default_rng(seed)`);
- partição treino/teste do downstream (`train_test_split(random_state=seed)`).

Mesma semente ⇒ mesmo dataset ruidoso ⇒ mesma partição ⇒ resultados
reproduzíveis.

## 3. Versões de ruído sintético

`generate_noise.py` insere, de forma controlada e reprodutível:

- **valores ausentes**: fração das células (colunas não protegidas) → `NaN`;
- **duplicatas**: fração das linhas duplicadas (cópias exatas);
- **inconsistência de formatação** em colunas categóricas (troca de caixa).

A coluna alvo é protegida (não recebe ruído), preservando a avaliação
downstream. O dataset original **nunca** é sobrescrito.

## 4. Cenários avaliados

| Cenário | Execução | Acoplamento |
|---|---|---|
| `baseline` | `src/baseline/stateless_pipeline.py` | importação direta de `tools.py` |
| `mcp` | orquestrador LangGraph + cliente MCP | ferramentas via protocolo MCP (stdio) |

Fluxo funcional comum: profile → remove_duplicates → impute → validate →
(HITL) → normalize → encode → finalize.

### 4.1 Orquestrador guiado por plano (cenário `mcp`)

O orquestrador não contém nomes de ferramentas nem de servidores:

- **servidores**: lidos de `configs/mcp_servers.json` (esquema `mcpServers`,
  o mesmo do `.mcp.json`; `"python"` = interpretador corrente);
- **ferramentas**: descobertas em tempo de execução via `tools/list`
  (`src/orchestrator/registry.py`);
- **etapas**: plano declarativo em JSON (`configs/pipelines/default.json`),
  validado contra as ferramentas descobertas antes de qualquer execução
  (`src/orchestrator/plan.py`);
- **contrato de ferramentas de dataset**: quem declara `input_path` recebe o
  dataset corrente; quem declara `output_path` gera um novo dataset, que passa
  a ser o corrente. O plano não informa esses dois parâmetros.

Grafo LangGraph: `validate_plan → execute_step (por passo) → human_review
(onde o plano indicar) → finalize`. O plano padrão reproduz exatamente as
ferramentas, argumentos e nomes de arquivo do baseline — as saídas finais dos
dois cenários são idênticas byte a byte.

Usar outro plano: `poetry run python -m src.experiments.run_all --dataset
titanic --seed 42 --plan configs/pipelines/<plano>.json`.

Consequência para as tarefas de mudança: trocar parâmetros, reordenar etapas
ou acrescentar uma ferramenta/servidor que siga o contrato altera apenas
`configs/` (e o servidor novo), não `src/orchestrator/`. Isso é verificado em
`tests/integration/test_langgraph_orchestrator.py` (servidor de terceiros em
`tests/fixtures/extra_mcp_server.py` incluído só por configuração).

## 5. Diretórios

```
datasets/raw/                      # entrada bruta
datasets/noisy/                    # dataset ruidoso (compartilhado)
datasets/processed/baseline/       # saída do baseline
datasets/processed/mcp/            # saída do orquestrador MCP
artifacts/reports/{baseline,mcp}/  # relatórios por cenário
artifacts/reports/final_experiment_report.json
artifacts/metrics/                 # data_metrics.{csv,json}, software_metrics.{csv,json}
artifacts/downstream/              # downstream_metrics.{csv,json}
artifacts/change_impact/           # change_impact.{csv,json}
artifacts/governance/              # governance.csv, governance_<dataset>_seed<seed>.json
change_tasks/                      # change-sets das tarefas de mudança
```

## 6. Métricas coletadas

- **Software** (`collect_software_metrics.py`): por componente (`baseline`,
  `orchestrator_mcp`, `mcp_servers`): nº de arquivos, LOC/SLOC, complexidade
  ciclomática (Radon), nº de importações diretas de `tools.py` e flag
  `imports_tools_directly`. *Indicadores indiretos de impacto de mudança — não
  medidas absolutas de desacoplamento.*
- **Qualidade dos dados** (`collect_data_metrics.py`): linhas, colunas,
  ausentes por coluna e proporção, duplicatas, tipos e estatísticas numéricas,
  para `raw`, `noisy`, `baseline` e `mcp`.
- **Downstream** (`evaluate_downstream.py`): classificação →
  accuracy/precision/recall/f1; regressão → MAE/RMSE/R².
- **Impacto de mudança** (`change_impact.py`): ver seção 6.1.

### 6.1 Experimento de impacto de mudança

Tarefas controladas de modificação da metodologia, versionadas em
`change_tasks/<tarefa>/` como change-sets por cenário (`baseline.patch`,
`mcp.patch`) e descritas em `task.json`:

| Tarefa | Mudança |
|---|---|
| T1 | substituir a imputação por média pela imputação KNN (novo componente `knn_imputer`; no MCP, novo servidor) |
| T2 | adicionar tratamento de outliers por IQR (`clip_outliers`) após a imputação |
| T3 | trocar a normalização MinMax por Z-Score |

Para cada tarefa x cenário: ΔLOC (adicionadas + removidas) e arquivos
alterados por componente (orquestrador, ferramentas, configuração), ΔCC e
referências diretas a ferramentas concretas no orquestrador (antes/depois) e
necessidade de reimplantar o orquestrador. Orquestrador do baseline:
`src/baseline/`; da arquitetura proposta: `src/orchestrator/`.

Validade funcional: cada patch é aplicado numa cópia temporária e o cenário
modificado roda sobre um dataset sintético fixo. Exige-se que a saída mude em
relação à original e que os dois cenários modificados produzam saídas
idênticas (SHA-256) — as mudanças são equivalentes.

```bash
poetry run python -m src.experiments.change_impact   # -> artifacts/change_impact/
```

Os change-sets são determinísticos (uma observação por tarefa x cenário);
os resultados são descritivos. O relatório registra o commit-base e se a
árvore estava limpa.

### 6.2 Experimento de governança (HITL, checkpoint e auditoria)

`src/experiments/governance.py` avalia a persistência de estado, a retomada
por checkpoint e o registro das decisões humanas no cenário `mcp`. Com
`human_decision="pending"`, o nó `human_review` pausa o grafo (`interrupt` do
LangGraph); o estado fica em SQLite (`SqliteCheckpointSaver`) e a execução só
continua quando a decisão é fornecida.

Cada cenário usa **dois processos** do sistema operacional (`start` e
`resume`), com servidores MCP encerrados e reconectados entre eles:

| Cenário | Descrição |
|---|---|
| G0 | referência sem pausa (decisão simulada `approve`) |
| G1 | pausa → novo processo → retomada com aprovação |
| G2 | pausa → novo processo → retomada com rejeição |

Medidas: checkpoints persistidos na pausa e ao final, operações antes e depois
da retomada, operações reexecutadas, preservação (SHA-256 e `mtime`) dos
artefatos anteriores à pausa, estado final, registro da decisão (revisor,
comentário, instante) e equivalência da saída final com a referência (G1).
O baseline não tem ponto de pausa nem estado persistido: registra-se que
interrompê-lo no ponto equivalente exige reexecutar as etapas anteriores.

```bash
poetry run python -m src.experiments.governance run --dataset titanic --seed 42
poetry run python -m src.experiments.governance run --dataset california --seed 42
# -> artifacts/governance/governance.csv e governance_<dataset>_seed<seed>.json
```

Uma resposta de revisão não reconhecida nunca é tratada como aprovação.

## 7. Formato dos relatórios

Todo relatório de execução carrega o envelope comum:

```json
{ "scenario": "...", "dataset": "...", "seed": 42, "timestamp_utc": "...", "...": "..." }
```

Métricas são salvas em JSON (detalhado) **e** CSV (resumo). O relatório final
(`final_experiment_report.json`) agrega ruído, baseline, MCP, métricas de
dados, downstream e software, além do campo `same_noisy_input`.

## 8. Reprodutibilidade

- Comando único: `poetry run python -m src.experiments.run_all --dataset titanic --seed 42`.
- Mesma semente ⇒ mesmo ruído (verificado por teste) e mesma partição.
- Baseline e MCP consomem **o mesmo arquivo** `datasets/noisy/<dataset>_seed<seed>.csv`.
- Nenhuma etapa sobrescreve o dataset original (guarda em `dataset_io.write_csv`).
- Todos os relatórios são auditáveis e serializáveis em JSON.
