# Protocolo Experimental

Comparação entre **baseline stateless acoplado** e a **arquitetura proposta
(MCP + LangGraph)** para pré-processamento de dados em ML. Ambos os cenários
recebem exatamente os mesmos dados ruidosos, as mesmas sementes e as mesmas
partições de treino/teste, de modo que qualquer diferença seja atribuível à
arquitetura — não aos dados.

> O protótipo **não usa LLM real**. No cenário multiagente (seção 4.2) cada
> agente decide por regras declarativas; no cenário de plano fixo (seção 4.1)
> o orquestrador executa uma sequência de etapas dada. Nas rodadas comparativas (`run_all`) a decisão humana é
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
| `mcp` (plano fixo) | orquestrador LangGraph + cliente MCP | ferramentas via protocolo MCP (stdio) |
| `agents` (multiagente) | supervisor LangGraph + agentes + cliente MCP | ferramentas via protocolo MCP (stdio) |

`baseline` e `mcp` executam as mesmas etapas fixas (o `mcp` é a condição de
controle do protocolo). `agents` é a arquitetura proposta: os agentes decidem
o tratamento de cada coluna.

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

### 4.2 Equipe de agentes (cenário `agents`)

Especificação declarativa em `configs/agents/*.json` (papel, servidores
permitidos, ferramenta de observação, regras `condição -> ação`, objetivo) e
`configs/teams/default.json` (membros em ordem: agente de limpeza, revisão
humana, agente de engenharia de variáveis; `max_attempts`).

- **ciclo do agente** (`src/orchestrator/supervisor.py`): `observe` (perfil do
  dataset corrente, com `column_profile` por coluna) -> `decide`
  (`src/orchestrator/team.py::RulePolicy`: primeira regra aplicável; cada regra
  dispara no máximo uma vez por ativação) -> `act` (ferramenta via MCP) -> nova
  observação; termina quando nenhuma regra se aplica;
- **supervisor**: `validate_team` (agentes x catálogo descoberto), `supervise`
  (registra o *handoff* e ativa o próximo membro), `verify` (confere o objetivo
  do agente; reativa até `max_attempts`, depois falha), `human_review`;
- **política de decisão**: interface `DecisionPolicy`; `RulePolicy` é a única
  implementação (uma política com LLM usaria a mesma interface);
- **contexto da tarefa**: `protected_columns` (ex.: a coluna alvo) é passado em
  tempo de execução e usado nas regras via `$context.protected_columns`.

Decisões (regra, ferramenta, argumentos, colunas, justificativa, instante) e
handoffs ficam no estado e, portanto, nos checkpoints.

```bash
poetry run python -m src.experiments.multiagent --dataset titanic --seeds 1-10
poetry run python -m src.experiments.multiagent --dataset california --seeds 1-10
poetry run python -m src.experiments.diagnose_identifiers
# -> artifacts/multiagent/{runs,decisions,metrics,summary}.csv
```

`multiagent.py` roda baseline e equipe sobre o mesmo ruído e compara dados e
downstream (diferenças pareadas e Wilcoxon). Em regressão, `nmae`/`nrmse` são
os erros divididos pela amplitude do alvo, pois o baseline normaliza o alvo e
a equipe o protege.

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
artifacts/governance/              # governance.csv, governance_<modo>_<dataset>_seed<seed>.json
artifacts/multiagent/              # runs.csv, decisions.csv, metrics.csv, summary.csv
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
`mcp.patch`, `agents.patch`) e descritas em `task.json`. No cenário `agents` a
mudança é feita nas regras dos agentes (`configs/agents/`); como a equipe
decide por coluna, sua saída não é comparada byte a byte com a dos cenários de
etapas fixas:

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
# modo equipe (pausa na passagem de trabalho entre agentes)
poetry run python -m src.experiments.governance run --dataset titanic --seed 42 --team configs/teams/default.json
poetry run python -m src.experiments.governance run --dataset california --seed 42 --team configs/teams/default.json
# modo plano fixo
poetry run python -m src.experiments.governance run --dataset titanic --seed 42
# -> artifacts/governance/governance.csv e governance_<modo>_<dataset>_seed<seed>.json
```

Uma resposta de revisão não reconhecida nunca é tratada como aprovação.

### 6.3 Experimento de reativação (falha induzida)

Nos experimentos principais o agente de limpeza atinge o objetivo na primeira
ativação. Para exercitar a reativação pelo supervisor, a falha é induzida pela
configuração do agente, em `configs/experiments/`:

- `equipe_reativacao.json`: o agente de limpeza só trata colunas categóricas
  quando reativado (condição `$attempt > 1`); o objetivo falha na primeira
  ativação e é atingido na segunda;
- `equipe_esgotamento.json`: o agente de limpeza não tem regras para colunas
  categóricas; o supervisor encerra com falha após `max_attempts` ativações.

```bash
poetry run python -m src.experiments.reactivation --seeds 1-10
# -> artifacts/reactivation/reactivation.{csv,json}
```

### 6.4 Tempo de execução

Tempo de relógio dos três cenários sobre o mesmo dataset ruidoso, separado em
conexão aos servidores e execução. Uma execução de aquecimento por dataset é
descartada. Os valores dependem da máquina.

```bash
poetry run python -m src.experiments.timing --seeds 1-10
# -> artifacts/timing/{timing,summary}.csv e timing.json
```

### 6.5 Diagnóstico das colunas de identificadores (Titanic)

Análises pós-hoc sobre as saídas de `src.experiments.multiagent`:
`diagnose_identifiers` reavalia o baseline sem as colunas derivadas de nome,
bilhete e cabine; `diagnose_identifier_signal` separa essas colunas por origem
e entre valores compartilhados e únicos, e testa a explicação alternativa de
que o ganho vem de saber se a cabine foi informada.

```bash
poetry run python -m src.experiments.diagnose_identifier_signal
# -> artifacts/multiagent/titanic_identifier_signal.{csv,json}
```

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
