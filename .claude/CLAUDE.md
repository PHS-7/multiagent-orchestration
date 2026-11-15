# Projeto: Arquitetura Multiagente Stateful com MCP para Pré-processamento de Dados em ML

Este projeto implementa um protótipo experimental para comparar duas abordagens:

1. Baseline stateless com ferramentas acopladas via chamadas diretas/function calling.
2. Arquitetura proposta com LangGraph, cliente MCP e servidores MCP especializados.

## Stack obrigatória

- Python 3.10+
- Poetry
- PyTest
- Radon
- Pandas
- scikit-learn
- MCP Python SDK
- LangGraph
- SQLite para checkpoints

## Estrutura

- src/servers/data_cleaner: servidor MCP de limpeza de dados
- src/servers/feature_engineer: servidor MCP de engenharia de variáveis
- src/orchestrator: cliente MCP e grafo LangGraph
- configs: servidores MCP (mcp_servers.json) e planos declarativos do orquestrador (pipelines/)
- change_tasks: change-sets (patches) das tarefas de mudança, medidos por src/experiments/change_impact.py
- src/orchestrator/supervisor.py e team.py: supervisor e agentes com decisão por regras (cenário multiagente); graph.py e plan.py: executor de plano fixo (controle)
- configs/agents e configs/teams: especificação dos agentes e da equipe
- src/experiments/multiagent.py: baseline x equipe de agentes (decisões, dados, downstream)
- src/experiments/governance.py: experimento de governança (pausa HITL real, checkpoint SQLite, retomada em outro processo)
- src/baseline: implementação stateless acoplada
- src/experiments: scripts experimentais
- tests/unit: testes unitários
- tests/contract: testes de contrato dos servidores MCP
- tests/integration: testes LangGraph + MCP
- tests/regression: testes sobre datasets processados

## Regras arquiteturais

- O orquestrador não deve importar diretamente funções internas dos servidores MCP.
- O baseline pode importar ferramentas diretamente.
- Servidores MCP devem expor ferramentas com contratos claros.
- Toda ferramenta deve retornar relatório auditável em JSON.
- Nenhuma transformação deve sobrescrever o dataset original.
- Execuções experimentais devem registrar seed, dataset, cenário, timestamp e artefatos.

## Regras de ML

- Não ajustar transformações no teste antes da separação treino/teste.
- Normalização e encoding devem ser ajustados no treino e aplicados no teste.
- Ruído sintético deve usar seed fixa.
- Titanic é classificação.
- California Housing é regressão.

## Regras de teste

Antes de considerar uma tarefa concluída, executar:

```bash
poetry run pytest
poetry run radon cc -s -a src/
```



## Conduta do Claude
- Antes de alterar múltiplos arquivos, apresentar plano curto.
- Implementar em pequenas etapas.
- Não alterar a metodologia do TCC sem solicitação explícita.
- Não remover testes para fazer a suíte passar.
- Não acessar .env, segredos ou credenciais.
- Não fazer git push.
- Não misturar baseline e arquitetura proposta.