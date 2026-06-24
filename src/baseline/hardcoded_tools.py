"""Registro HARDCODED e ACOPLADO das ferramentas usadas pelo baseline.

ACOPLAMENTO PROPOSITAL (ponto central da comparação do TCC):

Ao contrário do orquestrador — que conversa com os servidores Data Cleaner e
Feature Engineer **via protocolo MCP** —, o baseline importa DIRETAMENTE as
funções internas de ``tools.py`` de cada servidor e as registra abaixo. Não há
cliente MCP, servidor, descoberta de ferramentas nem contrato de protocolo: as
funções são acopladas por importação Python, de forma explícita e estática.

Este acoplamento é intencional e serve como linha de base "stateless acoplada"
contra a arquitetura proposta (MCP + LangGraph). Os valores de ``TOOLS`` são os
próprios objetos-função (não wrappers), evidenciando a chamada direta.
"""

from src.servers.data_cleaner import tools as data_cleaner_tools
from src.servers.feature_engineer import tools as feature_engineer_tools

# Mapa explícito: nome_da_ferramenta -> função pura (chamada direta, sem MCP).
TOOLS = {
    # --- Data Cleaner (src.servers.data_cleaner.tools) ---
    "profile_dataset": data_cleaner_tools.profile_dataset,
    "remove_duplicates": data_cleaner_tools.remove_duplicates,
    "impute_missing_values": data_cleaner_tools.impute_missing_values,
    "validate_missing_values": data_cleaner_tools.validate_missing_values,
    # --- Feature Engineer (src.servers.feature_engineer.tools) ---
    "profile_features": feature_engineer_tools.profile_features,
    "normalize_numeric_columns": feature_engineer_tools.normalize_numeric_columns,
    "encode_categorical_columns": feature_engineer_tools.encode_categorical_columns,
    "validate_schema": feature_engineer_tools.validate_schema,
}
