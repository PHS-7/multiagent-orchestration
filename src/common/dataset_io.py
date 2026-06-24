"""Leitura e escrita de datasets em CSV com proteções de segurança.

Regras do projeto reforçadas aqui:
- Nenhuma transformação pode sobrescrever o dataset original (input).
- Sobrescrita de qualquer arquivo de saída existente é bloqueada por padrão.
- Diretórios de saída são criados quando necessário.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.common.schemas import DatasetSummary


def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Lê um arquivo CSV em um ``DataFrame``.

    Args:
        path: Caminho do arquivo de entrada.
        **kwargs: Argumentos repassados para ``pandas.read_csv``.

    Returns:
        O ``DataFrame`` carregado.

    Raises:
        FileNotFoundError: Se o arquivo não existir.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {file_path}")
    return pd.read_csv(file_path, **kwargs)


def _same_file(a: str | Path, b: str | Path) -> bool:
    """True se os dois caminhos apontam para o mesmo arquivo após resolução."""
    return Path(a).resolve() == Path(b).resolve()


def write_csv(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    input_path: str | Path | None = None,
    overwrite: bool = False,
    index: bool = False,
) -> Path:
    """Salva um ``DataFrame`` em CSV, protegendo contra sobrescrita acidental.

    Args:
        df: ``DataFrame`` a ser salvo.
        output_path: Caminho de saída.
        input_path: Caminho do dataset original; se resolver para o mesmo
            arquivo de ``output_path``, a escrita é recusada.
        overwrite: Permite sobrescrever um arquivo de saída já existente.
        index: Se o índice do ``DataFrame`` deve ser escrito.

    Returns:
        O caminho de saída como ``Path``.

    Raises:
        ValueError: Se ``output_path`` for o mesmo arquivo que ``input_path``.
        FileExistsError: Se a saída já existir e ``overwrite`` for ``False``.
    """
    out = Path(output_path)

    if input_path is not None and _same_file(out, input_path):
        raise ValueError(f"Saída não pode sobrescrever o dataset de entrada: {out}")

    if out.exists() and not overwrite:
        raise FileExistsError(f"Arquivo de saída já existe (use overwrite=True): {out}")

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=index)
    return out


def summarize_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Produz um resumo estrutural do ``DataFrame``.

    O dicionário retornado é compatível com
    :class:`src.common.schemas.DatasetSummary` e serve como métrica
    antes/depois em relatórios auditáveis.
    """
    summary = DatasetSummary(
        n_rows=int(df.shape[0]),
        n_columns=int(df.shape[1]),
        columns=[str(c) for c in df.columns],
        dtypes={str(col): str(dtype) for col, dtype in df.dtypes.items()},
        missing_values={str(col): int(df[col].isna().sum()) for col in df.columns},
        memory_bytes=int(df.memory_usage(deep=True).sum()),
    )
    return summary.model_dump()
