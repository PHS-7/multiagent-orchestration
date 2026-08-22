"""Preparação reprodutível dos datasets brutos usados nos experimentos.

Garante a existência de ``datasets/raw/`` e dos CSVs brutos consumidos por
:mod:`src.experiments.run_all`:

- ``california.csv`` / ``california_housing.csv`` — obtidos via
  :func:`sklearn.datasets.fetch_california_housing` (alvo ``MedHouseVal``).
- ``titanic.csv`` — não possui fonte automática confiável configurada no
  projeto. Forneça ``--titanic-source <CSV>`` para copiar um arquivo já
  existente, ou ``--synthetic-titanic`` para gerar um dataset **SINTÉTICO**
  (semente fixa) destinado apenas a *smoke test* — nunca a resultados finais.

Este script não baixa dados de URLs arbitrárias nem usa ``curl``/``wget``: a
única origem remota é o repositório oficial do scikit-learn (cacheado em disco),
explicitamente exigido pelo protocolo experimental para o California Housing.

Uso:
    poetry run python -m src.experiments.prepare_raw_datasets
    poetry run python -m src.experiments.prepare_raw_datasets --titanic-source data/titanic.csv
    poetry run python -m src.experiments.prepare_raw_datasets --synthetic-titanic
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.audit import utc_timestamp
from src.common.dataset_io import write_csv

REPO_ROOT = Path(__file__).resolve().parents[2]

CALIFORNIA_TARGET = "MedHouseVal"
# Nome canônico esperado por run_all (--dataset california) + nome do requisito.
CALIFORNIA_FILENAMES = ("california.csv", "california_housing.csv")
TITANIC_FILENAME = "titanic.csv"

SYNTHETIC_WARNING = (
    "Dataset SINTÉTICO gerado apenas para smoke test; "
    "NÃO usar em resultados finais do TCC."
)


def raw_dir(root: str | Path = REPO_ROOT) -> Path:
    """Retorna o diretório ``datasets/raw`` sob ``root`` (criando-o)."""
    target = Path(root) / "datasets" / "raw"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _ensure_csv(df: pd.DataFrame, path: Path, *, overwrite: bool) -> str:
    """Grava ``df`` em ``path`` se ainda não existir; devolve o status."""
    if path.exists() and not overwrite:
        return "exists"
    write_csv(df, path, overwrite=True)
    return "written"


def _load_california_frame() -> pd.DataFrame:
    """Carrega o California Housing como ``DataFrame`` (features + alvo).

    Isolada em uma função para permitir substituição em testes sem rede.
    """
    from sklearn.datasets import fetch_california_housing

    bunch = fetch_california_housing(as_frame=True)
    return bunch.frame


def generate_synthetic_titanic(n_rows: int = 300, *, seed: int = 42) -> pd.DataFrame:
    """Gera um Titanic SINTÉTICO e reprodutível (semente fixa) para smoke test.

    Espelha um subconjunto representativo do schema real (alvo ``Survived``,
    além de colunas numéricas e categóricas), suficiente para exercitar o
    pipeline de pré-processamento. Não reflete os dados reais.
    """
    rng = np.random.default_rng(seed)
    age = rng.normal(30.0, 12.0, n_rows).round(1).clip(0.5, 80.0)
    return pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_rows + 1),
            "Survived": rng.integers(0, 2, n_rows),
            "Pclass": rng.integers(1, 4, n_rows),
            "Sex": rng.choice(["male", "female"], n_rows),
            "Age": age,
            "SibSp": rng.integers(0, 4, n_rows),
            "Parch": rng.integers(0, 3, n_rows),
            "Fare": rng.gamma(2.0, 15.0, n_rows).round(2),
            "Embarked": rng.choice(["S", "C", "Q"], n_rows),
        }
    )


def prepare_california(
    root: str | Path = REPO_ROOT, *, overwrite: bool = False
) -> dict[str, Any]:
    """Prepara os CSVs do California Housing em ``datasets/raw``.

    Faz um único *fetch* e o grava sob ambos os nomes (canônico do ``run_all``
    e o do protocolo), evitando a chamada remota quando nada precisa ser escrito.
    """
    raw = raw_dir(root)
    paths = {name: raw / name for name in CALIFORNIA_FILENAMES}
    if not overwrite and all(p.exists() for p in paths.values()):
        statuses = {name: "exists" for name in CALIFORNIA_FILENAMES}
    else:
        frame = _load_california_frame()
        statuses = {
            name: _ensure_csv(frame, path, overwrite=overwrite)
            for name, path in paths.items()
        }
    return {
        "dataset": "california",
        "source": "sklearn.datasets.fetch_california_housing",
        "target": CALIFORNIA_TARGET,
        "paths": {name: str(path) for name, path in paths.items()},
        "status": statuses,
    }


def prepare_titanic(
    root: str | Path = REPO_ROOT,
    *,
    source: str | Path | None = None,
    synthetic: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Prepara ``datasets/raw/titanic.csv`` a partir de uma fonte ou sintético."""
    raw = raw_dir(root)
    target = raw / TITANIC_FILENAME
    report: dict[str, Any] = {
        "dataset": "titanic",
        "target": "Survived",
        "path": str(target),
        "synthetic": False,
    }

    if target.exists() and not overwrite:
        report["status"] = "exists"
        report["source"] = "preexisting"
        return report

    if source is not None:
        src = Path(source)
        if not src.is_file():
            raise FileNotFoundError(f"Fonte do Titanic não encontrada: {src}")
        shutil.copyfile(src, target)
        report["status"] = "written"
        report["source"] = str(src)
        return report

    if synthetic:
        _ensure_csv(generate_synthetic_titanic(), target, overwrite=True)
        report["status"] = "written"
        report["source"] = "synthetic"
        report["synthetic"] = True
        report["warning"] = SYNTHETIC_WARNING
        return report

    raise FileNotFoundError(
        f"Titanic bruto ausente e sem fonte configurada: {target}\n"
        "Escolha uma opção:\n"
        "  --titanic-source <CAMINHO_CSV>   copia um Titanic real existente;\n"
        "  --synthetic-titanic              gera um Titanic SINTÉTICO (smoke test)."
    )


def prepare_raw_datasets(
    root: str | Path = REPO_ROOT,
    *,
    titanic_source: str | Path | None = None,
    synthetic_titanic: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Prepara todos os datasets brutos e devolve um relatório auditável."""
    return {
        "scenario": "prepare_raw_datasets",
        "timestamp_utc": utc_timestamp(),
        "raw_dir": str(raw_dir(root)),
        "datasets": {
            "titanic": prepare_titanic(
                root,
                source=titanic_source,
                synthetic=synthetic_titanic,
                overwrite=overwrite,
            ),
            "california": prepare_california(root, overwrite=overwrite),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Prepara os datasets brutos em datasets/raw/."
    )
    parser.add_argument("--root", default=None, help="raiz do repositório (padrão: repo)")
    parser.add_argument(
        "--titanic-source", default=None, help="CSV do Titanic a copiar para raw/"
    )
    parser.add_argument(
        "--synthetic-titanic",
        action="store_true",
        help="gera um Titanic SINTÉTICO (apenas smoke test)",
    )
    parser.add_argument(
        "--force", action="store_true", help="sobrescreve arquivos já existentes"
    )
    args = parser.parse_args(argv)

    report = prepare_raw_datasets(
        args.root or REPO_ROOT,
        titanic_source=args.titanic_source,
        synthetic_titanic=args.synthetic_titanic,
        overwrite=args.force,
    )
    if report["datasets"]["titanic"].get("synthetic"):
        print(f"AVISO: {SYNTHETIC_WARNING}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
