from pathlib import Path

import pandas as pd
import pytest

from src.experiments.change_impact import (
    apply_patch,
    build_probe_dataset,
    change_summary,
    component_of,
    concrete_tool_names,
    load_tasks,
    patch_numstat,
    tool_references,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = REPO_ROOT / "change_tasks"

_PATCH = """diff --git a/src/baseline/p.py b/src/baseline/p.py
--- a/src/baseline/p.py
+++ b/src/baseline/p.py
@@ -1,2 +1,3 @@
 a = 1
-b = 2
+b = 3
+c = 4
diff --git a/configs/x.json b/configs/x.json
--- a/configs/x.json
+++ b/configs/x.json
@@ -1 +1 @@
-{"m": 1}
+{"m": 2}
"""


@pytest.mark.parametrize(
    ("path", "scenario", "expected"),
    [
        ("src/baseline/stateless_pipeline.py", "baseline", "orchestrator"),
        ("src/baseline/stateless_pipeline.py", "mcp", "other"),
        ("src/orchestrator/graph.py", "mcp", "orchestrator"),
        ("src/servers/knn_imputer/server.py", "mcp", "tools"),
        ("configs/pipelines/default.json", "mcp", "config"),
        ("README.md", "baseline", "other"),
    ],
)
def test_component_of(path, scenario, expected):
    assert component_of(path, scenario) == expected


def test_numstat_and_summary_by_component(tmp_path):
    patch = tmp_path / "c.patch"
    patch.write_text(_PATCH, encoding="utf-8")
    numstat = patch_numstat(patch)
    assert numstat == [(2, 1, "src/baseline/p.py"), (1, 1, "configs/x.json")]
    summary = change_summary(numstat, "baseline")
    assert summary["delta_loc_orchestrator"] == 3  # adicionadas + removidas
    assert summary["delta_loc_config"] == 2
    assert summary["delta_loc_total"] == 5
    assert summary["files_changed"] == 2
    assert summary["files_changed_orchestrator"] == 1


def test_apply_patch_changes_copy_and_reports_conflicts(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "baseline").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "src" / "baseline" / "p.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    (root / "configs" / "x.json").write_text('{"m": 1}\n', encoding="utf-8")
    patch = tmp_path / "c.patch"
    patch.write_text(_PATCH, encoding="utf-8")
    apply_patch(patch, root)
    assert (root / "src" / "baseline" / "p.py").read_text() == "a = 1\nb = 3\nc = 4\n"
    with pytest.raises(RuntimeError, match="não aplicável"):
        apply_patch(patch, root)  # já aplicado: não aplica de novo


def test_tool_references_counts_literals_attributes_and_imports(tmp_path):
    (tmp_path / "m.py").write_text(
        "from pkg.tools import clean\n"
        "import pkg.tools as t\n"
        "TOOLS = {'clean': t.clean}\n"
        "x = 'other'\n",
        encoding="utf-8",
    )
    # import nominal + literal + atributo = 3
    assert tool_references(tmp_path, {"clean"}) == 3


def test_concrete_tool_names_reads_public_server_functions():
    names = concrete_tool_names(REPO_ROOT)
    assert {"remove_duplicates", "normalize_numeric_columns"} <= names
    assert not any(name.startswith("_") for name in names)


def test_probe_dataset_is_deterministic_and_noisy(tmp_path):
    first = pd.read_csv(build_probe_dataset(tmp_path / "a.csv"))
    second = pd.read_csv(build_probe_dataset(tmp_path / "b.csv"))
    pd.testing.assert_frame_equal(first, second)
    assert first.isna().sum().sum() > 0
    assert first.duplicated().sum() > 0
    assert (first["x1"] == 500.0).any()


def test_versioned_tasks_have_both_scenarios():
    tasks = load_tasks(TASKS_DIR)
    assert [t["id"] for t in tasks] == ["T1", "T2", "T3"]
    for task in tasks:
        assert (task["dir"] / "baseline.patch").is_file()
        assert (task["dir"] / "mcp.patch").is_file()
