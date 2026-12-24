"""Collection policy for the split current/legacy test suites.

The project tests are intentionally kept as unittest modules.  This hook adds
pytest markers without changing their test implementation or import behavior.
"""

from pathlib import Path


CURRENT_AGENTFLOW_TESTS = frozenset(
    {
        "test_agent_behavioral_loop.py",
        "test_agentflow_wsi_runtime.py",
        "test_reviewer_contract_schemas.py",
        "test_mucosa_extractor.py",
        "test_11_class_workflow.py",
        "test_dual_branch_dysplasia.py",
    }
)

LEGACY_V1_TESTS = frozenset(
    {
        "test_agentflow_v1.py",
        "test_architecture_experiment.py",
        "test_architecture_models.py",
    }
)


def _is_agentflow_v2_test(filename):
    return filename.startswith("test_agentflow_v2_") or filename in {
        "test_morphology_information_gain.py", "test_agentflow_clue_assessment.py",
        "test_agentflow_mucosa_adapter.py", "test_agentflow_stage3_compiler.py",
        "test_morphology_agentflow_adapter.py", "test_pathoreasoner_r1_reviewer_backend.py",
    }


def _is_architecture_baseline_test(filename):
    """Return whether *filename* belongs to the independent baseline suite.

    Keep this prefix-based so new baseline tests do not need to edit the
    AgentFlow/legacy allowlists.  The explicit check is intentionally applied
    before the legacy fallback below.
    """

    return filename.startswith("test_architecture_baseline")


def pytest_collection_modifyitems(config, items):
    agentflow = config.getoption("-m", default="")
    del agentflow  # marker selection is handled by pytest after this hook.
    import pytest

    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            path = getattr(item, "fspath", "")
        filename = Path(str(path)).name
        stage_parts = Path(str(path)).parts
        if "agentflow" in stage_parts:
            marker = "agentflow_v2"
            for part in stage_parts:
                if part in ("stage1", "stage2", "stage3", "stage4", "stage5"):
                    item.add_marker(getattr(pytest.mark, "agentflow_" + part))
                elif part == "runtime":
                    item.add_marker(pytest.mark.agentflow_runtime)
        elif _is_architecture_baseline_test(filename):
            marker = "architecture_baseline"
        elif _is_agentflow_v2_test(filename):
            marker = "agentflow_v2"
        elif filename in LEGACY_V1_TESTS:
            marker = "legacy_v1"
        else:
            marker = "agentflow" if filename in CURRENT_AGENTFLOW_TESTS else "legacy"
        item.add_marker(getattr(pytest.mark, marker))
