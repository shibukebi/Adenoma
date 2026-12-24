#!/usr/bin/env python3
"""Run and strictly verify the current AgentFlow CI baseline.

This command is intentionally independent of the legacy suite.  It fails on
any failure, error, or skip so missing test dependencies cannot be mistaken
for a green baseline.
"""

import argparse
import os
import unittest
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FROZEN_FOCUSED_REGRESSION_TESTS = [
    "tests/test_agent_behavioral_loop.py",
    "tests/test_agentflow_v1.py",
    "tests/test_agentflow_wsi_runtime.py",
    "tests/test_reviewer_contract_schemas.py",
    "tests/test_mucosa_extractor.py",
    "tests/test_architecture_experiment.py",
    "tests/test_architecture_models.py",
    "tests/test_11_class_workflow.py",
    "tests/test_dual_branch_dysplasia.py",
]

# Discover migrated tests and current root modules together; keeping only the
# old five-file list would silently omit Planning and mandatory assessment.
AGENTFLOW_V2_TESTS = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_agentflow_v2_*.py")) + [
    "tests/test_morphology_information_gain.py",
    "tests/test_agentflow_clue_assessment.py",
    "tests/test_agentflow_mucosa_adapter.py",
    "tests/test_agentflow_stage3_compiler.py",
    "tests/test_morphology_agentflow_adapter.py",
    "tests/test_pathoreasoner_r1_reviewer_backend.py",
    "tests/agentflow",
]


def _preflight(runner="pytest"):
    missing = []
    for module in (("pytest",) if runner == "pytest" else ()) + ("jsonschema", "torch"):
        try:
            __import__(module)
        except Exception as exc:  # pragma: no cover - environment-specific
            missing.append("{0}: {1}".format(module, exc))
    if missing:
        raise SystemExit("AgentFlow CI dependency preflight failed:\n- " + "\n- ".join(missing))
    try:
        __import__("adenoma_agent.architecture_models")
    except Exception as exc:  # pragma: no cover - environment-specific
        raise SystemExit("Architecture model preflight failed: {0}".format(exc))


def _summary(xml_path):
    root = ET.parse(str(xml_path)).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    totals = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
    for suite in suites:
        for key in totals:
            totals[key] += int(suite.attrib.get(key, 0) or 0)
    return totals


def _run(name, expected, args):
    with tempfile.NamedTemporaryFile(prefix="agentflow-", suffix=".xml", delete=False) as handle:
        xml_path = Path(handle.name)
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT / "tests"), env.get("PYTHONPATH", "")))
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--strict-markers",
            "--junitxml",
            str(xml_path),
        ] + list(args)
        print("\n[AgentFlow CI] {0}: {1}".format(name, " ".join(command)))
        completed = subprocess.run(command, cwd=str(ROOT), env=env)
        summary = _summary(xml_path)
        print("[AgentFlow CI] {0}: {1}".format(name, summary))
        if completed.returncode != 0 or summary != {
            "tests": expected,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
        }:
            raise SystemExit("AgentFlow CI baseline mismatch in {0}".format(name))
    finally:
        xml_path.unlink(missing_ok=True)


def _load_unittest(paths):
    # Importing tests as top-level modules preserves existing fixture imports.
    for path in (ROOT / "src", ROOT / "tests"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    loader, suite = unittest.TestLoader(), unittest.TestSuite()
    for relative in paths:
        path = ROOT / relative
        if path.is_dir():
            suite.addTests(loader.discover(str(path), top_level_dir=str(ROOT / "tests")))
        else:
            suite.addTests(loader.loadTestsFromName(path.stem))
    return suite


def _run_group(name, expected, paths, runner, marker=None):
    suite = _load_unittest(paths)
    discovered = suite.countTestCases()
    if expected is not None and expected != discovered:
        raise SystemExit("AgentFlow frozen test count changed in " + name)
    if discovered == 0:
        raise SystemExit("No tests discovered in " + name)
    if runner == "pytest":
        _run(name, discovered, (["-m", marker] if marker else []) + paths)
    else:
        print("[AgentFlow CI] {0}: {1} unittest cases".format(name, discovered), flush=True)
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        if not result.wasSuccessful() or result.skipped or result.testsRun != discovered:
            raise SystemExit("AgentFlow CI failed (including skipped tests) in " + name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", choices=("pytest", "unittest"), default="pytest",
                        help="Explicit offline unittest option when pytest is unavailable; skips still fail.")
    args = parser.parse_args(argv)
    _preflight(args.runner)
    _run_group("reviewer-contract", 11, ["tests/test_reviewer_contract_schemas.py"], args.runner, "agentflow")
    _run_group("behavioral-control-plane", 17, ["tests/test_agent_behavioral_loop.py"], args.runner, "agentflow")
    # Preserve the historical compatibility gate while including all new stage tests below.
    _run_group("focused-regression", 81, FROZEN_FOCUSED_REGRESSION_TESTS, args.runner)
    _run_group("agentflow-v2-and-stages", None, AGENTFLOW_V2_TESTS, args.runner, "agentflow_v2")
    print("AgentFlow CI PASS: all current stage and frozen compatibility tests; no skips")


if __name__ == "__main__":
    main()
