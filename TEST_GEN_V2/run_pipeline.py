import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

try:
    from bug_context import (
        BUGS_CHECKOUT_ROOT,
        TEST_GEN_ROOT,
        TEST_GEN_V2_ROOT,
        resolve_bug_context,
    )
    from repair_generated_test import should_repair_test_output
except ImportError:
    from TEST_GEN_V2.bug_context import (
        BUGS_CHECKOUT_ROOT,
        TEST_GEN_ROOT,
        TEST_GEN_V2_ROOT,
        resolve_bug_context,
    )
    from TEST_GEN_V2.repair_generated_test import should_repair_test_output


PIPELINE_ROOT = Path("/home/brijesh13/PIPELINE")
HOST_PYTHON = Path("/home/brijesh13/miniconda3/bin/python")
EXTRACT_FOCAL = PIPELINE_ROOT / "TEST_GEN_V2" / "extract_triggering_focal_method_from_bugs.py"
PROCESS_CALL_CHAIN = PIPELINE_ROOT / "TEST_GEN_V2" / "process_call_chain.py"
EXTRACT_METADATA = PIPELINE_ROOT / "TEST_GEN_V2" / "extract_benchmark_metadata.py"
GENERATE_POSITIVE = PIPELINE_ROOT / "TEST_GEN_V2" / "positive_test_generation_v2.py"
GENERATE_NEGATIVE = PIPELINE_ROOT / "TEST_GEN_V2" / "negative_test_generation_v2.py"
REPAIR_TEST = PIPELINE_ROOT / "TEST_GEN_V2" / "repair_generated_test.py"


def host_python() -> str:
    return str(HOST_PYTHON if HOST_PYTHON.exists() else Path(sys.executable))


def canonical_call_chain_path(project: str, bug_id: str) -> Path:
    return TEST_GEN_ROOT / "call_chain" / f"{project}_{bug_id}_call_chain.json"


def canonical_metadata_path(project: str, bug_id: str) -> Path:
    return TEST_GEN_V2_ROOT / "benchmark_metadata" / f"{project}_{bug_id}_benchmark_metadata.json"


def run_command(args: List[str]) -> None:
    print("$", " ".join(args))
    subprocess.run(args, check=True)


def run_command_capture(
    args: List[str],
    cwd: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    print("$", " ".join(args))
    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    return subprocess.run(args, cwd=str(cwd) if cwd else None, env=env, text=True, capture_output=True, check=False)


def ensure_focal_method(project: str, bug_id: str, force: bool) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    if ctx.focal_method_path.exists() and not force:
        return ctx.focal_method_path

    if ctx.checkout_root != BUGS_CHECKOUT_ROOT:
        raise FileNotFoundError(
            f"Missing focal-method artifact for {project}/{bug_id} and no BUGS-based extractor is available for {ctx.checkout_root}"
        )

    run_command(
        [
            host_python(),
            str(EXTRACT_FOCAL),
            "--project",
            project,
            "--bug-id",
            ctx.benchmark_bug_id,
            "--variant-id",
            bug_id,
            "--output-dir",
            str(TEST_GEN_ROOT / "focal_method"),
        ]
    )
    refreshed = resolve_bug_context(project, bug_id)
    if not refreshed.focal_method_path.exists():
        raise FileNotFoundError(f"Expected focal-method output was not created for {project}/{bug_id}")
    return refreshed.focal_method_path


def ensure_call_chain(project: str, bug_id: str, force: bool) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    canonical_output = canonical_call_chain_path(project, bug_id)
    if ctx.call_chain_path.exists() and not force:
        return ctx.call_chain_path

    focal_method_path = ensure_focal_method(project, bug_id, force=False)
    canonical_output.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            host_python(),
            str(PROCESS_CALL_CHAIN),
            "--input",
            str(focal_method_path),
            "--project",
            project,
            "--bug-id",
            bug_id,
            "--output",
            str(canonical_output),
        ]
    )
    if not canonical_output.exists():
        raise FileNotFoundError(f"Expected call-chain output was not created for {project}/{bug_id}")
    return canonical_output


def ensure_metadata(project: str, bug_id: str, force: bool, with_llm: bool) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    canonical_output = canonical_metadata_path(project, bug_id)
    if ctx.benchmark_metadata_path.exists() and not force:
        return ctx.benchmark_metadata_path

    canonical_output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        host_python(),
        str(EXTRACT_METADATA),
        "--project",
        project,
        "--bug-id",
        bug_id,
        "--step1-root",
        str(TEST_GEN_ROOT / "focal_method"),
        "--benchmark-root",
        str(ctx.benchmark_root),
        "--checkout-root",
        str(ctx.checkout_root),
        "--env-python",
        str(ctx.env_python),
        "--output",
        str(canonical_output),
    ]
    if with_llm:
        cmd.append("--with-llm")
    run_command(cmd)
    if not canonical_output.exists():
        raise FileNotFoundError(f"Expected benchmark metadata output was not created for {project}/{bug_id}")
    return canonical_output


def ensure_positive_test(project: str, bug_id: str, force: bool) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    if ctx.positive_test_path.exists() and not force:
        return ctx.positive_test_path

    ensure_call_chain(project, bug_id, force=False)
    ensure_metadata(project, bug_id, force=False, with_llm=False)
    run_command(
        [
            host_python(),
            str(GENERATE_POSITIVE),
            "--project",
            project,
            "--bug-id",
            bug_id,
        ]
    )
    refreshed = resolve_bug_context(project, bug_id)
    if not refreshed.positive_test_path.exists():
        raise FileNotFoundError(f"Expected positive test output was not created for {project}/{bug_id}")
    return refreshed.positive_test_path


def ensure_negative_test(project: str, bug_id: str, force: bool) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    if ctx.negative_test_path.exists() and not force:
        return ctx.negative_test_path

    ensure_call_chain(project, bug_id, force=False)
    ensure_metadata(project, bug_id, force=False, with_llm=False)
    run_command(
        [
            host_python(),
            str(GENERATE_NEGATIVE),
            "--project",
            project,
            "--bug-id",
            bug_id,
        ]
    )
    refreshed = resolve_bug_context(project, bug_id)
    if not refreshed.negative_test_path.exists():
        raise FileNotFoundError(f"Expected negative test output was not created for {project}/{bug_id}")
    return refreshed.negative_test_path


def run_pytest(checkout_dir: Path, env_python: Path, test_path: Path) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(checkout_dir)}
    return run_command_capture(
        [str(env_python), "-m", "pytest", "-q", str(test_path)],
        cwd=checkout_dir,
        extra_env=env,
    )


def combined_output(completed: subprocess.CompletedProcess) -> str:
    return f"{completed.stdout or ''}\n{completed.stderr or ''}"


def load_metadata_entry(project: str, bug_id: str) -> Dict[str, object]:
    ctx = resolve_bug_context(project, bug_id)
    data = json.loads(ctx.benchmark_metadata_path.read_text(encoding="utf-8"))
    return next(iter(data[project][bug_id].values()))


def local_helper_names(metadata_entry: Dict[str, object]) -> List[str]:
    benchmark = metadata_entry.get("benchmark", {})
    trigger_case = metadata_entry.get("trigger_case", {})
    names = set(benchmark.get("local_helper_sources", {}).keys())
    names.update(trigger_case.get("local_helper_calls", []))
    return sorted(name for name in names if isinstance(name, str) and name)


def local_helper_import_violations(test_path: Path, helper_names: List[str]) -> List[str]:
    if not helper_names or not test_path.exists():
        return []
    try:
        tree = ast.parse(test_path.read_text(encoding="utf-8"), filename=str(test_path))
    except SyntaxError:
        return []

    violations = set()
    helper_set = set(helper_names)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        for alias in node.names:
            if alias.name in helper_set:
                module = node.module or ""
                violations.add(
                    f"Benchmark-local helper '{alias.name}' is imported from '{module}' but must be recreated locally."
                )
    return sorted(violations)


def rerun_test_kind(ctx, test_kind: str) -> Dict[str, subprocess.CompletedProcess]:
    if test_kind == "positive":
        return {
            "positive_focal": run_pytest(ctx.focal_checkout, ctx.env_python, ctx.positive_test_path),
            "positive_fixed": run_pytest(ctx.fixed_checkout, ctx.env_python, ctx.positive_test_path),
        }
    return {
        "negative_focal": run_pytest(ctx.focal_checkout, ctx.env_python, ctx.negative_test_path),
        "negative_fixed": run_pytest(ctx.fixed_checkout, ctx.env_python, ctx.negative_test_path),
    }


def structural_signature(completed: subprocess.CompletedProcess) -> str:
    output = combined_output(completed)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    interesting = []
    for line in lines:
        if any(token in line for token in ["ERROR collecting", "ImportError", "ModuleNotFoundError", "SyntaxError", "NameError", "fixture", "cannot import name", "No module named "]):
            interesting.append(line)
    if interesting:
        return "\n".join(interesting[:6])
    return "\n".join(lines[:6])


def attempt_structural_repair(
    project: str,
    bug_id: str,
    ctx,
    test_kind: str,
    results: Dict[str, subprocess.CompletedProcess],
    expected: Dict[str, int],
    max_rounds: int = 2,
) -> Dict[str, subprocess.CompletedProcess]:
    phase_keys = ["positive_focal", "positive_fixed"] if test_kind == "positive" else ["negative_focal", "negative_fixed"]
    test_path = ctx.positive_test_path if test_kind == "positive" else ctx.negative_test_path
    current_results = dict(results)
    metadata_entry = load_metadata_entry(project, bug_id)
    helper_names = local_helper_names(metadata_entry)

    for _ in range(max_rounds):
        mismatches: List[Dict[str, str]] = []
        static_violations = local_helper_import_violations(test_path, helper_names)
        for key in phase_keys:
            completed = current_results[key]
            if completed.returncode == expected[key]:
                continue
            output = combined_output(completed)
            if not should_repair_test_output(output):
                return current_results
            mismatches.append(
                {
                    "phase": key,
                    "stdout": completed.stdout or "",
                    "stderr": completed.stderr or "",
                }
            )

        for violation in static_violations:
            mismatches.append(
                {
                    "phase": f"{test_kind}_static_validation",
                    "stdout": "",
                    "stderr": violation,
                }
            )

        if not mismatches:
            return current_results

        before_code = test_path.read_text(encoding="utf-8") if test_path.exists() else ""
        before_signatures = {key: structural_signature(current_results[key]) for key in phase_keys if current_results[key].returncode != expected[key]}
        if static_violations:
            before_signatures["static_validation"] = "\n".join(static_violations)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(mismatches, tmp)
            tmp_path = tmp.name
        try:
            repair_cmd = [
                host_python(),
                str(REPAIR_TEST),
                "--project",
                project,
                "--bug-id",
                bug_id,
                "--test-kind",
                test_kind,
                "--test-path",
                str(test_path),
                "--failures-json",
                tmp_path,
            ]
            completed = run_command_capture(repair_cmd)
            if completed.returncode != 0:
                return current_results
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        after_code = test_path.read_text(encoding="utf-8") if test_path.exists() else ""
        if after_code == before_code:
            return current_results

        refreshed = resolve_bug_context(project, bug_id)
        rerun = rerun_test_kind(refreshed, test_kind)
        updated = dict(current_results)
        updated.update(rerun)

        after_signatures = {key: structural_signature(updated[key]) for key in phase_keys if updated[key].returncode != expected[key]}
        after_static_violations = local_helper_import_violations(test_path, helper_names)
        if after_static_violations:
            after_signatures["static_validation"] = "\n".join(after_static_violations)

        if all(updated[key].returncode == expected[key] for key in phase_keys) and not after_static_violations:
            return updated

        if after_signatures == before_signatures:
            current_results = updated
            return current_results

        current_results = updated

    return current_results


def validate_generated_tests(project: str, bug_id: str) -> int:
    ctx = resolve_bug_context(project, bug_id)
    results = {
        "positive_focal": run_pytest(ctx.focal_checkout, ctx.env_python, ctx.positive_test_path),
        "negative_focal": run_pytest(ctx.focal_checkout, ctx.env_python, ctx.negative_test_path),
        "positive_fixed": run_pytest(ctx.fixed_checkout, ctx.env_python, ctx.positive_test_path),
        "negative_fixed": run_pytest(ctx.fixed_checkout, ctx.env_python, ctx.negative_test_path),
    }

    expected = {
        "positive_focal": 0,
        "negative_focal": 1,
        "positive_fixed": 0,
        "negative_fixed": 0,
    }
    results = attempt_structural_repair(project, bug_id, ctx, "positive", results, expected)
    results = attempt_structural_repair(project, bug_id, ctx, "negative", results, expected)
    print("validation summary")
    for key, completed in results.items():
        expected_code = expected[key]
        outcome = "OK" if completed.returncode == expected_code else "MISMATCH"
        observed = "pass" if completed.returncode == 0 else "fail"
        expected_label = "pass" if expected_code == 0 else "fail"
        print(f"{key}: {outcome} (observed={observed}, expected={expected_label})")

    ok = all(results[key].returncode == code for key, code in expected.items())
    if not ok:
        print("validation details")
        for key, completed in results.items():
            if completed.returncode == expected[key]:
                continue
            print(f"--- {key} stdout ---")
            if completed.stdout:
                print(completed.stdout.rstrip())
            print(f"--- {key} stderr ---")
            if completed.stderr:
                print(completed.stderr.rstrip())
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the V2 pipeline end-to-end for one bug variant.")
    parser.add_argument("--project", required=True)
    parser.add_argument("--bug-id", required=True)
    parser.add_argument("--force", action="store_true", help="Regenerate artifacts even if they already exist.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Use LLM enrichment when benchmark metadata needs to be regenerated.",
    )
    parser.add_argument("--validate", action="store_true", help="Run generated tests on focal/fixed checkouts after generation.")
    args = parser.parse_args()

    ensure_focal_method(args.project, args.bug_id, args.force)
    ensure_call_chain(args.project, args.bug_id, args.force)
    ensure_metadata(args.project, args.bug_id, args.force, args.with_llm)
    ensure_positive_test(args.project, args.bug_id, args.force)
    ensure_negative_test(args.project, args.bug_id, args.force)

    ctx = resolve_bug_context(args.project, args.bug_id)
    print("pipeline complete")
    print("focal_method:", ctx.focal_method_path)
    print("call_chain:", ctx.call_chain_path)
    print("benchmark_metadata:", ctx.benchmark_metadata_path)
    print("positive_test:", ctx.positive_test_path)
    print("negative_test:", ctx.negative_test_path)
    if args.validate:
        return validate_generated_tests(args.project, args.bug_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
