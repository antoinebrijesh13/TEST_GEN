import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


PIPELINE_ROOT = Path("/home/brijesh13/PIPELINE")
DEFAULT_BUGS_ROOT = PIPELINE_ROOT / "BUGS" / "typebugs"
DEFAULT_BENCHMARK_INFO = PIPELINE_ROOT / "RTED" / "data" / "benchmarks" / "all_bug_info_typebugs.json"
DEFAULT_BENCHMARK_ROOT = PIPELINE_ROOT / "RTED" / "data" / "benchmarks" / "typebugs"
DEFAULT_OUTPUT_DIR = PIPELINE_ROOT / "TEST_GEN" / "focal_method"
DEFAULT_ENV_ROOT = Path("/home/brijesh13/miniconda3/envs")


def load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_record(all_bug_info: Dict[str, object], project: str, bug_id: str) -> Dict[str, object]:
    key = f"{project}/{bug_id}"
    if key not in all_bug_info:
        raise KeyError(f"Missing benchmark metadata for {key}")
    return all_bug_info[key]


def variant_ids_for_bug(bug_id: str, bug_info: Dict[str, object]) -> List[str]:
    variants: List[str] = []
    for bug_path in bug_info["buglines"].keys():
        stem = Path(str(bug_path)).stem
        variant_id = f"{bug_id}_{stem}"
        if variant_id not in variants:
            variants.append(variant_id)
    return variants


def infer_env_name(bug_id: str, env_root: Path) -> Optional[str]:
    for candidate in (f"retrieval_{bug_id}_env", f"{bug_id}_env"):
        if (env_root / candidate).exists():
            return candidate
    return None


def read_test_commands(benchmark_root: Path, project: str, bug_id: str) -> List[str]:
    test_sh = benchmark_root / project / bug_id / "test.sh"
    if not test_sh.exists():
        raise FileNotFoundError(f"Missing benchmark test shell: {test_sh}")
    commands: List[str] = []
    for line in test_sh.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            commands.append(stripped)
    return commands


def maybe_prefix_pythonpath(project: str, command: str) -> str:
    if project in {"ansible", "luigi", "sanic", "scikit-learn", "numpy"}:
        return f"PYTHONPATH=./ {command}"
    return command


def run_test_command(checkout_dir: Path, env_name: Optional[str], command: str) -> subprocess.CompletedProcess:
    shell_cmd = f"cd {subprocess.list2cmdline([str(checkout_dir)])} && {command}"
    if env_name:
        args = ["conda", "run", "-n", env_name, "bash", "-lc", shell_cmd]
    else:
        args = ["bash", "-lc", shell_cmd]
    return subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )


def extract_method_chain_from_test_output(output: str, test_cmd: str, focal_dir: Path) -> List[List[Tuple[str, str]]]:
    if "pytest" in test_cmd:
        pattern = r".*?([\w./-]+):(\d+):.*"
        test_func_name = test_cmd.strip().split("::")[-1]
        split_format = f"{test_func_name}"
    elif "unittest" in test_cmd:
        pattern = r'File "(.*)", line (\d+), in'
        test_func_name = test_cmd.strip().split(".")[-1]
        split_format = f"ERROR: {test_func_name}"
    else:
        pattern = r'File "(.*)", line (\d+), in'
        split_format = "Traceback"

    if "------ Captured" in output:
        output = output.split("------ Captured")[0]
    if "warnings summary" in output:
        output = output.split("warnings summary")[0]

    split_outputs = output.split(split_format)
    all_methods: List[List[Tuple[str, str]]] = []
    for single_output in split_outputs:
        matches = re.findall(pattern, single_output)
        single_methods: List[Tuple[str, str]] = []
        seen_test_frame = False
        for file_path, line_no in matches:
            if ".py" not in file_path:
                continue
            resolved_path = file_path
            if "pytest" in test_cmd and not os.path.isabs(file_path):
                resolved_path = str(focal_dir / file_path)
            if not seen_test_frame and "test" not in resolved_path:
                continue
            seen_test_frame = True
            pair = (resolved_path, line_no)
            if not single_methods or pair != single_methods[-1]:
                single_methods.append(pair)
        if single_methods and single_methods not in all_methods:
            all_methods.append(single_methods)
    return all_methods


def source_segment(source: str, node: ast.AST) -> str:
    segment = ast.get_source_segment(source, node)
    if segment is not None:
        return segment
    lines = source.splitlines()
    start = getattr(node, "lineno", 1) - 1
    end = getattr(node, "end_lineno", getattr(node, "lineno", 1))
    return "\n".join(lines[start:end]) + "\n"


def extract_methods_from_file(file_path: str) -> List[Dict[str, object]]:
    source = Path(file_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    methods: List[Dict[str, object]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(
                {
                    "name": node.name,
                    "line_range": list(range(node.lineno, getattr(node, "end_lineno", node.lineno) + 1)),
                    "content": source_segment(source, node),
                    "belong_class_name": None,
                    "belong_class_content": None,
                    "belong_class_init": None,
                }
            )
        elif isinstance(node, ast.ClassDef):
            class_content = source_segment(source, node)
            init_content = None
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == "__init__":
                    init_content = source_segment(source, child)
                    break
            for child in node.body:
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                methods.append(
                    {
                        "name": child.name,
                        "line_range": list(range(child.lineno, getattr(child, "end_lineno", child.lineno) + 1)),
                        "content": source_segment(source, child),
                        "belong_class_name": node.name,
                        "belong_class_content": class_content,
                        "belong_class_init": init_content,
                    }
                )
    return methods


def method_dict_from_match(file_path: str, line_no: str) -> Optional[Dict[str, object]]:
    try:
        all_methods = extract_methods_from_file(file_path)
    except Exception:
        return None

    line_to_method: Dict[int, Dict[str, object]] = {}
    for method in all_methods:
        for line in method["line_range"]:
            line_to_method[line] = method

    line = int(line_no)
    if line not in line_to_method:
        return None

    method = line_to_method[line]

    return {
        "file_path": file_path,
        "line": line,
        "function_name": method["name"],
        "function_content": method["content"],
        "belong_class_name": method["belong_class_name"],
        "belong_class_content": method["belong_class_content"],
        "belong_class_init": method["belong_class_init"],
    }


def extract_failed_methods(chains: Sequence[Sequence[Tuple[str, str]]]) -> List[List[Dict[str, object]]]:
    extracted: List[List[Dict[str, object]]] = []
    for chain in chains:
        method_chain: List[Dict[str, object]] = []
        for file_path, line_no in chain:
            method_dict = method_dict_from_match(file_path, line_no)
            if method_dict is None:
                continue
            if not method_chain or method_dict["file_path"] != method_chain[-1]["file_path"] or method_dict["line"] != method_chain[-1]["line"]:
                method_chain.append(method_dict)
        if method_chain:
            extracted.append(method_chain)
    return extracted


def is_benchmark_frame(frame: Dict[str, object]) -> bool:
    file_path = str(frame.get("file_path", ""))
    function_name = str(frame.get("function_name", ""))
    return "env" in file_path or "test" in file_path or "test" in function_name


def simplify_method(frame: Dict[str, object]) -> Dict[str, object]:
    return {
        "file_path": frame.get("file_path"),
        "line": frame.get("line"),
        "function_name": frame.get("function_name"),
        "function_content": frame.get("function_content"),
        "belong_class_name": frame.get("belong_class_name"),
        "belong_class_content": frame.get("belong_class_content"),
        "belong_class_init": frame.get("belong_class_init"),
    }


def select_focal_method(chain: List[Dict[str, object]]) -> Dict[str, object]:
    for frame in chain:
        if not is_benchmark_frame(frame):
            return frame
    return chain[-1] if chain else {}


def select_triggering_method(chain: List[Dict[str, object]]) -> Dict[str, object]:
    for frame in reversed(chain):
        if not is_benchmark_frame(frame):
            return frame
    return chain[0] if chain else {}


def non_test_chain(chain: List[Dict[str, object]]) -> List[Dict[str, object]]:
    filtered = [simplify_method(frame) for frame in chain if not is_benchmark_frame(frame)]
    if filtered:
        return filtered
    return [simplify_method(frame) for frame in chain]


def build_step1_rows(executed_command: str, all_failed_methods: List[List[Dict[str, object]]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for chain_index, chain in enumerate(all_failed_methods, start=1):
        rows.append(
            {
                "chain_index": chain_index,
                "executed_command": executed_command,
                "focal_method": simplify_method(select_focal_method(chain)),
                "triggering_method": simplify_method(select_triggering_method(chain)),
                "all_failed_methods": non_test_chain(chain),
            }
        )
    return rows


def write_variant_output(output_dir: Path, project: str, variant_id: str, rows: List[Dict[str, object]]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{project}_{variant_id}_focal_method.json"
    payload = {project: {variant_id: rows}}
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RTED-style wrapper: extract focal / triggering methods from BUGS checkouts and emit step-1 JSON."
    )
    parser.add_argument("--project", required=True, help="Project name, e.g. rich")
    parser.add_argument("--bug-id", required=True, help="Base bug id, e.g. rich-919")
    parser.add_argument("--variant-id", action="append", help="Optional specific variant id(s), e.g. rich-919__inspect")
    parser.add_argument("--bugs-root", default=str(DEFAULT_BUGS_ROOT), help="BUGS root that contains checkout_projects and setup_info")
    parser.add_argument("--benchmark-info", default=str(DEFAULT_BENCHMARK_INFO), help="Path to all_bug_info_typebugs.json")
    parser.add_argument("--benchmark-root", default=str(DEFAULT_BENCHMARK_ROOT), help="Path to RTED benchmark root")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory to write step-1 JSON files")
    parser.add_argument("--env-root", default=str(DEFAULT_ENV_ROOT), help="Conda env root for env discovery")
    parser.add_argument("--env-name", help="Optional explicit env name override")
    parser.add_argument("--dry-run", action="store_true", help="Only print discovered variants and commands")
    args = parser.parse_args()

    bugs_root = Path(args.bugs_root)
    benchmark_info = load_json(Path(args.benchmark_info))
    bug_info = benchmark_record(benchmark_info, args.project, args.bug_id)

    variant_ids = args.variant_id or variant_ids_for_bug(args.bug_id, bug_info)
    env_name = args.env_name or infer_env_name(args.bug_id, Path(args.env_root))
    test_commands = [maybe_prefix_pythonpath(args.project, cmd) for cmd in read_test_commands(Path(args.benchmark_root), args.project, args.bug_id)]

    if args.dry_run:
        print(json.dumps({"project": args.project, "bug_id": args.bug_id, "variant_ids": variant_ids, "env_name": env_name, "test_commands": test_commands}, indent=2))
        return 0

    checkout_root = bugs_root / "checkout_projects" / args.project
    for variant_id in variant_ids:
        focal_dir = checkout_root / variant_id / "focal"
        if not focal_dir.exists():
            print(f"Skipping missing checkout: {focal_dir}", file=sys.stderr)
            continue

        rows: List[Dict[str, object]] = []
        for test_command in test_commands:
            completed = run_test_command(focal_dir, env_name, test_command)
            all_output = (completed.stdout or "") + (completed.stderr or "")
            all_chain_methods = extract_method_chain_from_test_output(all_output, test_command, focal_dir)
            all_failed_methods = extract_failed_methods(all_chain_methods)
            rows.extend(build_step1_rows(test_command, all_failed_methods))

        if not rows:
            print(f"No failed-method chains extracted for {variant_id}", file=sys.stderr)
            continue

        output_path = write_variant_output(Path(args.output_dir), args.project, variant_id, rows)
        print(output_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
