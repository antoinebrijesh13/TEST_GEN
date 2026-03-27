import argparse
import ast
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from bug_context import resolve_bug_context
except ImportError:
    from TEST_GEN_V2.bug_context import resolve_bug_context


DEFAULT_STEP1_ROOT = Path("/home/brijesh13/PIPELINE/TEST_GEN/focal_method")
DEFAULT_BENCHMARK_ROOT = Path("/home/brijesh13/PIPELINE/RTED/data/benchmarks/typebugs")
DEFAULT_CHECKOUT_ROOT = Path("/home/brijesh13/PIPELINE/RTED/data/typebugs/checkout_projects")
DEFAULT_ENV_ROOT = Path("/home/brijesh13/miniconda3/envs")
DEFAULT_OUTPUT_ROOT = Path("/home/brijesh13/PIPELINE/TEST_GEN_V2/benchmark_metadata")
DEFAULT_CONFIG = Path("/home/brijesh13/PIPELINE/RTED/data/configurations.py")

SYSTEM_PROMPT = (
    "You are an expert program-analysis assistant. "
    "You are given raw benchmark context and buggy failure evidence. "
    "Infer complete structured benchmark metadata from that evidence. "
    "Do not rely on hidden assumptions; use only the supplied evidence. "
    "Return only JSON."
)


class ChatBot:
    def __init__(self, api_key: str, base_url: str, model: str, temperature: float) -> None:
        try:
            openai_module = importlib.import_module("openai")
            openai_client = getattr(openai_module, "OpenAI")
        except ImportError as exc:
            raise RuntimeError("openai package is required. Install with: pip install openai") from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to import OpenAI client: {exc}") from exc

        self.client = openai_client(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature

    def chat(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            stream=False,
        )
        return response.choices[0].message.content or ""


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_literal_assignments(path: Path, keys: List[str]) -> Dict[str, object]:
    values: Dict[str, object] = {}
    if not path.exists():
        return values
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in keys:
            continue
        try:
            values[target.id] = ast.literal_eval(node.value)
        except Exception:
            continue
    return values


def load_config_defaults(config_file: Optional[str]) -> Dict[str, object]:
    candidate = Path(config_file) if config_file else DEFAULT_CONFIG
    return _read_literal_assignments(candidate, ["api_key", "base_url", "model", "temperature"])


def resolve_value(cli_value, env_name: str, config: Dict[str, object], config_key: str, default=None):
    if cli_value is not None:
        return cli_value
    env_value = os.environ.get(env_name)
    if env_value not in (None, ""):
        return env_value
    if config_key in config:
        return config[config_key]
    return default


def extract_json_block(text: str) -> Optional[object]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    candidate = candidate.strip()
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def variant_allowed(variant: str, variant_filter: Optional[List[str]]) -> bool:
    if not variant_filter:
        return True
    return variant in variant_filter


def bug_number_from_variant(bug_id: str) -> str:
    tail = bug_id.split("-", 1)[1]
    return tail.split("_", 1)[0]


def artifact_prefix(project: str, bug_id: str) -> str:
    return f"{project}_{bug_number_from_variant(bug_id)}"


def parse_pytest_selector(executed_command: str) -> str:
    parts = shlex.split(executed_command)
    if not parts:
        raise ValueError(f"Unsupported benchmark command: {executed_command}")

    if parts[:3] == ["poetry", "run", "pytest"]:
        pytest_index = 2
    elif parts[0] == "pytest":
        pytest_index = 0
    else:
        raise ValueError(f"Unsupported benchmark command: {executed_command}")

    selectors = [part for part in parts[pytest_index + 1 :] if not part.startswith("-")]
    if not selectors:
        raise ValueError(f"Missing pytest selector in command: {executed_command}")
    return selectors[0]


def resolve_paths(
    project: str,
    bug_id: str,
    benchmark_root: Path,
    checkout_root: Path,
    env_root: Path,
    env_name: Optional[str] = None,
    env_python: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    bug_num = bug_number_from_variant(bug_id)
    benchmark_dir = benchmark_root / project / f"{project}-{bug_num}"
    focal_checkout = checkout_root / project / bug_id / "focal"
    if env_python is not None:
        resolved_env_python = env_python
    else:
        candidate_names = [env_name] if env_name else [f"{project}-{bug_num}_env", f"retrieval_{project}-{bug_num}_env", f"retrieval_{bug_id}_env"]
        resolved_env_python = env_root / candidate_names[0] / "bin" / "python"
        for candidate in candidate_names:
            if not candidate:
                continue
            candidate_path = env_root / candidate / "bin" / "python"
            if candidate_path.exists():
                resolved_env_python = candidate_path
                break
    return benchmark_dir, focal_checkout, resolved_env_python


def parse_selector(selector: str) -> Tuple[str, Optional[str], Optional[str]]:
    parts = selector.split("::")
    file_part = parts[0]
    class_name = None
    func_name = None
    if len(parts) == 2:
        func_name = parts[1]
    elif len(parts) >= 3:
        class_name = parts[1]
        func_name = parts[2]
    return file_part, class_name, func_name


def annotate_parents(tree: ast.AST) -> None:
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            setattr(child, "_parent", parent)


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def get_function_node(source: str, class_name: Optional[str], func_name: Optional[str]) -> Tuple[ast.AST, Optional[ast.FunctionDef]]:
    tree = ast.parse(source)
    annotate_parents(tree)
    if not func_name:
        return tree, None

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and class_name is None and node.name == func_name:
            return tree, node
        if isinstance(node, ast.ClassDef) and class_name and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == func_name:
                    return tree, item
    return tree, None


def top_level_function_sources(source: str) -> Dict[str, str]:
    tree = ast.parse(source)
    lines = source.splitlines()
    functions: Dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            segment = get_source_segment(lines, node)
            if segment:
                functions[node.name] = segment
    return functions


def get_source_segment(lines: List[str], node: ast.AST) -> Optional[str]:
    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
        return None
    return "\n".join(lines[node.lineno - 1 : node.end_lineno]).rstrip()


def read_test_source(test_file: Path, class_name: Optional[str], func_name: Optional[str]) -> Tuple[str, Optional[str], Optional[ast.FunctionDef]]:
    source = read_source(test_file)
    tree, func_node = get_function_node(source, class_name, func_name)
    lines = source.splitlines()
    func_source = get_source_segment(lines, func_node) if func_node is not None else None
    return source, func_source, func_node


def find_smallest_statement(function_node: ast.FunctionDef, line_number: int) -> Optional[ast.stmt]:
    best: Optional[ast.stmt] = None
    for node in ast.walk(function_node):
        if not isinstance(node, ast.stmt):
            continue
        if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
            continue
        if node.lineno <= line_number <= node.end_lineno:
            if best is None:
                best = node
                continue
            best_span = best.end_lineno - best.lineno
            node_span = node.end_lineno - node.lineno
            if node_span <= best_span:
                best = node
    return best


def run_buggy_benchmark(checkout_dir: Path, env_python: Path, selector: str) -> subprocess.CompletedProcess:
    python_bin = str(env_python if env_python.exists() else Path(sys.executable))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(checkout_dir)
    return subprocess.run(
        [python_bin, "-m", "pytest", "-vv", selector],
        cwd=str(checkout_dir),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def parse_first_failing_nodeid(output: str) -> Optional[str]:
    match = re.search(r"^(tests/\S+::\S+)(?:\s+<-\s+\S+)?\s+FAILED", output, re.MULTILINE)
    return match.group(1) if match else None


def parse_failure_line(output: str, test_file_name: str) -> Optional[int]:
    basename = re.escape(Path(test_file_name).name)
    match = re.search(rf"^(?:.*?/)?{basename}:(\d+):", output, re.MULTILINE)
    return int(match.group(1)) if match else None


def extract_failure_excerpt(output: str) -> str:
    marker = "============================================== FAILURES =============================================="
    idx = output.find(marker)
    if idx == -1:
        return output[-4000:]
    return output[idx : idx + 4000]


def parse_param_case_id(nodeid: Optional[str]) -> Optional[str]:
    if not nodeid:
        return None
    match = re.search(r"\[(.*)\]$", nodeid)
    return match.group(1) if match else None


def normalize_argnames(argnames) -> List[str]:
    if isinstance(argnames, str):
        return [name.strip() for name in argnames.split(",") if name.strip()]
    if isinstance(argnames, (list, tuple)):
        return [str(name) for name in argnames]
    return []


def safe_literal_eval(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def parse_snippet(source: Optional[str]) -> Optional[ast.AST]:
    if not source:
        return None
    try:
        return ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return None


def extract_parametrize_cases(function_node: Optional[ast.FunctionDef]) -> List[Dict[str, object]]:
    if function_node is None:
        return []

    extracted: List[Dict[str, object]] = []
    for decorator in function_node.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        func = decorator.func
        dotted = []
        while isinstance(func, ast.Attribute):
            dotted.append(func.attr)
            func = func.value
        if isinstance(func, ast.Name):
            dotted.append(func.id)
        dotted_name = ".".join(reversed(dotted))
        if dotted_name != "pytest.mark.parametrize":
            continue

        if len(decorator.args) < 2:
            continue
        argnames = normalize_argnames(safe_literal_eval(decorator.args[0]))
        argvalues = safe_literal_eval(decorator.args[1])
        if not argnames or not isinstance(argvalues, (list, tuple)):
            continue

        cases = []
        for value in argvalues:
            if len(argnames) == 1:
                values = [value]
            elif isinstance(value, (list, tuple)):
                values = list(value)
            else:
                continue
            if len(values) != len(argnames):
                continue
            mapping = dict(zip(argnames, values))
            case_id = "-".join(str(item) for item in values)
            cases.append({"arg_values": mapping, "case_id": case_id})
        extracted.append({"argnames": argnames, "cases": cases})
    return extracted


def match_failing_param_case(
    parametrize_sets: List[Dict[str, object]], failing_param_case_id: Optional[str]
) -> Optional[Dict[str, object]]:
    if not failing_param_case_id:
        return None
    for entry in parametrize_sets:
        for case in entry["cases"]:
            if case["case_id"] == failing_param_case_id:
                return case
    return None


def function_parameters(function_node: Optional[ast.FunctionDef]) -> List[str]:
    if function_node is None:
        return []
    return [arg.arg for arg in function_node.args.args]


def literal_value_repr(value) -> str:
    if isinstance(value, bytes):
        return repr(value)
    return repr(value)


def extract_literal_constants_from_source(source: Optional[str]) -> List[str]:
    tree = parse_snippet(source)
    if tree is None:
        return []

    values: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool, bytes, type(None))):
            values.append(literal_value_repr(node.value))
    seen = set()
    unique = []
    for item in values:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def extract_call_names(statement_node: Optional[ast.stmt]) -> List[str]:
    if statement_node is None:
        return []
    names: List[str] = []
    for node in ast.walk(statement_node):
        if isinstance(node, ast.Call):
            name = dotted_name(node.func)
            if name:
                names.append(name)
    seen = set()
    unique = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        unique.append(name)
    return unique


def build_llm_prompt(project: str, bug_id: str, step1_entry: Dict[str, object], raw_evidence: Dict[str, object]) -> str:
    sections = [
        f"Project: {project}",
        f"Bug ID: {bug_id}",
        "",
        "You must generate the entire simplified benchmark-metadata object from the evidence below.",
        "The output JSON must have exactly these top-level keys:",
        '- "context"',
        '- "benchmark"',
        '- "trigger_case"',
        '- "guidance"',
        "",
        'Required schema:',
        '  "context": {"chain_index": int, "selector": str, "focal_method": str|null, "triggering_method": str|null}',
        '  "benchmark": {"test_file": str, "test_function": str|null, "test_source": str|null, "local_helper_sources": object}',
        '  "trigger_case": {"nodeid": str|null, "param_case_id": str|null, "inputs": object|null, "statement": str|null, "literals": list, "none_defaults": object, "failure_excerpt": str, "statement_call_names": list, "local_helper_calls": list}',
        '  "guidance": {"fault_condition": str|null, "mechanism": str|null, "preserve": list, "avoid": list, "positive_axes": list, "negative_axes": list, "standalone_equivalent": str|null}',
        "",
        "Rules:",
        "- Produce the final metadata object directly; do not return intermediate reasoning.",
        "- Use the benchmark source as the primary scaffold for imports, helpers, and trigger shape.",
        "- If the trigger statement calls a helper defined in the benchmark file, include that helper in benchmark.local_helper_sources and list it in trigger_case.local_helper_calls.",
        "- trigger_case.none_defaults must contain only arguments explicitly passed as None in the trigger statement itself.",
        "- Do not infer callee signature defaults or implicit default parameter values into trigger_case.none_defaults.",
        "- Positive axes must be nearby valid cases that preserve the same API region or mechanism family but do NOT satisfy the fault condition itself.",
        "- If a candidate axis still contains the bug-triggering condition, move it to negative_axes or avoid instead of positive_axes.",
        "- Use null when evidence is absent.",
        "",
        "Raw benchmark context and buggy failure evidence:",
        "```json",
        json.dumps(raw_evidence, indent=2),
        "```",
        "",
        "Step-1 focal/triggering info:",
        "```json",
        json.dumps(
            {
                "chain_index": step1_entry["chain_index"],
                "executed_command": step1_entry["executed_command"],
                "focal_method": step1_entry["focal_method"],
                "triggering_method": step1_entry["triggering_method"],
            },
            indent=2,
        ),
        "```",
    ]
    return "\n".join(sections)


def enrich_with_llm(
    bot: Optional[ChatBot],
    project: str,
    bug_id: str,
    step1_entry: Dict[str, object],
    raw_evidence: Dict[str, object],
) -> Dict[str, object]:
    if bot is None:
        raise ValueError("LLM-backed extraction requires a configured ChatBot")

    prompt = build_llm_prompt(project, bug_id, step1_entry, raw_evidence)
    raw_output = bot.chat(prompt)
    parsed = extract_json_block(raw_output)
    if not isinstance(parsed, dict):
        raise ValueError("LLM did not return a JSON object")
    required_keys = {"context", "benchmark", "trigger_case", "guidance"}
    if set(parsed.keys()) != required_keys:
        missing = sorted(required_keys - set(parsed.keys()))
        extra = sorted(set(parsed.keys()) - required_keys)
        raise ValueError(f"LLM metadata schema mismatch; missing={missing}, extra={extra}")
    return parsed


def build_output(
    step1_root: Path,
    benchmark_root: Path,
    checkout_root: Path,
    env_root: Path,
    project_filter: Optional[str],
    bug_filter: Optional[List[str]],
    bot: Optional[ChatBot],
    env_name: Optional[str] = None,
    env_python: Optional[Path] = None,
) -> Dict[str, object]:
    if bot is None:
        raise ValueError("This extractor is LLM-only. Pass --with-llm and a valid API configuration.")

    output: Dict[str, object] = {}

    step1_paths = sorted(set(step1_root.glob("*_step1.json")) | set(step1_root.glob("*_focal_method.json")))
    for step1_path in step1_paths:
        step1_data = load_json(step1_path)
        for project, bug_rows in step1_data.items():
            if project_filter and project != project_filter:
                continue

            project_out: Dict[str, object] = {}
            for bug_id, rows in bug_rows.items():
                if not variant_allowed(bug_id, bug_filter):
                    continue

                try:
                    ctx = resolve_bug_context(
                        project,
                        bug_id,
                        benchmark_root=benchmark_root,
                        checkout_roots=[checkout_root],
                        env_root=env_root,
                    )
                    benchmark_dir = ctx.benchmark_dir
                    focal_checkout = ctx.focal_checkout
                    resolved_env_python = env_python or ctx.env_python
                except Exception:
                    benchmark_dir, focal_checkout, resolved_env_python = resolve_paths(
                        project,
                        bug_id,
                        benchmark_root,
                        checkout_root,
                        env_root,
                        env_name=env_name,
                        env_python=env_python,
                    )

                bug_out: Dict[str, object] = {}
                for row in rows:
                    executed_command = row["executed_command"]
                    selector = parse_pytest_selector(executed_command)
                    file_part, class_name, func_name = parse_selector(selector)
                    test_file = focal_checkout / file_part

                    completed = run_buggy_benchmark(focal_checkout, resolved_env_python, selector)
                    combined_output = (completed.stdout or "") + ("\n" if completed.stdout and completed.stderr else "") + (completed.stderr or "")

                    source, test_function_source, function_node = read_test_source(test_file, class_name, func_name)
                    lines = source.splitlines()

                    failing_nodeid = parse_first_failing_nodeid(combined_output)
                    failing_param_case_id = parse_param_case_id(failing_nodeid)
                    failure_line = parse_failure_line(combined_output, file_part)
                    statement_node = find_smallest_statement(function_node, failure_line) if function_node and failure_line else None
                    failing_statement = get_source_segment(lines, statement_node) if statement_node is not None else None

                    parametrize_cases = extract_parametrize_cases(function_node)
                    matched_param_case = match_failing_param_case(parametrize_cases, failing_param_case_id)
                    statement_literals = extract_literal_constants_from_source(failing_statement)
                    statement_call_names = extract_call_names(statement_node)

                    raw_evidence = {
                        "step1_context": {
                            "chain_index": row["chain_index"],
                            "executed_command": row["executed_command"],
                            "focal_method": row["focal_method"],
                            "triggering_method": row["triggering_method"],
                            "all_failed_methods": row.get("all_failed_methods"),
                        },
                        "benchmark": {
                            "benchmark_dir": str(benchmark_dir),
                            "focal_checkout_dir": str(focal_checkout),
                            "env_python": str(resolved_env_python if resolved_env_python.exists() else Path(sys.executable)),
                            "benchmark_selector": selector,
                            "benchmark_test_file": str(test_file),
                            "benchmark_test_class": class_name,
                            "benchmark_test_func": func_name,
                            "benchmark_test_source": test_function_source,
                            "pytest_returncode": completed.returncode,
                            "benchmark_test_parameters": function_parameters(function_node),
                            "benchmark_parametrize_cases": parametrize_cases,
                            "benchmark_module_source": source,
                            "benchmark_top_level_function_sources": top_level_function_sources(source),
                        },
                        "trigger_case": {
                            "failing_nodeid": failing_nodeid,
                            "failing_param_case_id": failing_param_case_id,
                            "failing_test_line": failure_line,
                            "failing_statement": failing_statement,
                            "failure_excerpt": extract_failure_excerpt(combined_output),
                            "statement_literals": statement_literals,
                            "statement_call_names": statement_call_names,
                        },
                        "raw_support": {
                            "matched_param_case": matched_param_case,
                        },
                    }
                    bug_out[executed_command] = enrich_with_llm(bot, project, bug_id, row, raw_evidence)

                if bug_out:
                    project_out[bug_id] = bug_out

            if project_out:
                output[project] = project_out

    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract richer benchmark metadata for patch-oriented test generation.")
    parser.add_argument("--step1-root", default=str(DEFAULT_STEP1_ROOT))
    parser.add_argument("--benchmark-root", default=str(DEFAULT_BENCHMARK_ROOT))
    parser.add_argument("--checkout-root", default=str(DEFAULT_CHECKOUT_ROOT))
    parser.add_argument("--env-root", default=str(DEFAULT_ENV_ROOT))
    parser.add_argument("--env-name", help="Optional explicit conda env name override")
    parser.add_argument("--env-python", help="Optional explicit python executable override")
    parser.add_argument("--project", help="Optional project filter")
    parser.add_argument("--bug-id", action="append", help="Optional bug filter; repeat for multiple variants")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--output", help="Optional explicit output file")
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--config-file", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    config = load_config_defaults(args.config_file)
    resolved_api_key = resolve_value(args.api_key, "OPENAI_API_KEY", config, "api_key")
    resolved_base_url = resolve_value(args.base_url, "OPENAI_BASE_URL", config, "base_url", "https://api.openai.com/v1")
    resolved_model = resolve_value(args.model, "OPENAI_MODEL", config, "model", "gpt-5.2")
    resolved_temperature = float(resolve_value(args.temperature, "OPENAI_TEMPERATURE", config, "temperature", 0.0))

    bot = None
    if not args.with_llm:
        raise ValueError("This extractor is LLM-only. Pass --with-llm.")
    if not resolved_api_key:
        raise ValueError("OPENAI_API_KEY (or --api-key) is required when --with-llm is used")
    bot = ChatBot(str(resolved_api_key), str(resolved_base_url), str(resolved_model), resolved_temperature)

    output = build_output(
        Path(args.step1_root),
        Path(args.benchmark_root),
        Path(args.checkout_root),
        Path(args.env_root),
        args.project,
        args.bug_id,
        bot,
        env_name=args.env_name,
        env_python=Path(args.env_python) if args.env_python else None,
    )

    rendered = json.dumps(output, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    elif args.project and args.bug_id and len(args.bug_id) == 1:
        bug_id = args.bug_id[0]
        try:
            ctx = resolve_bug_context(
                args.project,
                bug_id,
                benchmark_root=Path(args.benchmark_root),
                checkout_roots=[Path(args.checkout_root)],
                env_root=Path(args.env_root),
            )
            output_path = ctx.benchmark_metadata_path
        except Exception:
            prefix = artifact_prefix(args.project, bug_id)
            output_path = Path(args.output_root) / f"{prefix}_benchmark_metadata.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
