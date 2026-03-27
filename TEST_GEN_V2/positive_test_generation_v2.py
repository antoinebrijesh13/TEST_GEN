import argparse
import ast
import importlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

try:
    from bug_context import resolve_bug_context
except ImportError:
    from TEST_GEN_V2.bug_context import resolve_bug_context


DEFAULT_METADATA_ROOT = Path("/home/brijesh13/PIPELINE/TEST_GEN_V2/benchmark_metadata")
DEFAULT_CALL_CHAIN_ROOT = Path("/home/brijesh13/PIPELINE/TEST_GEN/call_chain")
DEFAULT_OUTPUT_ROOT = Path("/home/brijesh13/PIPELINE/TEST_GEN_V2/positive_test")
DEFAULT_CONFIG = Path("/home/brijesh13/PIPELINE/RTED/data/configurations.py")

SYSTEM_PROMPT = (
    "You are an expert Python test-generation assistant. "
    "Generate one standalone positive pytest test from benchmark metadata and call-chain context. "
    "The test must pass on both buggy and fixed versions, preserve the relevant mechanism, and remain distinct from the original benchmark trigger case. "
    "Prefer stable semantic assertions over brittle formatting or presentation details. "
    "Follow the benchmark's import pattern, helper shape, and public API usage as closely as possible. "
    "Use only imports that are present in the benchmark source, the call chain, or obvious public APIs; do not invent package submodules. "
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


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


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


def canonical_test_name(project: str, bug_id: str, chain_index: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{project}_{bug_id}_chain_{chain_index}_positive_v2").strip("_")
    return f"test_{slug}"


def safe_test_filename(project: str, bug_id: str, chain_index: int) -> str:
    return f"{canonical_test_name(project, bug_id, chain_index)}.py"


def rewrite_test_name(code: str, canonical_name: str) -> str:
    pattern = re.compile(r"(^\s*def\s+)(test_[A-Za-z0-9_]+)(\s*\()", re.MULTILINE)
    return pattern.sub(rf"\1{canonical_name}\3", code, count=1)


def benchmark_guidance(entry: Dict[str, object]) -> Dict[str, object]:
    if isinstance(entry.get("guidance"), dict):
        return entry["guidance"]
    if isinstance(entry.get("llm_analysis"), dict):
        return entry["llm_analysis"]
    return {}


def build_prompt(
    project: str,
    bug_id: str,
    metadata_entry: Dict[str, object],
    call_chain_entry: List[Dict[str, object]],
) -> str:
    context = metadata_entry["context"]
    benchmark = metadata_entry["benchmark"]
    trigger_case = metadata_entry["trigger_case"]
    guidance = benchmark_guidance(metadata_entry)
    local_helper_sources = benchmark.get("local_helper_sources", {})

    sections = [
        f"Project: {project}",
        f"Bug ID: {bug_id}",
        "",
        "Generate one standalone positive pytest test.",
        "The test must pass on both the buggy and fixed versions.",
        "Preserve the benchmark's relevant mechanism and public path where practical.",
        "Keep the test distinct from the benchmark trigger case and avoid copying the exact failing literals unless unavoidable.",
        "Use the benchmark source as the primary scaffold.",
        "Follow the benchmark's imports, helper shape, and public API access pattern as closely as possible.",
        "Preserve the benchmark's concrete coding pattern and pytest/library idioms as closely as possible.",
        "Only replace non-portable benchmark-only harness pieces with the smallest standalone equivalent.",
        "Do not intentionally trigger the bug.",
        "Prefer a nearby valid scenario in the same family of inputs.",
        "Prefer assertions on stable behavior rather than exact formatting, whitespace, quoting, or presentation details.",
        "If the behavior is rendered text or user-facing output, assert only the minimal stable substrings or properties needed to prove correctness.",
        "Use the same imports and helper pattern as the benchmark whenever possible.",
        "Do not replace a benchmark idiom with a different pytest or library idiom unless portability requires it.",
        "Use call-chain imports only when the benchmark source does not already show the required access pattern.",
        "Do not invent package submodules, helpers, or alternate APIs when the benchmark already shows how to reach the behavior.",
        "If the trigger statement calls a helper that is defined in the benchmark file, treat it as benchmark-local helper code to recreate locally, not as an importable library symbol.",
        "Do not rely on repo-only fixtures, local helper modules, or network access unless the metadata explicitly says a minimal portable equivalent is needed.",
        'Return exactly one JSON object with keys "test_name", "why", and "code".',
        'The "code" field must contain a complete standalone pytest test file as a string.',
        "",
        "Simplified benchmark metadata:",
        "```json",
        json.dumps(metadata_entry, indent=2),
        "```",
        "",
        "Benchmark local helper sources (recreate locally rather than importing when used by the trigger statement):",
        "```json",
        json.dumps(local_helper_sources, indent=2),
        "```",
        "",
        "Processed call chain:",
        "```json",
        json.dumps(call_chain_entry, indent=2),
        "```",
        "",
        "Specific guidance:",
        f"- Preserve: {json.dumps(guidance.get('preserve', []))}",
        f"- Avoid: {json.dumps(guidance.get('avoid', []))}",
        f"- Positive mutation axes: {json.dumps(guidance.get('positive_axes', []))}",
        f"- Trigger case inputs to avoid copying exactly: {json.dumps(trigger_case.get('inputs'))}",
        "",
        f"Benchmark test file: {benchmark.get('test_file')}",
        f"Benchmark test function: {benchmark.get('test_function')}",
        "Benchmark test source:",
        "```python",
        benchmark.get("test_source", ""),
        "```",
    ]
    return "\n".join(sections)


def dry_run_response(project: str, bug_id: str, chain_index: int) -> str:
    return json.dumps(
        {
            "test_name": canonical_test_name(project, bug_id, chain_index),
            "why": "dry-run placeholder",
            "code": "def test_placeholder_positive_v2():\n    assert True\n",
        },
        indent=2,
    )


def metadata_path_for(project: str, bug_id: str, metadata_root: Path) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    return ctx.benchmark_metadata_path if metadata_root == DEFAULT_METADATA_ROOT else metadata_root / ctx.benchmark_metadata_path.name


def call_chain_path_for(project: str, bug_id: str, call_chain_root: Path) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    return ctx.call_chain_path if call_chain_root == DEFAULT_CALL_CHAIN_ROOT else call_chain_root / ctx.call_chain_path.name


def positive_record_path_for(project: str, bug_id: str, output_root: Path) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    return ctx.positive_record_path if output_root == DEFAULT_OUTPUT_ROOT else output_root / ctx.positive_record_path.name


def positive_test_path_for(project: str, bug_id: str, output_root: Path) -> Path:
    ctx = resolve_bug_context(project, bug_id)
    return ctx.positive_test_path if output_root == DEFAULT_OUTPUT_ROOT else output_root / "tests" / ctx.positive_test_path.name


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate V2 positive tests from simplified benchmark metadata.")
    parser.add_argument("--metadata-root", default=str(DEFAULT_METADATA_ROOT))
    parser.add_argument("--call-chain-root", default=str(DEFAULT_CALL_CHAIN_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--project", required=True)
    parser.add_argument("--bug-id", action="append")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--config-file", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config_defaults(args.config_file)
    resolved_api_key = resolve_value(args.api_key, "OPENAI_API_KEY", config, "api_key")
    resolved_base_url = resolve_value(args.base_url, "OPENAI_BASE_URL", config, "base_url", "https://api.openai.com/v1")
    resolved_model = resolve_value(args.model, "OPENAI_MODEL", config, "model", "gpt-5.2")
    resolved_temperature = float(resolve_value(args.temperature, "OPENAI_TEMPERATURE", config, "temperature", 0.0))

    bot = None
    if not args.dry_run:
        if not resolved_api_key:
            raise ValueError("OPENAI_API_KEY (or --api-key) is required unless --dry-run is used")
        bot = ChatBot(str(resolved_api_key), str(resolved_base_url), str(resolved_model), resolved_temperature)

    output_root = Path(args.output_root)
    tests_root = output_root / "tests"
    output_root.mkdir(parents=True, exist_ok=True)
    tests_root.mkdir(parents=True, exist_ok=True)

    bug_ids: List[str]
    if args.bug_id:
        bug_ids = args.bug_id
    else:
        bug_ids = []
        for metadata_path in sorted(Path(args.metadata_root).glob("*_benchmark_metadata.json")):
            metadata_data = load_json(metadata_path)
            bug_ids.extend(metadata_data.get(args.project, {}).keys())
        bug_ids = sorted(set(bug_ids))

    for bug_id in bug_ids:
        metadata_path = metadata_path_for(args.project, bug_id, Path(args.metadata_root))
        call_chain_path = call_chain_path_for(args.project, bug_id, Path(args.call_chain_root))
        if not metadata_path.exists() or not call_chain_path.exists():
            continue

        metadata_data = load_json(metadata_path)
        project_bucket = metadata_data.get(args.project, {})
        if bug_id not in project_bucket:
            continue
        command_map = project_bucket[bug_id]
        call_chain_data = load_json(call_chain_path)

        for selector_key, metadata_entry in command_map.items():
            context = metadata_entry["context"]
            chain_index = int(context["chain_index"])
            executed_command = selector_key
            if executed_command not in call_chain_data[args.project][bug_id]:
                fallback = f"pytest {context['selector']}"
                executed_command = fallback if fallback in call_chain_data[args.project][bug_id] else executed_command
            call_chain_entry = call_chain_data[args.project][bug_id][executed_command][0]
            prompt = build_prompt(args.project, bug_id, metadata_entry, call_chain_entry)
            raw_output = dry_run_response(args.project, bug_id, chain_index) if args.dry_run else bot.chat(prompt)
            parsed = extract_json_block(raw_output)

            if args.dry_run:
                print(f"[dry-run] {args.project}/{bug_id} chain {chain_index}")
                continue

            record = {
                "project": args.project,
                "bug_id": bug_id,
                "chain_index": chain_index,
                "selector": selector_key,
                "user_prompt": prompt,
                "llm_output": raw_output,
                "parsed_positive_test": parsed,
            }
            output_path = positive_record_path_for(args.project, bug_id, output_root)
            output_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
                code = rewrite_test_name(parsed["code"], canonical_test_name(args.project, bug_id, chain_index))
                positive_test_path_for(args.project, bug_id, output_root).write_text(code, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
