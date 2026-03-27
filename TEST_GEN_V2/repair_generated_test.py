import ast
import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from bug_context import resolve_bug_context
except ImportError:
    from TEST_GEN_V2.bug_context import resolve_bug_context


DEFAULT_CONFIG = Path("/home/brijesh13/PIPELINE/RTED/data/configurations.py")

SYSTEM_PROMPT = (
    "You are an expert Python test-repair assistant. "
    "Repair a generated pytest test only to fix structural execution problems such as bad imports, invalid helpers, "
    "syntax errors, missing fixtures, or collection-time failures. "
    "Preserve the intended semantics and bug-reaching or safe-path purpose of the test. "
    "Make the smallest possible change. "
    "Follow the benchmark's own imports, helper shape, and public API usage before any alternative. "
    "Return only JSON."
)


STRUCTURAL_PATTERNS = [
    r"ERROR collecting",
    r"ImportError",
    r"ModuleNotFoundError",
    r"SyntaxError",
    r"NameError",
    r"fixture .+ not found",
    r"cannot import name",
    r"No module named ",
]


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


def should_repair_test_output(output: str) -> bool:
    return any(re.search(pattern, output, re.IGNORECASE) for pattern in STRUCTURAL_PATTERNS)


def load_metadata_and_chain(project: str, bug_id: str) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    ctx = resolve_bug_context(project, bug_id)
    metadata = load_json(ctx.benchmark_metadata_path)[project][bug_id]
    selector_key, metadata_entry = next(iter(metadata.items()))
    call_chain_data = load_json(ctx.call_chain_path)[project][bug_id]
    context = metadata_entry.get("context", {})
    executed_command = selector_key
    if executed_command not in call_chain_data:
        fallback = f"pytest {context.get('selector')}"
        executed_command = fallback if fallback in call_chain_data else executed_command
    call_chain_entry = call_chain_data[executed_command][0]
    return metadata_entry, call_chain_entry


def build_repair_prompt(
    project: str,
    bug_id: str,
    test_kind: str,
    test_code: str,
    failures: List[Dict[str, str]],
    metadata_entry: Dict[str, object],
    call_chain_entry: List[Dict[str, object]],
) -> str:
    benchmark = metadata_entry.get("benchmark", {})
    trigger_case = metadata_entry.get("trigger_case", {})
    guidance = metadata_entry.get("guidance") or metadata_entry.get("llm_analysis") or {}
    local_helper_sources = benchmark.get("local_helper_sources", {})
    local_helper_calls = trigger_case.get("local_helper_calls", [])
    sections = [
        f"Project: {project}",
        f"Bug ID: {bug_id}",
        f"Test kind: {test_kind}",
        "",
        "Repair this generated pytest test only to fix structural execution problems.",
        "Do not change the intended positive/negative role of the test.",
        "Preserve the public API path and bug-reaching or safe-path behavior.",
        "Make the smallest possible change.",
        "Prefer imports and helper shapes already present in the benchmark source.",
        "Preserve the benchmark's concrete coding pattern and pytest/library idioms as closely as possible.",
        "If the benchmark already contains a helper wrapper for the target behavior, reuse that helper pattern first.",
        "If the trigger statement calls a helper that is defined in the benchmark file, recreate that helper locally rather than importing it from the library.",
        "If a failing traceback shows that an import is wrong, replace it with the closest benchmark import pattern rather than inventing a new submodule path.",
        "If the benchmark already shows a concrete fixture or setup idiom, rewrite toward that idiom rather than inventing a different one.",
        "Use call-chain imports only when the benchmark source does not already show the needed access pattern.",
        "Do not switch to a different API shape when the benchmark already shows the intended one.",
        "Do not preserve a broken import just because it appears in the generated test.",
        'Return exactly one JSON object with keys "why" and "code".',
        "",
        "Generated test code:",
        "```python",
        test_code,
        "```",
        "",
        "Observed structural failures:",
        "```json",
        json.dumps(failures, indent=2),
        "```",
        "",
        "Benchmark metadata:",
        "```json",
        json.dumps(
            {
                "context": metadata_entry.get("context"),
                "benchmark": benchmark,
                "trigger_case": trigger_case,
                "guidance": guidance,
            },
            indent=2,
        ),
        "```",
        "",
        "Benchmark-local helper calls in the trigger statement (these are local functions, not importable library symbols):",
        "```json",
        json.dumps(local_helper_calls, indent=2),
        "```",
        "",
        "Benchmark local helper sources (recreate locally rather than importing when needed):",
        "```json",
        json.dumps(local_helper_sources, indent=2),
        "```",
        "",
        "Processed call chain:",
        "```json",
        json.dumps(call_chain_entry, indent=2),
        "```",
        "",
        "Benchmark test source:",
        "```python",
        benchmark.get("test_source", ""),
        "```",
    ]
    return "\n".join(sections)


def repair_generated_test(
    project: str,
    bug_id: str,
    test_kind: str,
    test_path: Path,
    failures: List[Dict[str, str]],
    *,
    config_file: Optional[str] = None,
) -> Optional[Dict[str, object]]:
    config = load_config_defaults(config_file)
    resolved_api_key = resolve_value(None, "OPENAI_API_KEY", config, "api_key")
    resolved_base_url = resolve_value(None, "OPENAI_BASE_URL", config, "base_url", "https://api.openai.com/v1")
    resolved_model = resolve_value(None, "OPENAI_MODEL", config, "model", "gpt-5.2")
    resolved_temperature = float(resolve_value(None, "OPENAI_TEMPERATURE", config, "temperature", 0.0))
    if not resolved_api_key:
        raise ValueError("OPENAI_API_KEY is required for repair")

    metadata_entry, call_chain_entry = load_metadata_and_chain(project, bug_id)
    test_code = test_path.read_text(encoding="utf-8")
    prompt = build_repair_prompt(project, bug_id, test_kind, test_code, failures, metadata_entry, call_chain_entry)
    bot = ChatBot(str(resolved_api_key), str(resolved_base_url), str(resolved_model), resolved_temperature)
    raw_output = bot.chat(prompt)
    parsed = extract_json_block(raw_output)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("code"), str):
        return None

    test_path.write_text(parsed["code"], encoding="utf-8")
    return {
        "prompt": prompt,
        "llm_output": raw_output,
        "parsed": parsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair one generated test file after a structural pytest failure.")
    parser.add_argument("--project", required=True)
    parser.add_argument("--bug-id", required=True)
    parser.add_argument("--test-kind", required=True, choices=["positive", "negative"])
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--failures-json", required=True)
    parser.add_argument("--config-file", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    failures = load_json(Path(args.failures_json))
    repaired = repair_generated_test(
        args.project,
        args.bug_id,
        args.test_kind,
        Path(args.test_path),
        failures,
        config_file=args.config_file,
    )
    if not repaired:
        print("repair failed", file=sys.stderr)
        return 1
    print(json.dumps({"status": "ok", "why": repaired["parsed"].get("why")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
