import argparse
import ast
import json
from pathlib import Path
from typing import Dict, List, Optional


def get_function_parameter(function_content: str) -> str:
    tree = ast.parse(function_content)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = ast.get_source_segment(function_content, node.args)
            return args or "()"
    raise ValueError("No function definition found in provided content.")


def get_call_name(call_node: ast.Call) -> Optional[str]:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def split_call_function(caller_function_content: str, called_function_name: str) -> Dict[str, str]:
    tree = ast.parse(caller_function_content)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function_name = get_call_name(node)
        if function_name != called_function_name:
            continue
        split_function = "\n".join(caller_function_content.splitlines()[: node.end_lineno]) + "\n"
        arguments = ast.get_source_segment(caller_function_content, node.args[0]) if len(node.args) == 1 else None
        if arguments is None:
            arguments = ast.get_source_segment(caller_function_content, node)
            if arguments and "(" in arguments:
                arguments = arguments[arguments.index("(") :]
        elif arguments:
            arguments = f"({arguments})"
        return {
            "result": "success",
            "split_function": split_function,
            "called_arguments": arguments or "()",
        }
    return {
        "result": "failure",
        "split_function": caller_function_content,
        "called_arguments": "()",
    }


def process_chain(chain: List[Dict[str, object]]) -> List[Dict[str, object]]:
    processed: List[Dict[str, object]] = []
    for frame in chain:
        processed.append(
            {
                "function_name": frame.get("function_name"),
                "function_content": frame.get("function_content"),
                "function_parameter": get_function_parameter(str(frame.get("function_content", ""))),
                "belong_class_content": frame.get("belong_class_content"),
                "belong_class_name": frame.get("belong_class_name"),
                "belong_class_init": frame.get("belong_class_init"),
            }
        )

    for i in range(len(processed) - 1, 0, -1):
        called_function_name = str(processed[i]["function_name"])
        caller_function_content = str(processed[i - 1]["function_content"])
        split_result = split_call_function(caller_function_content, called_function_name)
        processed[i - 1]["called_function_name"] = called_function_name
        processed[i - 1]["called_function_content"] = split_result["split_function"]
        processed[i - 1]["called_arguments"] = split_result["called_arguments"]
        processed[i - 1]["called_function_parameter"] = processed[i]["function_parameter"]
        processed[i - 1]["split_result"] = split_result["result"]

    return processed


def build_output(data: Dict[str, object], project_filter: Optional[str], bug_filter: Optional[List[str]]) -> Dict[str, object]:
    output: Dict[str, object] = {}
    for project, bug_rows in data.items():
        if project_filter and project != project_filter:
            continue
        project_out: Dict[str, object] = {}
        for bug_id, rows in bug_rows.items():
            if bug_filter and bug_id not in bug_filter:
                continue
            bug_out: Dict[str, object] = {}
            for row in rows:
                executed_command = row.get("executed_command", "")
                chain = row.get("all_failed_methods") or []
                bug_out[executed_command] = [process_chain(chain)]
            if bug_out:
                project_out[bug_id] = bug_out
        if project_out:
            output[project] = project_out
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal step-2 call-chain processor from step-1 JSON.")
    parser.add_argument("--input", required=True, help="Path to step-1 JSON")
    parser.add_argument("--project", help="Optional project filter")
    parser.add_argument("--bug-id", action="append", help="Optional bug filter")
    parser.add_argument("--output", help="Optional output path. If omitted, prints JSON to stdout.")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    data = json.loads(input_path.read_text(encoding="utf-8"))
    output = build_output(data, args.project, args.bug_id)
    rendered = json.dumps(output, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
