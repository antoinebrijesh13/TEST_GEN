import io

from rich import inspect
from rich.console import Console


def render(obj, methods=False, value=False, width=50) -> str:
    console = Console(file=io.StringIO(), width=width, legacy_windows=False)
    inspect(obj, console=console, methods=methods, value=value)
    return console.file.getvalue()


def test_rich_rich_919__inspect_92_chain_1_positive_v2():
    # Builtins may not have an inspectable signature (ValueError), which Inspect._get_signature
    # should handle by falling back to a placeholder.
    result = render(len, methods=True, value=False, width=60)

    # Stable assertions: output should mention the callable and include a signature-like line.
    assert "len" in result
    assert "def" in result
    assert "(" in result
    assert ")" in result
