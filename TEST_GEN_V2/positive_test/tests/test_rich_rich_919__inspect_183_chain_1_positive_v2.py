import io

from rich import inspect
from rich.console import Console


def render(obj, methods=False, value=False, width=50) -> str:
    console = Console(file=io.StringIO(), width=width, legacy_windows=False)
    inspect(obj, console=console, methods=methods, value=value)
    return console.file.getvalue()


def test_rich_rich_919__inspect_183_chain_1_positive_v2():
    class Foo:
        answer = 123

    output = render(Foo(), methods=True, width=100)

    # Don't assert exact box drawing / spacing; just ensure the attribute and value are present.
    assert "answer" in output
    assert "123" in output
