import io

from rich.console import Console
from rich import inspect


def render(obj, methods=False, value=False, width=50) -> str:
    console = Console(file=io.StringIO(), width=width, legacy_windows=False)
    inspect(obj, console=console, methods=methods, value=value)
    return console.file.getvalue()


def test_rich_rich_919__inspect_chain_1_positive_v2():
    class Demo:
        def method(self, x: int, y: str = "a"):
            """A demo method."""
            return (x, y)

        @property
        def bad(self):
            raise RuntimeError("nope")

    output = render(Demo(), methods=True, width=80)

    # Stable checks: method name and a signature-like marker should be present.
    assert "method" in output
    assert "def" in output

    # The failing property should be represented as an error row rather than crashing.
    assert "bad" in output
    assert "RuntimeError" in output
