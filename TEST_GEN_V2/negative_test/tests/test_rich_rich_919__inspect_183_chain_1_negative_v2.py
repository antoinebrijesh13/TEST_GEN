import io

from rich import inspect
from rich.console import Console


def render(obj, methods=False, value=False, width=50) -> str:
    console = Console(file=io.StringIO(), width=width, legacy_windows=False)
    inspect(obj, console=console, methods=methods, value=value)
    return console.file.getvalue()


def test_rich_rich_919__inspect_183_chain_1_negative_v2():
    class NotCallable:
        __call__ = 5  # Passes callable() but isn't really callable

        def __repr__(self):
            return "NotCallable()"

    class Container:
        broken = NotCallable()

    obj = Container()
    assert callable(obj.broken)

    output = render(obj, methods=True, width=100)

    # Stable semantic assertion: the attribute value should not be omitted/blank.
    assert "broken" in output
    assert "NotCallable()" in output
