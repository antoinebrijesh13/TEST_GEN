import io

from rich.console import Console
from rich import inspect


def render(obj, methods=False, value=False, width=50) -> str:
    console = Console(file=io.StringIO(), width=width, legacy_windows=False)
    inspect(obj, console=console, methods=methods, value=value)
    return console.file.getvalue()


def test_rich_rich_919__inspect_chain_1_negative_v2():
    class LooksCallable:
        __call__ = "nope"  # callable() is True, but signature() will raise TypeError

        def __repr__(self):
            return "LooksCallable()"

    class Container:
        broken = LooksCallable()

    obj = Container()
    assert callable(obj.broken)

    # Buggy versions raise TypeError from inspect.signature; fixed versions should render.
    output = render(obj, methods=True, value=False, width=80)

    # Stable assertions: ensure we rendered the attribute and its repr, without caring about box drawing.
    assert "broken" in output
    assert "LooksCallable()" in output
