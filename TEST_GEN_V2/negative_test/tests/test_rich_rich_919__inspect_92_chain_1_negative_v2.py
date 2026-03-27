import io

from rich import inspect
from rich.console import Console


def render(obj, methods=False, value=False, width=50) -> str:
    console = Console(file=io.StringIO(), width=width, legacy_windows=False)
    inspect(obj, console=console, methods=methods, value=value)
    return console.file.getvalue()


def test_rich_rich_919__inspect_92_chain_1_negative_v2():
    class LooksCallable:
        # callable(instance) is True because __call__ exists on the class,
        # but inspect.signature(instance) will fail because __call__ is not callable.
        __call__ = "not a function"

        def __repr__(self) -> str:
            return "LooksCallable()"

    class Container:
        bad = LooksCallable()

    obj = Container()
    assert callable(obj.bad)

    # Buggy rich raises TypeError from inspect.signature(); fixed rich should not.
    output = render(obj, methods=True, value=False, width=80)

    # Assert only stable substrings: attribute name and repr should be present.
    assert "bad" in output
    assert "LooksCallable()" in output
