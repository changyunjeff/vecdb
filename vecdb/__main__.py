from __future__ import annotations

from typing import Any

from .cli import main as cli_main


def _run(argv: Any = None) -> int:
    return int(cli_main(argv))


if __name__ == "__main__":
    raise SystemExit(_run())


