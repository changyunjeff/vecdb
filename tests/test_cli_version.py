from __future__ import annotations

import pytest


def test_vecdb_version_exits_zero() -> None:
    from vecdb.cli import main

    with pytest.raises(SystemExit) as ex:
        main(["--version"])  # argparse version action prints and exits 0
    assert ex.value.code == 0


