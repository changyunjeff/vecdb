from __future__ import annotations

import pytest


def test_vecdb_help_exits_zero() -> None:
    # Validate that CLI help is available (WBS 2.6: vecdb --help)
    from vecdb.cli import main

    with pytest.raises(SystemExit) as ex:
        main(["-h"])  # argparse prints help and raises SystemExit(0)
    assert ex.value.code == 0


