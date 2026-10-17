import shlex
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "target, flags",
    [
        ("install", {"--editable"}),
        ("reinstall", {"--editable", "--force"}),
        ("update", {"--editable", "--force", "--upgrade"}),
    ],
)
def test_tool_environment_routes_keep_distinct_contracts(target, flags):
    result = subprocess.run(
        ["make", "--no-print-directory", "--dry-run", target, "UV=uv"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    tool = [line for line in result.stdout.splitlines() if " tool install " in line]
    command = shlex.split(*tool)
    assert command[:3] == ["uv", "tool", "install"]
    assert command[-1] == "."
    assert set(command[3:-1]) == flags
