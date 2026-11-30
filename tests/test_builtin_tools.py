import asyncio

import pytest

from subagent_orchestrator import file_tools


@pytest.fixture
def tools(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "auth.py").write_text("def login():\n    return check_token()\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("check_token")
    return {t.name: t for t in file_tools(tmp_path)}


def run(tool, **kwargs):
    return asyncio.run(tool.run(**kwargs))


def test_list_and_read(tools):
    assert run(tools["list_dir"]) == ".git/\npkg/"
    line2 = run(tools["read_file"], path="pkg/auth.py", start_line=2)
    assert line2 == "2:     return check_token()"


def test_search_skips_hidden_dirs(tools):
    assert run(tools["search"], query="CHECK_TOKEN") == "pkg/auth.py:2: return check_token()"


def test_path_traversal_is_blocked(tools):
    with pytest.raises(PermissionError):
        run(tools["read_file"], path="../outside.txt")
