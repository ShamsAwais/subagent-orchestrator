"""Read-only file tools confined to a workspace root."""

from __future__ import annotations

from pathlib import Path

from .tools import Tool, tool


def file_tools(root: str | Path, max_matches: int = 50) -> list[Tool]:
    base = Path(root).resolve()

    def _safe(path: str) -> Path:
        p = (base / path).resolve()
        if not p.is_relative_to(base):
            raise PermissionError(f"path escapes workspace root: {path}")
        return p

    @tool
    def list_dir(path: str = ".") -> str:
        """List a directory relative to the workspace root. Directories end with '/'."""
        entries = _safe(path).iterdir()
        return "\n".join(sorted(f"{e.name}/" if e.is_dir() else e.name for e in entries))

    @tool
    def read_file(path: str, start_line: int = 1, end_line: int = 400) -> str:
        """Read a text file relative to the workspace root (1-based, inclusive line range)."""
        lines = _safe(path).read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[start_line - 1 : end_line]
        return "\n".join(f"{i}: {line}" for i, line in enumerate(selected, start=start_line))

    @tool
    def search(query: str, path: str = ".") -> str:
        """Case-insensitive substring search in text files. Returns 'file:line: text' matches."""
        needle = query.lower()
        start = _safe(path)
        hits: list[str] = []
        for f in [start] if start.is_file() else sorted(start.rglob("*")):
            rel = f.relative_to(base)
            if (
                not f.is_file()
                or any(part.startswith(".") for part in rel.parts)
                or not f.resolve().is_relative_to(base)
            ):
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    hits.append(f"{rel.as_posix()}:{n}: {line.strip()}")
                    if len(hits) >= max_matches:
                        return "\n".join(hits) + "\n... [more matches omitted]"
        return "\n".join(hits) or "No matches."

    return [list_dir, read_file, search]
