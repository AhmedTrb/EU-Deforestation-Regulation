"""Small notebook CLI: read and edit .ipynb cells without touching raw JSON.

Usage (cell indices are 0-based; ranges like 3-5 and lists like 1,4 are accepted):
  uv run python scripts/nb.py list  NB                      # index, type, line count, first line
  uv run python scripts/nb.py show  NB 2,5-7 [--outputs]    # print cell sources (and text outputs)
  uv run python scripts/nb.py grep  NB PATTERN              # regex search in sources: cell:line
  uv run python scripts/nb.py set   NB 4 [--file F]         # replace cell 4 source (stdin default)
  uv run python scripts/nb.py replace NB 4 OLD NEW         # replace a unique text snippet in cell 4
  uv run python scripts/nb.py add  NB [--after 4] [--type markdown] [--file F]   # insert a cell
  uv run python scripts/nb.py del   NB 4,6                  # delete cells
  uv run python scripts/nb.py exec  NB 1-4                  # run code cells headless
  uv run python scripts/nb.py clear NB                      # strip all outputs and execution counts
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat

AS_VERSION = 4


def parse_indices(spec: str, n_cells: int) -> list[int]:
    """'1,3-5' -> [1, 3, 4, 5]; negative single indices count from the end."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if re.fullmatch(r"\d+-\d+", part):
            lo, hi = map(int, part.split("-"))
            out.extend(range(lo, hi + 1))
        else:
            idx = int(part)
            out.append(idx + n_cells if idx < 0 else idx)
    bad = [i for i in out if not 0 <= i < n_cells]
    if bad:
        raise SystemExit(f"cell index out of range (notebook has {n_cells} cells): {bad}")
    return out


def read_source(file: str | None) -> str:
    text = Path(file).read_text(encoding="utf-8") if file else sys.stdin.read()
    return text.strip("\n")


def load(path: Path) -> nbformat.NotebookNode:
    return nbformat.read(path, as_version=AS_VERSION)


def save(nb: nbformat.NotebookNode, path: Path) -> None:
    nbformat.validate(nb)
    nbformat.write(nb, path)


def text_outputs(cell: nbformat.NotebookNode) -> str:
    chunks = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            chunks.append(out.get("text", ""))
        elif out.get("output_type") == "error":
            chunks.append(f"{out.get('ename')}: {out.get('evalue')}")
        elif "text/plain" in out.get("data", {}):
            chunks.append(out["data"]["text/plain"])
        elif out.get("data"):
            chunks.append(f"<{', '.join(out['data'])}>")
    return "\n".join(chunks)


def cmd_list(nb, _args) -> None:
    for i, cell in enumerate(nb.cells):
        lines = cell.source.splitlines() or [""]
        first = next((ln for ln in lines if ln.strip()), "")[:90]
        print(f"[{i:>3}] {cell.cell_type:<8} {len(lines):>4}L  {first}")


def cmd_show(nb, args) -> None:
    for i in parse_indices(args.cells, len(nb.cells)):
        cell = nb.cells[i]
        print(f"----- [{i}] {cell.cell_type} -----")
        print(cell.source)
        if args.outputs and cell.cell_type == "code" and cell.get("outputs"):
            print(f"----- [{i}] outputs -----")
            print(text_outputs(cell))


def cmd_grep(nb, args) -> None:
    pattern = re.compile(args.pattern)
    for i, cell in enumerate(nb.cells):
        for n, line in enumerate(cell.source.splitlines(), 1):
            if pattern.search(line):
                print(f"[{i}]:{n}: {line}")


def cmd_set(nb, args) -> bool:
    (i,) = parse_indices(args.cell, len(nb.cells))
    nb.cells[i].source = read_source(args.file)
    if nb.cells[i].cell_type == "code":
        nb.cells[i].outputs, nb.cells[i].execution_count = [], None
    print(f"set cell [{i}]")
    return True


def cmd_replace(nb, args) -> bool:
    (i,) = parse_indices(args.cell, len(nb.cells))
    source = nb.cells[i].source
    count = source.count(args.old)
    if count != 1:
        raise SystemExit(f"'old' text found {count} times in cell [{i}]; must match once")
    nb.cells[i].source = source.replace(args.old, args.new)
    if nb.cells[i].cell_type == "code":
        nb.cells[i].outputs, nb.cells[i].execution_count = [], None
    print(f"replaced text in cell [{i}]")
    return True


def cmd_add(nb, args) -> bool:
    source = read_source(args.file)
    make = nbformat.v4.new_markdown_cell if args.type == "markdown" else nbformat.v4.new_code_cell
    pos = len(nb.cells) if args.after is None else parse_indices(args.after, len(nb.cells))[0] + 1
    nb.cells.insert(pos, make(source))
    print(f"added {args.type} cell at [{pos}]")
    return True


def cmd_del(nb, args) -> bool:
    for i in sorted(parse_indices(args.cells, len(nb.cells)), reverse=True):
        del nb.cells[i]
        print(f"deleted cell [{i}]")
    return True


def cmd_exec(nb, args) -> None:
    namespace: dict = {"__name__": "__main__"}
    for i in parse_indices(args.cells, len(nb.cells)):
        cell = nb.cells[i]
        if cell.cell_type != "code":
            continue
        print(f"----- running [{i}] -----", flush=True)
        exec(compile(cell.source, f"<cell {i}>", "exec"), namespace)  # noqa: S102 - local dev tool


def cmd_clear(nb, _args) -> bool:
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    print("cleared outputs")
    return True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["list", "show", "grep", "set", "replace", "add", "del", "exec", "clear"]:
        p = sub.add_parser(name)
        p.add_argument("notebook", type=Path)
        if name in {"show", "del", "exec"}:
            p.add_argument("cells")
        if name == "show":
            p.add_argument("--outputs", action="store_true")
        if name == "grep":
            p.add_argument("pattern")
        if name in {"set", "replace"}:
            p.add_argument("cell")
        if name == "replace":
            p.add_argument("old")
            p.add_argument("new")
        if name in {"set", "add"}:
            p.add_argument("--file")
        if name == "add":
            p.add_argument("--after")
            p.add_argument("--type", choices=["code", "markdown"], default="code")
    args = parser.parse_args()
    nb = load(args.notebook)
    changed = globals()[f"cmd_{args.command}"](nb, args)
    if changed:
        save(nb, args.notebook)


if __name__ == "__main__":
    main()
