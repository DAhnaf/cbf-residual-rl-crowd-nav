"""
Regenerate src/ and tests/ from the notebook's %%writefile cells.

The notebook is the single source of truth: every module is written by a
`%%writefile <name>.py` cell. After editing a cell, run

    python scripts/sync_src_from_notebook.py notebooks/CBFRL_Nav_7_1.ipynb

and commit the notebook together with the regenerated files, so the
repository code always matches the notebook that produced the results.

tests.py is written to tests/test_validation.py so pytest collects it.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENAME = {"tests.py": os.path.join("tests", "test_validation.py")}


def writefile_cells(nb_path):
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        first, _, body = src.partition("\n")
        parts = first.split()
        if len(parts) >= 2 and parts[0] == "%%writefile":
            yield parts[-1], body


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("notebook", help="path to the .ipynb file")
    ap.add_argument("--check", action="store_true",
                    help="only report files that differ from the notebook; exit 1 if any do")
    args = ap.parse_args()

    changed, n = [], 0
    for name, body in writefile_cells(args.notebook):
        rel = RENAME.get(name, os.path.join("src", os.path.basename(name)))
        path = os.path.join(ROOT, rel)
        n += 1
        old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
        if old == body:
            continue
        changed.append(rel)
        if not args.check:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(body)

    verb = "differ from" if args.check else "updated from"
    print(f"{n} %%writefile cells found; {len(changed)} file(s) {verb} the notebook")
    for rel in changed:
        print("  ", rel)
    if args.check and changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
