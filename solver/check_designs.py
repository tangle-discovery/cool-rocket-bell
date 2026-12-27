#!/usr/bin/env python3
"""
Recompute every row of ../designs.csv twice: with solver.py, and with the JavaScript solver cut out of ../index.html
(run in Node). Prints how many rows come back the same and lists the ones that do not.
Needs Python 3.10+ and Node; no packages.
"""
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from solver import load_design, load_shared_data, solve_nozzle_cooling

HERE = Path(__file__).resolve().parent
JS = r"""
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const code = html.match(/<script>([\s\S]*?)<\/script>/)[1].split("// ============================================================================\n// Calibrated Blackbody")[0];
const box = { window: {}, Math, Number, Array, Object, JSON, console };
vm.createContext(box); vm.runInContext(code, box);
const designs = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(designs.map(d => { const r = box.window.RocketSolver.solveNozzleCooling(d); return [r.peak_Tw_C, r.dp_bar, r.valid]; })));
"""

SPEC, PROPS = load_shared_data()


def solve(design):
    r = solve_nozzle_cooling(design, SPEC, PROPS)
    return {k: r[k] for k in ("peak_Tw_C", "dp_bar", "valid", "under_700C")}


def main():
    rows = list(csv.DictReader(open(HERE.parent / "designs.csv", newline="")))
    designs = [load_design(r["design_id"]) for r in rows]
    page = json.loads(subprocess.run(["node", "-e", JS, str(HERE.parent / "index.html")], input=json.dumps(designs), capture_output=True, text=True, check=True).stdout)

    with ProcessPoolExecutor(2) as pool:
        python = list(pool.map(solve, designs, chunksize=50))

    same_csv, same_page, valid, cool, off = 0, 0, 0, 0, []
    for row, r, js in zip(rows, python, page):
        if abs(r["peak_Tw_C"] - float(row["peak_Tw_C"])) < 0.011 and abs(r["dp_bar"] - float(row["dp_bar"])) < 0.0011:
            same_csv += 1
        else:
            off.append((row["design_id"], float(row["peak_Tw_C"]), r["peak_Tw_C"], float(row["dp_bar"]), r["dp_bar"]))
        same_page += abs(js[0] - r["peak_Tw_C"]) < 0.011 and abs(js[1] - r["dp_bar"]) < 0.0011 and js[2] == r["valid"]
        valid += r["valid"]
        cool += r["valid"] and r["under_700C"]
    print(f"{len(rows)} designs: {same_csv} match designs.csv, {len(off)} do not")
    print(f"{same_page} give the same answer in the page and in Python")
    print(f"{valid} pass the printing and pressure rules, {cool} of them stay under 700 C")
    print("prefixes of the rows that differ:", sorted({o[0].rstrip("0123456789") for o in off}))
    for o in off[:5]:
        print("  %s: table %.2f C, now %.2f C; table %.3f bar, now %.3f bar" % o)


if __name__ == "__main__":
    main()
