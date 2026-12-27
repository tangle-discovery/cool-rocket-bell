#!/usr/bin/env python3
"""
The wide search: 560 designs in each of four families (straight, spiral, branching, lattice), bred over ten rounds from a
fixed random seed. Writes search_rerun.csv beside this file, to compare with the ST, SP, BR and LT rows of ../designs.csv.
The first 223 rows (D...) and the last 150 (PL..., a local polish that found the winner) came from scripts that were not kept.
"""
import csv
import random
import sys
import time

from pathlib import Path
from solver import load_shared_data, solve_nozzle_cooling

COLUMNS = [
    "design_id", "generation", "family", "inlet_position", "flow_direction",
    "n_channels", "t_wall_mm", "rib_throat_mm", "rib_flare",
    "h_throat_mm", "h_chamber_mm", "h_exit_mm",
    "helix_throat_deg", "helix_end_deg", "x_twist_m", "w_twist_m",
    "x_inlet_m", "split_upstream_frac",
    "branch_noz_mult", "branch_ch_mult", "x_split_noz_m", "x_split_ch_m",
    "peak_Tw_C", "peak_x_m", "throat_Tw_C", "T_out_C", "dp_bar",
    "min_w_mm", "max_w_mm", "min_h_mm", "min_rib_mm", "max_overhang_deg",
    "printable", "within_dp", "valid", "under_700C", "refusal_reason", "note"
]


def sample_random_design(fam: str, rng: random.Random) -> dict:
    inlet = rng.choices(["nozzle_exit", "mid_bell_split", "injector_end"], weights=[0.66, 0.24, 0.10])[0]
    d = {
        "family": fam,
        "inlet_position": inlet,
        "flow_direction": "coflow" if inlet == "injector_end" else "counterflow",
        "t_wall_mm": round(rng.uniform(0.77, 0.96), 2),
        "rib_throat_mm": round(rng.uniform(0.68, 0.92), 2),
    }
    if inlet == "mid_bell_split":
        d["x_inlet_m"] = round(rng.uniform(0.310, 0.375), 3)
        d["split_upstream_frac"] = round(rng.uniform(0.80, 0.92), 2)

    if fam == "straight":
        d["n_channels"] = rng.choice(range(60, 122, 2))
        d["rib_flare"] = round(rng.uniform(0.55, 1.15), 2)
        d["h_throat_mm"] = round(rng.uniform(1.80, 3.80), 2)
        d["h_chamber_mm"] = round(rng.uniform(2.30, 4.80), 2)
        d["h_exit_mm"] = round(rng.uniform(3.00, 5.60), 2)
        d["helix_throat_deg"] = 0.0
        d["helix_end_deg"] = 0.0
        d["x_twist_m"] = 0.270
        d["w_twist_m"] = 0.100
    elif fam == "spiral":
        d["n_channels"] = rng.choice(range(64, 114, 2))
        d["rib_flare"] = round(rng.uniform(0.35, 1.00), 2)
        d["h_throat_mm"] = round(rng.uniform(1.90, 3.70), 2)
        d["h_chamber_mm"] = round(rng.uniform(2.40, 4.40), 2)
        d["h_exit_mm"] = round(rng.uniform(3.20, 5.60), 2)
        d["helix_throat_deg"] = round(rng.uniform(14.0, 46.0), 1)
        d["helix_end_deg"] = round(rng.uniform(6.0, 40.0), 1)
        d["x_twist_m"] = round(rng.uniform(0.01, 0.29), 3)
        d["w_twist_m"] = round(rng.uniform(0.05, 0.20), 3)
    elif fam == "branching":
        d["n_channels"] = rng.choice(range(48, 92, 2))
        d["rib_flare"] = round(rng.uniform(0.05, 0.55), 2)
        d["h_throat_mm"] = round(rng.uniform(1.60, 3.40), 2)
        d["h_chamber_mm"] = round(rng.uniform(2.10, 4.20), 2)
        d["h_exit_mm"] = round(rng.uniform(2.60, 5.20), 2)
        d["helix_throat_deg"] = round(rng.uniform(6.0, 38.0), 1)
        d["helix_end_deg"] = round(rng.uniform(4.0, 32.0), 1)
        d["x_twist_m"] = round(rng.uniform(0.01, 0.28), 3)
        d["w_twist_m"] = round(rng.uniform(0.06, 0.19), 3)
        d["branch_noz_mult"] = rng.choice([1.5, 2.0])
        d["branch_ch_mult"] = rng.choice([1.5, 2.0])
        d["x_split_noz_m"] = round(rng.uniform(0.315, 0.370), 3)
        d["x_split_ch_m"] = round(rng.uniform(0.175, 0.235), 3)
    else:  # lattice
        d["n_channels"] = rng.choice(range(30, 84, 2))
        d["rib_flare"] = round(rng.uniform(0.15, 0.75), 2)
        d["h_throat_mm"] = round(rng.uniform(2.60, 6.20), 2)
        d["h_chamber_mm"] = round(rng.uniform(3.40, 6.20), 2)
        d["h_exit_mm"] = round(rng.uniform(3.80, 6.20), 2)
        d["helix_throat_deg"] = round(rng.uniform(22.0, 48.0), 1)
        d["helix_end_deg"] = round(rng.uniform(18.0, 45.0), 1)
        d["x_twist_m"] = round(rng.uniform(0.02, 0.28), 3)
        d["w_twist_m"] = round(rng.uniform(0.06, 0.20), 3)
    return d


def mutate_design(parent: dict, rng: random.Random, scale: float = 1.0) -> dict:
    d = dict(parent)
    fam = d["family"]
    if rng.random() < 0.45:
        lo_n = 30 if fam == "lattice" else (46 if fam == "branching" else 60)
        hi_n = 88 if fam == "lattice" else (94 if fam == "branching" else 120)
        d["n_channels"] = max(lo_n, min(hi_n, int(d["n_channels"]) + rng.choice([-4, -2, 2, 4])))
    if rng.random() < 0.5:
        d["t_wall_mm"] = round(max(0.80, min(0.95, d["t_wall_mm"] + rng.uniform(-0.03, 0.03) * scale)), 2)
    if rng.random() < 0.5:
        d["rib_throat_mm"] = round(max(0.70, min(0.92, d["rib_throat_mm"] + rng.uniform(-0.03, 0.03) * scale)), 2)
    if rng.random() < 0.5:
        d["rib_flare"] = round(max(0.02, min(1.18, d["rib_flare"] + rng.uniform(-0.08, 0.08) * scale)), 2)
    for hk, hmax in [("h_throat_mm", 5.5), ("h_chamber_mm", 6.2), ("h_exit_mm", 6.2)]:
        if rng.random() < 0.65:
            d[hk] = round(max(0.90, min(hmax, d[hk] + rng.uniform(-0.28, 0.28) * scale)), 2)
    if fam != "straight":
        if rng.random() < 0.65:
            d["helix_throat_deg"] = round(max(2.0, min(52.0, d["helix_throat_deg"] + rng.uniform(-4.5, 4.5) * scale)), 1)
        if rng.random() < 0.65:
            d["helix_end_deg"] = round(max(0.0, min(46.0, d["helix_end_deg"] + rng.uniform(-4.5, 4.5) * scale)), 1)
        if rng.random() < 0.45:
            d["x_twist_m"] = round(max(0.00, min(0.33, d["x_twist_m"] + rng.uniform(-0.04, 0.04) * scale)), 3)
        if rng.random() < 0.35:
            d["w_twist_m"] = round(max(0.04, min(0.22, d["w_twist_m"] + rng.uniform(-0.025, 0.025) * scale)), 3)
    if d.get("inlet_position") == "mid_bell_split" and rng.random() < 0.4:
        d["split_upstream_frac"] = round(max(0.78, min(0.93, d.get("split_upstream_frac", 0.85) + rng.uniform(-0.03, 0.03))), 2)
    if fam == "branching" and rng.random() < 0.35:
        d["x_split_ch_m"] = round(max(0.160, min(0.245, d["x_split_ch_m"] + rng.uniform(-0.015, 0.015))), 3)
        d["x_split_noz_m"] = round(max(0.305, min(0.380, d["x_split_noz_m"] + rng.uniform(-0.015, 0.015))), 3)
    return d


def score_result(res: dict, target_dp: float = 10.0) -> float:
    pen = 0.0
    if not res["printable"]:
        pen += 800.0
    if res["dp_bar"] > target_dp:
        pen += 220.0 + 60.0 * (res["dp_bar"] - target_dp)
    return res["peak_Tw_C"] + pen + 0.05 * res["dp_bar"]


def main():
    t0 = time.time()
    spec, ch4 = load_shared_data()
    all_rows = []
    prefixes = {"straight": "ST", "spiral": "SP", "branching": "BR", "lattice": "LT"}
    family_best_10bar = {}
    family_best_8p6bar = {}  # a second list for designs that lose less pressure

    for f_idx, fam in enumerate(["straight", "spiral", "branching", "lattice"]):
        rng = random.Random(20261224 + 101 * (f_idx + 1))
        pop_size = 56
        n_gens = 10  # 560 designs per family
        pop = [sample_random_design(fam, rng) for _ in range(pop_size)]
        counter = 1

        for g in range(1, n_gens + 1):
            scored_10 = []
            scored_86 = []
            for d in pop:
                res = solve_nozzle_cooling(d, spec, ch4)
                did = f"{prefixes[fam]}{counter:04d}"
                counter += 1
                row = {
                    "design_id": did,
                    "generation": g,
                    "family": fam,
                    "inlet_position": d["inlet_position"],
                    "flow_direction": d["flow_direction"],
                    "n_channels": d["n_channels"],
                    "t_wall_mm": d["t_wall_mm"],
                    "rib_throat_mm": d["rib_throat_mm"],
                    "rib_flare": d["rib_flare"],
                    "h_throat_mm": d["h_throat_mm"],
                    "h_chamber_mm": d["h_chamber_mm"],
                    "h_exit_mm": d["h_exit_mm"],
                    "helix_throat_deg": d.get("helix_throat_deg", 0.0),
                    "helix_end_deg": d.get("helix_end_deg", 0.0),
                    "x_twist_m": d.get("x_twist_m", 0.270),
                    "w_twist_m": d.get("w_twist_m", 0.100),
                    "x_inlet_m": d.get("x_inlet_m", ""),
                    "split_upstream_frac": d.get("split_upstream_frac", ""),
                    "branch_noz_mult": d.get("branch_noz_mult", ""),
                    "branch_ch_mult": d.get("branch_ch_mult", ""),
                    "x_split_noz_m": d.get("x_split_noz_m", ""),
                    "x_split_ch_m": d.get("x_split_ch_m", ""),
                    "peak_Tw_C": res["peak_Tw_C"],
                    "peak_x_m": res["peak_x_m"],
                    "throat_Tw_C": res["throat_Tw_C"],
                    "T_out_C": res["T_out_C"],
                    "dp_bar": res["dp_bar"],
                    "min_w_mm": res["min_w_mm"],
                    "max_w_mm": res["max_w_mm"],
                    "min_h_mm": res["min_h_mm"],
                    "min_rib_mm": res["min_rib_mm"],
                    "max_overhang_deg": res["max_overhang_deg"],
                    "printable": res["printable"],
                    "within_dp": res["within_dp"],
                    "valid": res["valid"],
                    "under_700C": res["under_700C"],
                    "refusal_reason": res["refusal_reason"],
                    "note": f"Wide {fam} gen {g}",
                }
                all_rows.append(row)
                scored_10.append((score_result(res, 10.0), d, res, row))
                scored_86.append((score_result(res, 8.60), d, res, row))

                if res["valid"]:
                    if fam not in family_best_10bar or res["peak_Tw_C"] < family_best_10bar[fam]["res"]["peak_Tw_C"]:
                        family_best_10bar[fam] = {"id": did, "params": dict(d), "res": res, "row": row}
                    if res["dp_bar"] <= 8.60:
                        if fam not in family_best_8p6bar or res["peak_Tw_C"] < family_best_8p6bar[fam]["res"]["peak_Tw_C"]:
                            family_best_8p6bar[fam] = {"id": did, "params": dict(d), "res": res, "row": row}

            scored_10.sort(key=lambda x: x[0])
            scored_86.sort(key=lambda x: x[0])
            elites = [x[1] for x in scored_10[:7]] + [x[1] for x in scored_86[:4]]
            scale = max(0.30, 1.0 - 0.07 * g)
            next_pop = [dict(e) for e in elites[:6]]
            while len(next_pop) < pop_size:
                if rng.random() < 0.82:
                    next_pop.append(mutate_design(rng.choice(elites), rng, scale=scale))
                else:
                    next_pop.append(sample_random_design(fam, rng))
            pop = next_pop

        b10 = family_best_10bar[fam]
        b86 = family_best_8p6bar.get(fam)
        print(f"[{fam:9s}] Best <=10.0 bar: {b10['id']} peak={b10['res']['peak_Tw_C']:6.2f} C @ {b10['res']['dp_bar']:5.2f} bar ({b10['params']['inlet_position']}) | Best <=8.60 bar: {b86['id'] if b86 else 'none'} {b86['res']['peak_Tw_C'] if b86 else -1:6.2f} C @ {b86['res']['dp_bar'] if b86 else -1:5.2f} bar")

    out = Path(__file__).with_name("search_rerun.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} designs to {out.name} in {time.time() - t0:.1f}s")

    kept = {r["design_id"]: r for r in csv.DictReader(open(Path(__file__).parent.parent / "designs.csv", newline=""))}
    same = sum(all(str(r[c]) == kept[r["design_id"]][c] or (r[c] != "" and kept[r["design_id"]][c] != "" and c not in ("family", "inlet_position", "flow_direction", "refusal_reason", "note", "printable", "within_dp", "valid", "under_700C") and float(r[c]) == float(kept[r["design_id"]][c])) for c in COLUMNS) for r in all_rows)
    print(f"{same} of {len(all_rows)} rows equal the ones in designs.csv")


if __name__ == "__main__":
    main()
