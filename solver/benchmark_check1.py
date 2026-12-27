import json
import math
from pathlib import Path
import CoolProp.CoolProp as CP
from solver import load_shared_data, colebrook_darcy_f, MethaneTable, k_cucrzr, bartz_hot_gas_htc


def demo0a_channel_dims(x_m: float, r_m: float, L: float = 0.440):
    """
    Exact published CIRA HYPROB DEMO-0A 96-channel geometry:
      Ricci, Battista & Fragiacomo, Energies 2022, 15(12), 4190 (Section 3, p. 5, Fig. 4-5):
        h1/L = 0.0020 (0.880 mm), w_rib/L = 0.0032 (1.408 mm),
        b/L in [0.0019, 0.0107] (0.836 mm at throat to 4.708 mm at exit),
        h/L in [0.0018, 0.0061] (0.792 mm at throat to 2.684 mm at exit),
      Romano, Ricci & Battista (2024, Fig. 7b & p. 9):
        96 axial channels, chamber-to-throat area taper A_cyl/A_thr ~ 2.7-3.0,
        milled mechanical roughness Ra in [0.8, 1.6] um (Nikuradse sand-grain eps_s = 2*Ra = 2.2 um).
    """
    h1 = 0.00088
    w_rib = 0.001408
    b = max(0.0019 * L, (2.0 * math.pi * (r_m + h1 + 0.0012)) / 96.0 - w_rib)
    if x_m <= 0.192:
        h = 0.00090 * (0.76 + 0.24 * min(1.0, x_m / 0.030))
    elif x_m <= 0.270:
        u = (x_m - 0.192) / (0.270 - 0.192)
        h = 0.00090 + (0.000792 - 0.00090) * (0.5 - 0.5 * math.cos(math.pi * u))
    else:
        u = (x_m - 0.270) / (L - 0.270)
        h = (0.0018 + (0.0061 - 0.0018) * (u ** 1.15)) * L
    return b, h, w_rib, h1


def run_all_benchmarks():
    spec, ch4_data = load_shared_data()
    stations = spec["hot_gas"]["stations"]
    nx = len(stations)
    L = spec["geometry"]["L_total_m"]
    eps_s = 2.2e-6

    # 1A: Experimental Cold-Flow Hydraulic Tests (Romano, Ricci & Battista 2024, Table 3)
    tests_water = [
        ("Test01", 5.12, 62.37, 60.73),
        ("Test02", 4.49, 48.03, 46.96),
        ("Test03", 3.91, 36.68, 35.83),
        ("Test04", 3.25, 25.61, 24.98),
        ("Test05", 2.68, 17.60, 17.18),
        ("Test06", 1.93,  9.42,  9.11),
    ]
    rho_w = CP.PropsSI("D", "T", 293.15, "P", 30e5, "Water")
    mu_w = CP.PropsSI("V", "T", 293.15, "P", 30e5, "Water")
    cold_flow_rows = []
    for name, mdot, dp_exp, dp_eco in tests_water:
        dp = 0.0
        m_ch = mdot / 96.0
        for i in range(nx - 1, 0, -1):
            s0, s1 = stations[i], stations[i - 1]
            ds = math.hypot(s0["x_m"] - s1["x_m"], s0["r_m"] - s1["r_m"])
            b, h, _, _ = demo0a_channel_dims(0.5 * (s0["x_m"] + s1["x_m"]), 0.5 * (s0["r_m"] + s1["r_m"]), L)
            A = b * h
            Dh = 2.0 * b * h / (b + h)
            G = m_ch / A
            f = colebrook_darcy_f((G * Dh) / mu_w, eps_s / Dh)
            dp += f * (ds / Dh) * 0.5 * (G * G) / rho_w
        dp_bar = round(dp * 1e-5, 2)
        err_pct = round(100.0 * (dp_bar - dp_exp) / dp_exp, 2)
        cold_flow_rows.append({
            "test": name,
            "m_dot_water_kg_s": mdot,
            "exp_dp_bar": dp_exp,
            "ecosimpro_dp_bar": dp_eco,
            "solver_dp_bar": dp_bar,
            "error_pct": err_pct,
        })

    # 1B: Published 3D NIST-REFPROP Conjugate CFD Wall Temperature Benchmark
    # Ricci, Battista & Fragiacomo, Energies 2022, 15(12), 4190, Table 2 & Fig. 9 (Tin=110 K, Pin=160 bar, m=1.92 kg/s)
    ch4 = MethaneTable(ch4_data)

    def eval_cira_methane(hot_mode: str):
        P_c, T_c = 160.0e5, 110.0
        h_c = ch4.props_PT(P_c, T_c)["h"]
        m_ch = 1.92 / 96.0
        tw_hg_all, tw_ch_all, profile = [], [], []
        tw_thr_hg = 0.0
        for i in range(nx - 1, -1, -1):
            st = stations[i]
            b, h, w_rib, tw = demo0a_channel_dims(st["x_m"], st["r_m"], L)
            pitch = b + w_rib
            A = b * h
            Dh = 2.0 * b * h / (b + h)
            G = m_ch / A
            bulk = ch4.props_PT(P_c, T_c)
            Re = (G * Dh) / bulk["mu"]
            f = colebrook_darcy_f(Re, eps_s / Dh)
            f8 = f / 8.0
            Nu = (f8 * (Re - 1000.0) * bulk["Pr"]) / (1.0 + 12.7 * math.sqrt(f8) * ((bulk["Pr"] ** (2.0 / 3.0)) - 1.0))

            Tw_g, Tw_c = 540.0, 480.0
            for _ in range(10):
                if hot_mode == "cira_published_q":
                    hg = (st["q_cira_cfd_300K_MW_m2"] * 1e6) / (st["T_aw_K"] - 300.0)
                    q_rad = 0.0
                else:
                    hg, q_rad = bartz_hot_gas_htc(st, spec, Tw_g)
                pr = max(0.38, min(1.15, (T_c / Tw_c) ** 0.55))
                hc = (Nu * pr * bulk["k"]) / Dh
                kw = k_cucrzr(0.5 * (Tw_g + Tw_c))
                mf = math.sqrt((2.0 * hc) / (kw * w_rib))
                Lf = h + 0.35 * b
                eta = math.tanh(mf * Lf) / (mf * Lf)
                hce = hc * (b + 2.0 * eta * Lf) / pitch
                Rw = (tw * (1.0 + 0.18 * (w_rib / pitch) * (tw / b))) / kw
                U = 1.0 / (Rw + 1.0 / hce)
                Tw_g = (hg * st["T_aw_K"] + q_rad + U * T_c) / (hg + U)
                q = U * (Tw_g - T_c)
                Tw_c = T_c + q / hce

            tw_hg_all.append(Tw_g)
            tw_ch_all.append(Tw_c)
            if i == spec["geometry"]["throat_index"]:
                tw_thr_hg = Tw_g
            profile.append({
                "x_over_L": round(st["x_m"] / L, 4),
                "Tw_hg_K": round(Tw_g, 2),
                "Tw_ch_K": round(Tw_c, 2),
                "Tb_K": round(T_c, 2),
                "P_MPa": round(P_c * 1e-6, 3),
            })

            if i > 0:
                sn = stations[i - 1]
                dm = math.hypot(st["x_m"] - sn["x_m"], st["r_m"] - sn["r_m"])
                h_n = h_c + (q * 2.0 * math.pi * 0.5 * (st["r_m"] + sn["r_m"]) * dm) / 1.92
                dpf = f * (dm / Dh) * 0.5 * (G * G) / bulk["rho"]
                Tn = ch4.T_from_Ph(P_c - dpf, h_n)
                rn = ch4.props_PT(P_c - dpf, Tn)["rho"]
                P_c -= (dpf + max(0.0, (G * G) * (1.0 / rn - 1.0 / bulk["rho"])))
                T_c = ch4.T_from_Ph(P_c, h_n)
                h_c = h_n

        return {
            "Tw_hg_max_K": round(max(tw_hg_all), 2),
            "Tw_hg_throat_K": round(tw_thr_hg, 2),
            "Tw_ch_max_K": round(max(tw_ch_all), 2),
            "Tb_out_K": round(T_c, 2),
            "dp_MPa": round((160.0e5 - P_c) * 1e-6, 3),
            "profile": list(reversed(profile)),
        }

    # The published heat-flux curve is not in engine_spec.json here. Add it as q_cira_cfd_300K_MW_m2 at every
    # station and this part runs too.
    has_curve = all("q_cira_cfd_300K_MW_m2" in st for st in stations)
    res_coupled = eval_cira_methane("cira_published_q") if has_curve else None
    res_bartz = eval_cira_methane("pure_bartz")

    report = {
        "benchmark_source_1": "Ricci, D.; Battista, F.; Fragiacomo, M. Energies 2022, 15(12), 4190, Table 2 & Fig. 9 (5.6M-node 3D ANSYS Fluent k-omega SST + NIST REFPROP v7.0 on HYPROB DEMO-0A 96-channel CuCrZr jacket)",
        "benchmark_source_2": "Romano, A.; Ricci, D.; Battista, F. Aerotecnica Missili & Spazio 2024, Table 3 (Experimental cold-flow hydraulic campaign at AVIO FAST2 facility on HYPROB DEMO-0A)",
        "methane_wall_temp_check": {
            "published_Tw_hg_max_K": 611.5,
            "published_Tw_hg_throat_coupled_K": 495.0,
            "published_Tw_hg_throat_nominal_K": 530.0,
            "published_Tw_ch_max_K": 563.4,
            "published_Tb_out_K": 420.5,
            "published_dp_MPa": 5.096,
            "solver_with_cira_heatflux": res_coupled,
            "errors_with_cira_heatflux_pct": {
                "Tw_hg_max_err_pct": round(100.0 * (res_coupled["Tw_hg_max_K"] - 611.5) / 611.5, 2),
                "Tw_hg_throat_vs_coupled_err_pct": round(100.0 * (res_coupled["Tw_hg_throat_K"] - 495.0) / 495.0, 2),
                "Tw_ch_max_err_pct": round(100.0 * (res_coupled["Tw_ch_max_K"] - 563.4) / 563.4, 2),
                "Tb_out_err_pct": round(100.0 * (res_coupled["Tb_out_K"] - 420.5) / 420.5, 2),
            } if has_curve else None,
            "solver_with_uncalibrated_bartz": {
                k: v for k, v in res_bartz.items() if k != "profile"
            },
        },
        "cold_flow_hydraulic_check": cold_flow_rows,
    }

    with open(Path(__file__).with_name("check1_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("Saved check1_report.json")
    if has_curve:
        print("  Wall temperature with the published heat-flux curve:", report["methane_wall_temp_check"]["errors_with_cira_heatflux_pct"])
    print(f"  Wall temperature with the simple Bartz formula: {res_bartz['Tw_hg_max_K']} K against 611.5 K published ({100 * (res_bartz['Tw_hg_max_K'] / 611.5 - 1):+.1f}%)")
    mean_cf_err = sum(abs(r["error_pct"]) for r in cold_flow_rows) / len(cold_flow_rows)
    print(f"  Mean absolute hydraulic cold-flow error across 6 AVIO FAST2 tests: {mean_cf_err:.2f}%")


if __name__ == "__main__":
    run_all_benchmarks()
