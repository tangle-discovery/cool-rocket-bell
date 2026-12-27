#!/usr/bin/env python3
"""
Check 2: Independently written second calculation for CIRA HYPROB DEMO-0A cooling channels.
Methodology differences vs primary 1D fin-efficiency lookup-table solver:
  1. Direct CoolProp Helmholtz EOS calls (CoolProp.PropsSI for Methane), no precomputed table.
  2. Explicit 2D Finite-Volume solid heat conduction matrix (A * T = b) over the symmetric
     half-pitch CuCrZr cross-section (hot-gas wall + vertical rib + close-out roof) at each
     station instead of an analytical 1D fin-efficiency approximation.
  3. Petukhov-Kirillov turbulent convection + Haaland explicit rough-wall friction + 2-stage
     predictor-corrector (Heun) spatial integration along the true 3D channel arc length.
"""
import json
import math
import sys
import numpy as np
from CoolProp.CoolProp import PropsSI


def cu_conductivity(T_K: np.ndarray) -> np.ndarray:
    """De Groh et al. (2008) CuCrZr thermal conductivity [W/(m*K)]."""
    Tc = np.clip(T_K, 100.0, 1250.0)
    dT = Tc - 300.0
    return 320.0 + 0.032 * dT - 2.8e-5 * dT * dT


def methane_state_PT(P_Pa: float, T_K: float) -> dict:
    """Direct CoolProp Helmholtz EOS evaluation at (P, T)."""
    P_c = max(12.0e5, min(250.0e5, float(P_Pa)))
    T_c = max(95.0, min(980.0, float(T_K)))
    rho = PropsSI("D", "P", P_c, "T", T_c, "Methane")
    cp = PropsSI("Cpmass", "P", P_c, "T", T_c, "Methane")
    mu = PropsSI("V", "P", P_c, "T", T_c, "Methane")
    lam = PropsSI("L", "P", P_c, "T", T_c, "Methane")
    h = PropsSI("Hmass", "P", P_c, "T", T_c, "Methane")
    return {"rho": rho, "cp": cp, "mu": mu, "k": lam, "h": h, "Pr": cp * mu / lam}


def methane_T_from_Ph(P_Pa: float, h_J_kg: float, T_guess: float) -> float:
    """Invert Hmass(P, T) = h_J_kg directly against CoolProp via damped Newton steps."""
    P_c = max(12.0e5, min(250.0e5, float(P_Pa)))
    T = max(96.0, min(960.0, float(T_guess)))
    for _ in range(6):
        h_curr = PropsSI("Hmass", "P", P_c, "T", T, "Methane")
        err = h_J_kg - h_curr
        if abs(err) < 8.0:
            break
        cp_curr = PropsSI("Cpmass", "P", P_c, "T", T, "Methane")
        T = max(95.0, min(975.0, T + err / max(900.0, cp_curr)))
    return T


def haaland_friction(Re: float, eps_over_D: float) -> float:
    """Haaland (1983) explicit turbulent rough-pipe Darcy friction factor."""
    Re_e = max(2300.0, Re)
    term = (max(0.0, eps_over_D) / 3.7) ** 1.11 + 6.9 / Re_e
    inv_sqrt_f = -1.8 * math.log10(term)
    return 1.0 / (inv_sqrt_f * inv_sqrt_f)


def petukhov_kirillov_nu(Re: float, Pr: float, f_darcy: float) -> float:
    """Petukhov-Kirillov / Gnielinski turbulent rough-channel Nusselt correlation."""
    f8 = f_darcy / 8.0
    num = f8 * max(1200.0, Re - 1000.0) * Pr
    den = 1.0 + 12.7 * math.sqrt(f8) * (Pr ** (2.0 / 3.0) - 1.0)
    return max(10.0, num / den)


def hot_gas_bartz_and_rad(st: dict, geom: dict, op: dict, cstar_eff: float, Tw_K: float):
    """Classical Bartz (1957) boundary-layer h_g + grey-gas H2O/CO2 thermal radiation."""
    Dt = 2.0 * geom["R_throat_m"]
    Rc_mean = 0.5 * (geom["R_throat_curv_upstream_m"] + geom["R_throat_curv_downstream_m"])
    Pc = op["P_chamber_Pa"]
    T0 = 3543.0
    M = st["Mach"]
    gam = st["gamma_gas"]

    isen = 1.0 + 0.5 * (gam - 1.0) * M * M
    sigma = ((0.5 * (Tw_K / T0) * isen + 0.5) ** -0.68) * (isen ** -0.12)
    h_g = (
        0.026
        * (Dt ** -0.2)
        * ((st["mu_gas"] ** 0.2) * st["cp_gas"] / (st["Pr_gas"] ** 0.6))
        * ((Pc / cstar_eff) ** 0.8)
        * ((Dt / Rc_mean) ** 0.1)
        * ((1.0 / st["area_ratio"]) ** 0.9)
        * sigma
    )
    eps_rad = 0.07 * math.sqrt(max(0.01, st["P_gas_Pa"] / Pc))
    q_rad = eps_rad * 5.670374419e-8 * max(0.0, st["T_gas_K"] ** 4 - Tw_K ** 4)
    return h_g, q_rad


def solve_2d_solid_cross_section(
    half_pitch: float,
    half_w_ch: float,
    t_wall: float,
    h_ch: float,
    h_g: float,
    T_aw: float,
    q_rad: float,
    h_cool: float,
    T_cool: float,
    nx_c: int = 8,
    ny_wall: int = 4,
    ny_chan: int = 6,
    ny_roof: int = 3,
):
    """
    2D Finite-Volume steady conduction solve on the symmetric half-cell [0, half_pitch] x [0, H_tot]:
      - Bottom y = 0: hot-gas Robin BC q_in = h_g * (T_aw - T) + q_rad
      - Fluid cavity [0, half_w_ch] x [t_wall, t_wall + h_ch]: excluded from solid domain;
        its 3 bounding solid faces (floor, vertical rib wall, top close-out roof) carry
        convective Robin BC q_out = h_cool * (T - T_cool)
      - Symmetry planes x = 0, x = half_pitch and outer jacket top y = H_tot: adiabatic.
    Returns (Tw_hg_area_avg_K, Tw_hg_max_K, Tw_cool_wetted_avg_K, q_hg_avg_W_m2).
    """
    t_roof = min(1.1e-3, max(0.5e-3, 0.35 * (2.0 * half_w_ch)))
    # Non-uniform x grid aligned EXACTLY with channel/rib interface x = half_w_ch
    nx_fluid = max(3, int(round(nx_c * (half_w_ch / max(1e-5, half_pitch)))))
    nx_fluid = min(nx_c - 2, nx_fluid)
    nx_rib = nx_c - nx_fluid

    dx_f = half_w_ch / nx_fluid
    dx_r = max(1e-5, half_pitch - half_w_ch) / nx_rib
    dx_arr = np.array([dx_f] * nx_fluid + [dx_r] * nx_rib, dtype=np.float64)

    dy_w = t_wall / ny_wall
    dy_c = h_ch / ny_chan
    dy_t = t_roof / ny_roof
    dy_arr = np.array([dy_w] * ny_wall + [dy_c] * ny_chan + [dy_t] * ny_roof, dtype=np.float64)
    ny_tot = len(dy_arr)

    # Solid mask: True where CuCrZr metal exists
    is_solid = np.ones((nx_c, ny_tot), dtype=bool)
    is_solid[:nx_fluid, ny_wall : ny_wall + ny_chan] = False

    node_id = -np.ones((nx_c, ny_tot), dtype=np.int32)
    coords = []
    idx_counter = 0
    for i in range(nx_c):
        for j in range(ny_tot):
            if is_solid[i, j]:
                node_id[i, j] = idx_counter
                coords.append((i, j))
                idx_counter += 1
    N_sol = idx_counter

    T_nodes = np.full(N_sol, 0.5 * (T_cool + 650.0), dtype=np.float64)

    for _ in range(3):
        k_nodes = cu_conductivity(T_nodes)
        A = np.zeros((N_sol, N_sol), dtype=np.float64)
        b = np.zeros(N_sol, dtype=np.float64)

        for n, (i, j) in enumerate(coords):
            dx = dx_arr[i]
            dy = dy_arr[j]
            kn = k_nodes[n]

            # 4 neighbors: (-x, +x, -y, +y)
            # Left (-x)
            if i > 0:
                if is_solid[i - 1, j]:
                    nb = node_id[i - 1, j]
                    R_cond = 0.5 * dx / kn + 0.5 * dx_arr[i - 1] / k_nodes[nb]
                    g = dy / R_cond
                    A[n, n] += g
                    A[n, nb] -= g
                else:
                    # Wetted vertical rib wall facing fluid channel!
                    R_seg = 0.5 * dx / kn + 1.0 / h_cool
                    g = dy / R_seg
                    A[n, n] += g
                    b[n] += g * T_cool

            # Right (+x)
            if i < nx_c - 1 and is_solid[i + 1, j]:
                nb = node_id[i + 1, j]
                R_cond = 0.5 * dx / kn + 0.5 * dx_arr[i + 1] / k_nodes[nb]
                g = dy / R_cond
                A[n, n] += g
                A[n, nb] -= g

            # Bottom (-y)
            if j == 0:
                # Hot-gas inner wall surface at y = 0
                R_seg = 0.5 * dy / kn + 1.0 / h_g
                g = dx / R_seg
                A[n, n] += g
                # Effective hot-gas driving potential including radiation
                T_eff_hg = T_aw + q_rad / h_g
                b[n] += g * T_eff_hg
            else:
                if is_solid[i, j - 1]:
                    nb = node_id[i, j - 1]
                    R_cond = 0.5 * dy / kn + 0.5 * dy_arr[j - 1] / k_nodes[nb]
                    g = dx / R_cond
                    A[n, n] += g
                    A[n, nb] -= g
                else:
                    # Top close-out roof bottom face wetted by coolant
                    R_seg = 0.5 * dy / kn + 1.0 / h_cool
                    g = dx / R_seg
                    A[n, n] += g
                    b[n] += g * T_cool

            # Top (+y)
            if j < ny_tot - 1:
                if is_solid[i, j + 1]:
                    nb = node_id[i, j + 1]
                    R_cond = 0.5 * dy / kn + 0.5 * dy_arr[j + 1] / k_nodes[nb]
                    g = dx / R_cond
                    A[n, n] += g
                    A[n, nb] -= g
                else:
                    # Channel floor top face wetted by coolant
                    R_seg = 0.5 * dy / kn + 1.0 / h_cool
                    g = dx / R_seg
                    A[n, n] += g
                    b[n] += g * T_cool

        T_nodes = np.linalg.solve(A, b)

    # Reconstruct hot-gas surface temperature y = 0 and total heat flux entering half-pitch
    Tw_surf = np.zeros(nx_c)
    q_surf = np.zeros(nx_c)
    for i in range(nx_c):
        n0 = node_id[i, 0]
        kn = cu_conductivity(T_nodes[n0])
        T_cell = T_nodes[n0]
        # Balance: k*(T_s - T_cell)/(0.5*dy_w) = h_g*(T_aw - T_s) + q_rad
        c_cond = kn / (0.5 * dy_w)
        T_s = (c_cond * T_cell + h_g * T_aw + q_rad) / (c_cond + h_g)
        Tw_surf[i] = T_s
        q_surf[i] = h_g * (T_aw - T_s) + q_rad

    Tw_hg_avg = float(np.sum(Tw_surf * dx_arr) / half_pitch)
    Tw_hg_max = float(np.max(Tw_surf))
    q_hg_avg = float(np.sum(q_surf * dx_arr) / half_pitch)

    # Wetted channel floor surface temperature for Taylor property ratio
    Tw_floor = []
    for i in range(nx_fluid):
        nf = node_id[i, ny_wall - 1]
        kn = cu_conductivity(T_nodes[nf])
        c_cond = kn / (0.5 * dy_w)
        T_f = (c_cond * T_nodes[nf] + h_cool * T_cool) / (c_cond + h_cool)
        Tw_floor.append(T_f)
    Tw_cool_avg = float(np.mean(Tw_floor))
    return Tw_hg_avg, Tw_hg_max, Tw_cool_avg, q_hg_avg


def local_geometry(params: dict, st: dict, x_prev: float, r_prev: float, geom: dict) -> dict:
    L = geom["L_total_m"]
    x_t = geom["x_throat_m"]
    R_t = geom["R_throat_m"]
    x = st["x_m"]
    r = st["r_m"]
    drdx = st["drdx"]

    t_wall = float(params.get("t_wall_mm", 0.90)) * 1e-3
    fam = params.get("family", "spiral")
    N0 = int(params["n_channels"])
    N_eff = float(N0)
    split_hit = False

    if fam == "branching":
        x_sn = float(params.get("x_split_noz_m", 0.335))
        x_sc = float(params.get("x_split_ch_m", 0.215))
        if x >= x_sn:
            N_eff = float(round(N0 * float(params.get("branch_noz_mult", 2.0))))
        elif x <= x_sc:
            N_eff = float(round(N0 * float(params.get("branch_ch_mult", 1.5))))
        if (x_prev - x_sn) * (x - x_sn) < 0 or (x_prev - x_sc) * (x - x_sc) < 0:
            split_hit = True

    if fam == "straight":
        beta_deg = 0.0
    else:
        bt = float(params.get("helix_throat_deg", 0.0))
        be = float(params.get("helix_end_deg", 0.0))
        xt = float(params.get("x_twist_m", x_t))
        wt = max(0.025, float(params.get("w_twist_m", 0.075)))
        beta_deg = be + (bt - be) * math.exp(-(((x - xt) / wt) ** 2))
    beta = math.radians(max(0.0, min(65.0, beta_deg)))

    ht = float(params["h_throat_mm"]) * 1e-3
    hc = float(params["h_chamber_mm"]) * 1e-3
    he = float(params["h_exit_mm"]) * 1e-3
    if x <= x_t:
        u = max(0.0, min(1.0, (x - 0.150) / (x_t - 0.150)))
        h_ch = hc + (ht - hc) * (0.5 - 0.5 * math.cos(math.pi * u))
    else:
        u = max(0.0, min(1.0, (x - x_t) / (L - x_t)))
        h_ch = ht + (he - ht) * (0.5 - 0.5 * math.cos(math.pi * u))

    r_base = r + t_wall
    pitch_norm = ((2.0 * math.pi * r_base) / N_eff) * math.cos(beta)
    if "w_rib_constant_mm" in params:
        t_rib = float(params["w_rib_constant_mm"]) * 1e-3
    else:
        t_rib = float(params.get("rib_throat_mm", 0.85)) * (1.0 + float(params.get("rib_flare", 0.35)) * (r / R_t - 1.0)) * 1e-3
    w_ch = max(1.5e-4, pitch_norm - t_rib)

    dm = math.hypot(x - x_prev, r - r_prev)
    ds = dm / max(0.15, math.cos(beta))

    k_hel = (math.sin(beta) ** 2) / (r_base * (1.0 + (drdx * math.cos(beta)) ** 2))
    k_mer = (1.0 / 0.025) * math.exp(-(((x - x_t) / 0.022) ** 2)) * (math.cos(beta) ** 2)
    kappa = math.hypot(k_hel, k_mer)

    return {
        "N_eff": N_eff, "beta": beta, "t_wall": t_wall, "w_ch": w_ch, "h_ch": h_ch,
        "t_rib": t_rib, "pitch_norm": pitch_norm, "dm": dm, "ds": ds,
        "kappa": kappa, "split_hit": split_hit
    }


def evaluate_station_2d(st: dict, g: dict, P_Pa: float, T_K: float, m_branch: float, eps_s: float, fam: str, contour: dict):
    w_ch, h_ch = g["w_ch"], g["h_ch"]
    Dh = 2.0 * w_ch * h_ch / (w_ch + h_ch)
    G = (m_branch / g["N_eff"]) / (w_ch * h_ch)

    fl = methane_state_PT(P_Pa, T_K)
    Re = max(2350.0, G * Dh / fl["mu"])
    f_d = haaland_friction(Re, eps_s / Dh)
    Nu_base = petukhov_kirillov_nu(Re, fl["Pr"], f_d)

    dean_sq = Re * ((0.5 * Dh * g["kappa"]) ** 2)
    phi_c = max(1.0, min(1.42, dean_sq ** 0.05)) if dean_sq > 1.0 else 1.0

    if fam == "lattice":
        nu_fam = 1.52
        f_eff = 2.65 * f_d + 0.11
    elif fam == "branching" and g["split_hit"]:
        nu_fam = 1.14
        f_eff = f_d
    else:
        nu_fam = 1.0
        f_eff = f_d

    Tw_g_est = max(T_K + 90.0, 580.0)
    Tw_c_est = max(T_K + 45.0, 460.0)

    for _ in range(5):
        h_g, q_rad = hot_gas_bartz_and_rad(
            st, contour["geometry"], contour["operating_point"], contour["hot_gas"]["cstar_eff_m_s"], Tw_g_est
        )
        taylor = max(0.38, min(1.15, (T_K / max(0.8 * T_K, Tw_c_est)) ** 0.55))
        h_cool = (max(12.0, Nu_base * phi_c * nu_fam * taylor) * fl["k"]) / Dh

        Tw_avg, Tw_max, Tw_c_floor, q_avg = solve_2d_solid_cross_section(
            0.5 * g["pitch_norm"], 0.5 * w_ch, g["t_wall"], h_ch,
            h_g, st["T_aw_K"], q_rad, h_cool, T_K
        )
        Tw_g_est = 0.7 * Tw_avg + 0.3 * Tw_g_est
        Tw_c_est = 0.7 * Tw_c_floor + 0.3 * Tw_c_est

    return {
        "Tw_avg_K": Tw_avg,
        "Tw_max_K": Tw_max,
        "Tw_c_K": Tw_c_floor,
        "q_W_m2": q_avg,
        "f_eff": f_eff,
        "Dh": Dh,
        "G": G,
        "rho": fl["rho"],
        "vel": G / fl["rho"],
    }


def solve_design_independent(params: dict, contour: dict) -> dict:
    sts = contour["hot_gas"]["stations"]
    nx = len(sts)
    op = contour["operating_point"]
    geom = contour["geometry"]

    T_in = float(params.get("T_in_K", op["search_coolant_T_in_K"]))
    P_in = float(params.get("P_in_bar", op["search_coolant_P_in_bar"])) * 1e5
    m_tot = float(params.get("m_dot_coolant_kg_s", op["m_dot_fuel_coolant_kg_s"]))
    eps_s = float(params.get("roughness_m", contour["wall_alloy"]["lpbf_sand_grain_roughness_m"]))
    fam = params.get("family", "spiral")
    inlet = params.get("inlet_position", "nozzle_exit")
    flow_dir = params.get("flow_direction", "counterflow")

    def march_heun(idxs, m_br, P0, T0):
        P = P0
        T = T0
        h = methane_state_PT(P, T)["h"]
        h_start = h
        Q_sum = 0.0
        out = {}

        for k, idx in enumerate(idxs):
            st = sts[idx]
            prev = sts[idxs[k - 1]] if k > 0 else st
            g = local_geometry(params, st, prev["x_m"], prev["r_m"], geom)
            ev = evaluate_station_2d(st, g, P, T, m_br, eps_s, fam, contour)
            out[idx] = {
                "x_m": st["x_m"],
                "Tw_avg_C": ev["Tw_avg_K"] - 273.15,
                "Tw_ribmax_C": ev["Tw_max_K"] - 273.15,
                "Tc_C": T - 273.15,
                "P_bar": P * 1e-5,
                "vel_m_s": ev["vel"],
            }

            if k < len(idxs) - 1:
                st2 = sts[idxs[k + 1]]
                g2 = local_geometry(params, st2, st["x_m"], st["r_m"], geom)
                area_ring = 2.0 * math.pi * 0.5 * (st["r_m"] + st2["r_m"]) * g2["dm"]

                # Stage 1 predictor
                dQ1 = ev["q_W_m2"] * area_ring
                h_pred = h + dQ1 / m_br
                dp_f1 = ev["f_eff"] * (g2["ds"] / ev["Dh"]) * 0.5 * (ev["G"] ** 2) / ev["rho"]
                dp_m1 = (0.45 * 0.5 * (ev["G"] ** 2) / ev["rho"]) if (fam == "branching" and g2["split_hit"]) else 0.0
                P_pred = max(14.0e5, P - dp_f1 - dp_m1)
                T_pred = methane_T_from_Ph(P_pred, h_pred, T)
                ev2 = evaluate_station_2d(st2, g2, P_pred, T_pred, m_br, eps_s, fam, contour)

                # Stage 2 Heun trapezoid average
                dQ = 0.5 * (ev["q_W_m2"] + ev2["q_W_m2"]) * area_ring
                h_next = h + dQ / m_br
                dp_f2 = ev2["f_eff"] * (g2["ds"] / ev2["Dh"]) * 0.5 * (ev2["G"] ** 2) / ev2["rho"]
                dp_fric = 0.5 * (dp_f1 + dp_f2)
                G_mid = 0.5 * (ev["G"] + ev2["G"])
                dp_acc = max(0.0, (G_mid ** 2) * (1.0 / ev2["rho"] - 1.0 / ev["rho"]))

                P = max(12.0e5, P - dp_fric - dp_m1 - dp_acc)
                T = methane_T_from_Ph(P, h_next, T_pred)
                h = h_next
                Q_sum += dQ

        dh_energy = m_br * (h - h_start)
        ebal_err_pct = abs(Q_sum - dh_energy) / max(1.0, Q_sum) * 100.0
        return out, (P0 - P) * 1e-5, T, ebal_err_pct

    if inlet == "injector_end" or flow_dir == "coflow":
        res, dp_b, T_out, ebal = march_heun(list(range(nx)), m_tot, P_in, T_in)
    elif inlet == "mid_bell_split":
        x_in = float(params.get("x_inlet_m", 0.340))
        i_in = min(nx - 3, max(geom["throat_index"] + 3, min(range(nx), key=lambda i: abs(sts[i]["x_m"] - x_in))))
        sf = float(params.get("split_upstream_frac", 0.84))
        r_up, dp_u, t_u, eb1 = march_heun(list(range(i_in, -1, -1)), m_tot * sf, P_in, T_in)
        r_dn, dp_d, t_d, eb2 = march_heun(list(range(i_in + 1, nx)), m_tot * (1.0 - sf), P_in, T_in)
        res = {**r_up, **r_dn}
        dp_b = max(dp_u, dp_d) + 0.25
        T_out = sf * t_u + (1.0 - sf) * t_d
        ebal = max(eb1, eb2)
    else:
        res, dp_b, T_out, ebal = march_heun(list(range(nx - 1, -1, -1)), m_tot, P_in, T_in)

    ordered = [res[i] for i in range(nx)]
    pk = max(ordered, key=lambda s: s["Tw_avg_C"])
    pk_rib = max(ordered, key=lambda s: s["Tw_ribmax_C"])
    thr = ordered[geom["throat_index"]]
    return {
        "peak_Tw_C": round(pk["Tw_avg_C"], 2),
        "peak_Tw_K": round(pk["Tw_avg_C"] + 273.15, 2),
        "peak_Tw_ribmax_C": round(pk_rib["Tw_ribmax_C"], 2),
        "peak_x_m": pk["x_m"],
        "throat_Tw_C": round(thr["Tw_avg_C"], 2),
        "T_out_C": round(T_out - 273.15, 2),
        "dp_bar": round(dp_b, 3),
        "energy_balance_err_pct": round(ebal, 4),
    }


def main():
    """Solve designs from ../designs.csv with both calculations and print the difference."""
    from solver import load_design, load_shared_data, solve_nozzle_cooling
    ids = sys.argv[1:] or ["PL043", "SP0542", "PL005", "PL077", "PL122"]
    contour, props = load_shared_data()
    for did in ids:
        p = load_design(did)
        r1 = solve_nozzle_cooling(p, contour, props)
        r2 = solve_design_independent(p, contour)
        diff = (r2["peak_Tw_C"] - r1["peak_Tw_C"]) / (r1["peak_Tw_C"] + 273.15) * 100.0
        print(f"{did:8s} ({p['family']:9s}): first {r1['peak_Tw_C']:6.2f} C {r1['dp_bar']:6.3f} bar | second {r2['peak_Tw_C']:6.2f} C {r2['dp_bar']:6.3f} bar | {diff:+.2f}% in kelvin")


if __name__ == "__main__":
    main()
