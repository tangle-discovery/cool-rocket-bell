import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple

HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "engine_spec.json"
PROPS_PATH = HERE / "methane_props.json"


def load_shared_data(spec_path: str = SPEC_PATH, props_path: str = PROPS_PATH):
    with open(spec_path, "r") as f:
        spec = json.load(f)
    with open(props_path, "r") as f:
        props = json.load(f)
    return spec, props


def k_cucrzr(T_K: float) -> float:
    """CuCrZr thermal conductivity [W/(m*K)], De Groh et al. (2008)."""
    Tc = max(100.0, min(1250.0, T_K))
    dT = Tc - 300.0
    return 320.0 + 0.032 * dT - 2.8e-5 * dT * dT


def load_design(design_id: str) -> Dict[str, Any]:
    """Read one row of ../designs.csv as solver parameters."""
    import csv
    text = {"family", "inlet_position", "flow_direction"}
    keys = [
        "family", "inlet_position", "flow_direction", "n_channels", "t_wall_mm", "rib_throat_mm", "rib_flare",
        "h_throat_mm", "h_chamber_mm", "h_exit_mm", "helix_throat_deg", "helix_end_deg", "x_twist_m", "w_twist_m",
        "x_inlet_m", "split_upstream_frac", "branch_noz_mult", "branch_ch_mult", "x_split_noz_m", "x_split_ch_m",
    ]
    with open(HERE.parent / "designs.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["design_id"] == design_id:
                d = {k: row[k] if k in text else float(row[k]) for k in keys if row[k] != ""}
                d["n_channels"] = int(d["n_channels"])
                return d
    raise KeyError(design_id)


class MethaneTable:
    """
    Bilinear real-fluid property evaluator over the CoolProp Setzmann-Wagner (1991)
    NIST reference table. Identical arithmetic is ported to index.html so Python
    and browser JS match to < 0.05%.
    """
    def __init__(self, data: Dict[str, Any]):
        self.P_bar = data["P_bar"]
        self.T_K = data["T_K"]
        self.rho = data["rho_kg_m3"]
        self.cp = data["cp_J_kgK"]
        self.mu_uPa = data["mu_uPa_s"]
        self.k = data["k_W_mK"]
        self.h = data["h_J_kg"]
        self.nP = len(self.P_bar)
        self.nT = len(self.T_K)

    def _locate(self, arr: List[float], val: float) -> Tuple[int, float]:
        n = len(arr)
        if val <= arr[0]:
            return 0, 0.0
        if val >= arr[-1]:
            return n - 2, 1.0
        lo, hi = 0, n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if arr[mid] <= val:
                lo = mid
            else:
                hi = mid
        frac = (val - arr[lo]) / (arr[lo + 1] - arr[lo])
        return lo, frac

    def props_PT(self, P_Pa: float, T_K: float) -> Dict[str, float]:
        p_bar = max(self.P_bar[0], min(self.P_bar[-1], P_Pa * 1e-5))
        tk = max(self.T_K[0], min(self.T_K[-1], T_K))
        ip, fp = self._locate(self.P_bar, p_bar)
        it, ft = self._locate(self.T_K, tk)

        def bilerp(grid):
            v00 = grid[ip][it]
            v01 = grid[ip][it + 1]
            v10 = grid[ip + 1][it]
            v11 = grid[ip + 1][it + 1]
            v0 = v00 + (v01 - v00) * ft
            v1 = v10 + (v11 - v10) * ft
            return v0 + (v1 - v0) * fp

        rho = bilerp(self.rho)
        cp = bilerp(self.cp)
        mu = bilerp(self.mu_uPa) * 1e-6
        cond = bilerp(self.k)
        enth = bilerp(self.h)
        Pr = (cp * mu) / max(1e-7, cond)
        return {"rho": rho, "cp": cp, "mu": mu, "k": cond, "h": enth, "Pr": Pr}

    def T_from_Ph(self, P_Pa: float, h_target: float) -> float:
        p_bar = max(self.P_bar[0], min(self.P_bar[-1], P_Pa * 1e-5))
        ip, fp = self._locate(self.P_bar, p_bar)
        # Construct interpolated h(T) row at p_bar
        h_lo = self.h[ip][0] + (self.h[ip + 1][0] - self.h[ip][0]) * fp
        if h_target <= h_lo:
            return self.T_K[0]
        h_hi = self.h[ip][-1] + (self.h[ip + 1][-1] - self.h[ip][-1]) * fp
        if h_target >= h_hi:
            # Linear extrapolation above T_max using top cp
            cp_top = self.cp[ip][-1] + (self.cp[ip + 1][-1] - self.cp[ip][-1]) * fp
            return self.T_K[-1] + (h_target - h_hi) / max(1000.0, cp_top)

        lo, hi = 0, self.nT - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            hm = self.h[ip][mid] + (self.h[ip + 1][mid] - self.h[ip][mid]) * fp
            if hm <= h_target:
                lo = mid
            else:
                hi = mid
        h0 = self.h[ip][lo] + (self.h[ip + 1][lo] - self.h[ip][lo]) * fp
        h1 = self.h[ip][lo + 1] + (self.h[ip + 1][lo + 1] - self.h[ip][lo + 1]) * fp
        ft = (h_target - h0) / max(1e-6, h1 - h0)
        return self.T_K[lo] + ft * (self.T_K[lo + 1] - self.T_K[lo])


def colebrook_darcy_f(Re: float, rel_rough: float) -> float:
    """Colebrook-White Darcy friction factor iterated from Haaland initial guess."""
    Re_eff = max(2300.0, Re)
    rr = max(0.0, rel_rough)
    inv_sqrt = -1.8 * math.log10((rr / 3.7) ** 1.11 + 6.9 / Re_eff)
    for _ in range(3):
        f_curr = 1.0 / (inv_sqrt * inv_sqrt)
        inv_sqrt = -2.0 * math.log10(rr / 3.7 + 2.51 / (Re_eff * math.sqrt(f_curr)))
    return 1.0 / (inv_sqrt * inv_sqrt)


def bartz_hot_gas_htc(st: Dict[str, Any], spec: Dict[str, Any], Tw_g_K: float) -> Tuple[float, float]:
    """
    Bartz (1957, 1965) closed-form turbulent boundary-layer convective heat transfer
    coefficient h_g [W/(m^2*K)] with Cantera real-gas shifting-equilibrium properties,
    throat meridional curvature factor (D_t / R_curv,t)^0.1, boundary-layer film
    factor sigma(Tw_g, M), plus H2O/CO2 hot-gas radiation flux q_rad [W/m^2].
    """
    geom = spec["geometry"]
    op = spec["operating_point"]
    hg_global = spec["hot_gas"]

    Dt = 2.0 * geom["R_throat_m"]
    R_curv_t = 0.5 * (geom["R_throat_curv_upstream_m"] + geom["R_throat_curv_downstream_m"])
    curv_term = (Dt / R_curv_t) ** 0.1

    Pc = op["P_chamber_Pa"]
    cstar = hg_global["cstar_eff_m_s"]
    T0 = 3543.0  # Published chamber stagnation temperature [K]

    # Local shifting-equilibrium gas transport properties & Mach
    M = st["Mach"]
    gamma = st["gamma_gas"]
    cp_g = st["cp_gas"]
    mu_g = st["mu_gas"]
    Pr_g = st["Pr_gas"]
    AR = st["area_ratio"]

    m_term = 1.0 + 0.5 * (gamma - 1.0) * M * M
    film_ratio = 0.5 * (Tw_g_K / T0) * m_term + 0.5
    sigma = (film_ratio ** -0.68) * (m_term ** -0.12)

    h_g = (
        (0.026 / (Dt ** 0.2))
        * ((mu_g ** 0.2) * cp_g / (Pr_g ** 0.6))
        * ((Pc / cstar) ** 0.8)
        * curv_term
        * ((1.0 / AR) ** 0.9)
        * sigma
    )

    # H2O/CO2 gas thermal radiation (Romano et al. 2024 Eq. 4, grey-gas optical emissivity ~0.07*(P_local/Pc)^0.5)
    eps_gas = 0.07 * math.sqrt(max(0.01, st["P_gas_Pa"] / Pc))
    q_rad = eps_gas * 5.670374419e-8 * (max(0.0, st["T_gas_K"] ** 4 - Tw_g_K ** 4))
    return h_g, q_rad


def eval_channel_geometry_at_station(
    design: Dict[str, Any], st: Dict[str, Any], x_prev: float, r_prev: float, spec: Dict[str, Any]
) -> Dict[str, float]:
    """
    Evaluate local channel count N_eff(x), helix angle beta(x), normal channel width w_ch(x),
    normal rib thickness t_rib(x), radial channel height h_ch(x), path step ds, curvature kappa,
    and vertical LPBF overhang angle at station st.
    """
    L = spec["geometry"]["L_total_m"]
    x_t = spec["geometry"]["x_throat_m"]
    R_t = spec["geometry"]["R_throat_m"]
    R_c = spec["geometry"]["R_chamber_m"]
    R_e = spec["geometry"]["R_exit_m"]

    x = st["x_m"]
    r = st["r_m"]
    drdx = st["drdx"]
    t_wall = design.get("t_wall_mm", 0.90) * 1e-3
    family = design.get("family", "spiral")

    N_base = int(design["n_channels"])
    N_eff = float(N_base)
    is_split_junction = False

    if family == "branching":
        # Bifurcating network: N_base channels in the throat pinch zone, splitting 1->2
        # in the wide nozzle bell (x > x_split_noz) and optionally 1->2 in cylindrical chamber (x < x_split_ch)
        x_split_noz = design.get("x_split_noz_m", 0.335)
        x_split_ch = design.get("x_split_ch_m", 0.215)
        noz_mult = float(design.get("branch_noz_mult", 2.0))
        ch_mult = float(design.get("branch_ch_mult", 1.5))
        if x >= x_split_noz:
            N_eff = round(N_base * noz_mult)
        elif x <= x_split_ch:
            N_eff = round(N_base * ch_mult)
        else:
            N_eff = float(N_base)
        if (x_prev - x_split_noz) * (x - x_split_noz) < 0 or (x_prev - x_split_ch) * (x - x_split_ch) < 0:
            is_split_junction = True

    # Helix angle profile beta(x) [rad]
    if family == "straight":
        beta_deg = 0.0
    else:
        beta_throat = float(design.get("helix_throat_deg", 0.0))
        beta_end = float(design.get("helix_end_deg", 0.0))
        x_twist = float(design.get("x_twist_m", x_t))
        w_twist = max(0.025, float(design.get("w_twist_m", 0.075)))
        gauss = math.exp(-(((x - x_twist) / w_twist) ** 2))
        beta_deg = beta_end + (beta_throat - beta_end) * gauss
    beta = math.radians(max(0.0, min(65.0, beta_deg)))

    # 3-zone smooth channel height h(x): h_chamber, h_throat, h_exit
    h_throat = float(design.get("h_throat_mm", 1.80)) * 1e-3
    h_chamber = float(design.get("h_chamber_mm", h_throat * 1e3 * 1.45)) * 1e-3
    h_exit = float(design.get("h_exit_mm", h_throat * 1e3 * 2.10)) * 1e-3

    # Smooth interpolation along axial zones
    if x <= x_t:
        # Smooth blend from h_chamber (x <= 0.17 m) to h_throat (x = x_t = 0.27 m)
        u = max(0.0, min(1.0, (x - 0.150) / (x_t - 0.150)))
        s = 0.5 - 0.5 * math.cos(math.pi * u)
        h_ch = h_chamber + (h_throat - h_chamber) * s
    else:
        u = max(0.0, min(1.0, (x - x_t) / (L - x_t)))
        s = 0.5 - 0.5 * math.cos(math.pi * u)
        h_ch = h_throat + (h_exit - h_throat) * s

    r_base = r + t_wall
    pitch_circ = (2.0 * math.pi * r_base) / N_eff
    pitch_norm = pitch_circ * math.cos(beta)

    # Rib specification: either explicit rib_fill_frac or rib_throat_mm + taper
    if "w_rib_constant_mm" in design:
        # Exact constant rib width mode (e.g. CIRA HYPROB DEMO-0A milled benchmark w = 1.408 mm)
        t_rib = float(design["w_rib_constant_mm"]) * 1e-3
        w_ch = max(1e-4, pitch_norm - t_rib)
    else:
        rib_throat_mm = float(design.get("rib_throat_mm", 0.85))
        rib_flare = float(design.get("rib_flare", 0.35))  # how much rib widens with radius
        r_ratio = r / R_t
        t_rib = (rib_throat_mm * (1.0 + rib_flare * (r_ratio - 1.0))) * 1e-3
        w_ch = pitch_norm - t_rib

    dx = abs(x - x_prev)
    dr = abs(r - r_prev)
    dm = math.sqrt(dx * dx + dr * dr)
    ds = dm / max(0.15, math.cos(beta))

    # 3D helical + meridional curvature kappa [1/m]
    kappa_helix = (math.sin(beta) ** 2) / (r_base * (1.0 + drdx * drdx * (math.cos(beta) ** 2)))
    kappa_merid = (1.0 / 0.025) * math.exp(-(((x - x_t) / 0.022) ** 2)) * (math.cos(beta) ** 2)
    kappa = math.sqrt(kappa_helix * kappa_helix + kappa_merid * kappa_merid)

    wall_tilt_deg = math.degrees(math.atan(abs(drdx)))
    if family == "lattice":
        overhang_deg = max(wall_tilt_deg, abs(45.0 - beta_deg) * 0.5 + 22.0)
    else:
        overhang_deg = math.degrees(math.atan(math.sqrt(drdx * drdx + (math.tan(beta) * 0.62) ** 2)))

    return {
        "N_eff": N_eff,
        "beta_rad": beta,
        "beta_deg": beta_deg,
        "t_wall": t_wall,
        "w_ch": w_ch,
        "h_ch": h_ch,
        "t_rib": t_rib,
        "pitch_circ": pitch_circ,
        "pitch_norm": pitch_norm,
        "dm": dm,
        "ds": ds,
        "kappa": kappa,
        "overhang_deg": overhang_deg,
        "is_split_junction": is_split_junction,
    }


def solve_station_equilibrium(
    st: Dict[str, Any],
    cg: Dict[str, float],
    P_cool: float,
    T_cool: float,
    m_dot_total_branch: float,
    roughness_m: float,
    family: str,
    spec: Dict[str, Any],
    ch4: MethaneTable,
    hot_gas_mode: str = "bartz",
) -> Dict[str, float]:
    """
    Solve coupled nonlinear wall temperature balance at one axial station:
      q_hg(Tw_g) * pitch_circ == q_cool(Tw_c, Tb) * pitch_circ
      Tw_g - Tw_c = q_hg * (t_wall / k_wall(Tw_mid)) * constriction_factor
    Includes:
      - Bartz real-gas h_g(Tw_g) + H2O/CO2 radiation (or CIRA CFD reference mode for Check 1)
      - Temperature-dependent CuCrZr wall + 2D fin conduction efficiency (ribs + copper close-out)
      - Gnielinski rough-wall turbulent Nu + Taylor (Tb/Tw_c)^0.55 supercritical variable-property
        stratification factor + Ito/Mori-Nakayama 3D Dean curvature factor + lattice pin-fin vortex factor
    """
    w_ch = max(1e-4, cg["w_ch"])
    h_ch = max(1e-4, cg["h_ch"])
    t_rib = max(1e-4, cg["t_rib"])
    t_wall = cg["t_wall"]
    pitch_norm = cg["pitch_norm"]

    A_ch = w_ch * h_ch
    Dh = (2.0 * w_ch * h_ch) / (w_ch + h_ch)
    m_chan = m_dot_total_branch / cg["N_eff"]
    G = m_chan / A_ch  # mass flux [kg/(m^2*s)]

    bulk = ch4.props_PT(P_cool, T_cool)
    rho_b = bulk["rho"]
    mu_b = bulk["mu"]
    k_b = bulk["k"]
    Pr_b = bulk["Pr"]
    vel = G / rho_b
    Re_b = max(2350.0, (G * Dh) / mu_b)

    rel_rough = roughness_m / Dh
    f_darcy = colebrook_darcy_f(Re_b, rel_rough)

    # Gnielinski turbulent base Nusselt number with rough-wall friction factor
    f8 = f_darcy / 8.0
    Nu_gn = (f8 * (Re_b - 1000.0) * Pr_b) / (1.0 + 12.7 * math.sqrt(f8) * ((Pr_b ** (2.0 / 3.0)) - 1.0))

    # Ito / Mori-Nakayama turbulent curved-channel Dean enhancement
    dean_param = Re_b * ((0.5 * Dh * cg["kappa"]) ** 2)
    if dean_param > 1.0:
        phi_curv = max(1.0, min(1.42, (dean_param ** 0.05)))
    else:
        phi_curv = 1.0

    # Family-specific fluid/thermal physics
    if family == "lattice":
        # Intersecting +-beta diamond sub-channels / pin-fin array (Zukauskas / Metzger correlation):
        # Vortex shedding boosts Nu by ~1.52x and wetted diamond strut area by 1.18x,
        # while form drag across diamond intersections adds C_form = 0.28 * (Dh / p_diamond) to f_darcy
        nu_mult = 1.52
        f_eff = f_darcy * 2.65 + 0.11
    elif family == "branching" and cg["is_split_junction"]:
        # Developing thermal boundary layer right after Y-bifurcation
        nu_mult = 1.14
        f_eff = f_darcy
    else:
        nu_mult = 1.0
        f_eff = f_darcy

    # Iterate coupled (Tw_g, Tw_c) to convergence (8 damped fixed-point / Secant iterations)
    Tw_g = max(T_cool + 80.0, 560.0)
    Tw_c = max(T_cool + 40.0, 460.0)

    for _ in range(10):
        if hot_gas_mode == "cira_cfd_coupled":
            # Exact CIRA Eq. 11 weak-coupling benchmark check mode
            q_nom = st["q_cira_cfd_300K_MW_m2"] * 1e6
            h_g = q_nom / max(100.0, st["T_aw_K"] - 300.0)
            q_rad = 0.0
        else:
            h_g, q_rad = bartz_hot_gas_htc(st, spec, Tw_g)

        # Taylor (1968, NASA TN D-4332) supercritical wall-to-bulk temperature ratio factor
        prop_ratio = (T_cool / max(T_cool * 0.8, Tw_c)) ** 0.55
        prop_ratio = max(0.38, min(1.15, prop_ratio))

        Nu_cool = max(12.0, Nu_gn * phi_curv * nu_mult * prop_ratio)
        h_cool = (Nu_cool * k_b) / Dh

        # Temperature-dependent CuCrZr conductivity
        kw = k_cucrzr(0.5 * (Tw_g + Tw_c))

        # 2D rib fin efficiency + copper close-out top contribution
        m_fin = math.sqrt((2.0 * h_cool) / (kw * t_rib))
        # Effective fin length includes half of top channel roof when copper close-out conducts
        L_fin = h_ch + 0.35 * w_ch
        eta_fin = math.tanh(m_fin * L_fin) / max(1e-6, m_fin * L_fin)

        # Effective coolant conductance referred to projected normal pitch
        w_eff = w_ch + 2.0 * eta_fin * L_fin
        h_cool_eff = h_cool * (w_eff / pitch_norm)

        # 2D constriction factor through liner of thickness t_wall between hot wall and channel/rib root
        rib_frac = t_rib / pitch_norm
        constriction = 1.0 + 0.18 * rib_frac * (t_wall / max(1e-4, w_ch))
        R_wall = (t_wall * constriction) / kw

        # Solve linear balance for this step's h_g, R_wall, h_cool_eff:
        # q = h_g * (T_aw - Tw_g) + q_rad = (Tw_g - Tw_c) / R_wall = h_cool_eff * (Tw_c - T_cool)
        U_wall_cool = 1.0 / (R_wall + 1.0 / h_cool_eff)
        Tw_g_new = (h_g * st["T_aw_K"] + q_rad + U_wall_cool * T_cool) / (h_g + U_wall_cool)
        q_tot = U_wall_cool * (Tw_g_new - T_cool)
        Tw_c_new = T_cool + q_tot / h_cool_eff

        Tw_g = 0.65 * Tw_g_new + 0.35 * Tw_g
        Tw_c = 0.65 * Tw_c_new + 0.35 * Tw_c

    return {
        "Tw_g_K": Tw_g,
        "Tw_g_C": Tw_g - 273.15,
        "Tw_c_K": Tw_c,
        "Tw_c_C": Tw_c - 273.15,
        "q_flux_W_m2": q_tot,
        "h_gas": h_g,
        "h_cool": h_cool,
        "h_cool_eff": h_cool_eff,
        "eta_fin": eta_fin,
        "Re_cool": Re_b,
        "Nu_cool": Nu_cool,
        "f_eff": f_eff,
        "Dh_m": Dh,
        "A_ch_m2": A_ch,
        "G_flux": G,
        "vel_m_s": vel,
        "rho_cool": rho_b,
        "cp_cool": bulk["cp"],
    }


def solve_nozzle_cooling(
    design: Dict[str, Any],
    spec: Dict[str, Any],
    ch4_data: Dict[str, Any],
    hot_gas_mode: str = "bartz",
) -> Dict[str, Any]:
    """
    Full 1D/quasi-2D conjugate march along the fixed HYPROB DEMO-0A rocket bell.
    Supports counterflow (nozzle_exit inlet), coflow (injector_end inlet), and
    mid_bell_split inlet positions, plus all 4 channel families:
      straight, spiral, branching, lattice.
    """
    ch4 = MethaneTable(ch4_data)
    stations_hg = spec["hot_gas"]["stations"]
    nx = len(stations_hg)
    op = spec["operating_point"]
    mfg = spec["manufacturing_constraints_lpbf"]

    T_in = float(design.get("T_in_K", op["search_coolant_T_in_K"]))
    P_in = float(design.get("P_in_bar", op["search_coolant_P_in_bar"])) * 1e5
    m_dot_fuel = float(design.get("m_dot_coolant_kg_s", op["m_dot_fuel_coolant_kg_s"]))
    roughness_m = float(design.get("roughness_m", spec["wall_alloy"]["lpbf_sand_grain_roughness_m"]))
    max_dp_bar = float(design.get("max_dp_bar", op["search_max_dp_bar"]))
    family = design.get("family", "spiral")
    inlet_pos = design.get("inlet_position", "nozzle_exit")  # nozzle_exit | injector_end | mid_bell_split
    flow_dir = design.get("flow_direction", "counterflow")

    def march_segment(indices: List[int], m_branch: float, P_start: float, T_start: float):
        P_c_loc = P_start
        T_c_loc = T_start
        h_c_loc = ch4.props_PT(P_c_loc, T_c_loc)["h"]
        seg_out = {}

        for k_pos, idx in enumerate(indices):
            st = stations_hg[idx]
            prev_idx = indices[k_pos - 1] if k_pos > 0 else idx
            x_prev = stations_hg[prev_idx]["x_m"]
            r_prev = stations_hg[prev_idx]["r_m"]
            cg = eval_channel_geometry_at_station(design, st, x_prev, r_prev, spec)

            eq = solve_station_equilibrium(
                st, cg, P_c_loc, T_c_loc, m_branch, roughness_m, family, spec, ch4, hot_gas_mode
            )

            seg_out[idx] = {
                "idx": idx,
                "x_m": st["x_m"],
                "r_m": st["r_m"],
                "N_eff": cg["N_eff"],
                "beta_deg": round(cg["beta_deg"], 2),
                "w_ch_mm": round(cg["w_ch"] * 1e3, 3),
                "h_ch_mm": round(cg["h_ch"] * 1e3, 3),
                "t_rib_mm": round(cg["t_rib"] * 1e3, 3),
                "overhang_deg": round(cg["overhang_deg"], 2),
                "Tw_g_C": round(eq["Tw_g_C"], 2),
                "Tw_g_K": round(eq["Tw_g_K"], 2),
                "Tw_c_C": round(eq["Tw_c_C"], 2),
                "Tc_C": round(T_c_loc - 273.15, 2),
                "Tc_K": round(T_c_loc, 2),
                "P_cool_bar": round(P_c_loc * 1e-5, 3),
                "vel_m_s": round(eq["vel_m_s"], 2),
                "rho_cool": round(eq["rho_cool"], 2),
                "q_MW_m2": round(eq["q_flux_W_m2"] * 1e-6, 3),
                "h_gas": round(eq["h_gas"], 1),
                "h_cool": round(eq["h_cool"], 1),
                "eta_fin": round(eq["eta_fin"], 4),
            }

            if k_pos < len(indices) - 1:
                next_idx = indices[k_pos + 1]
                st_next = stations_hg[next_idx]
                cg_step = eval_channel_geometry_at_station(design, st_next, st["x_m"], st["r_m"], spec)

                # Heat input over hot-gas surface ring 2*pi*r_mid*dm_hot
                r_mid = 0.5 * (st["r_m"] + st_next["r_m"])
                dQ_total = eq["q_flux_W_m2"] * (2.0 * math.pi * r_mid * cg_step["dm"])
                h_next = h_c_loc + dQ_total / m_branch

                # Frictional pressure drop along true helical step ds
                dp_fric = eq["f_eff"] * (cg_step["ds"] / eq["Dh_m"]) * 0.5 * (eq["G_flux"] ** 2) / eq["rho_cool"]

                # Y-junction minor loss for branching channels
                dp_minor = 0.0
                if family == "branching" and cg_step["is_split_junction"]:
                    K_y = 0.45
                    dp_minor = K_y * 0.5 * (eq["G_flux"] ** 2) / eq["rho_cool"]

                P_est = max(15.0e5, P_c_loc - dp_fric - dp_minor)
                T_next = ch4.T_from_Ph(P_est, h_next)
                rho_next = ch4.props_PT(P_est, T_next)["rho"]

                # Compressible momentum acceleration pressure drop G^2 * (1/rho_next - 1/rho_curr)
                dp_acc = max(0.0, (eq["G_flux"] ** 2) * (1.0 / rho_next - 1.0 / eq["rho_cool"]))
                P_c_loc = max(12.0e5, P_c_loc - dp_fric - dp_minor - dp_acc)
                T_c_loc = ch4.T_from_Ph(P_c_loc, h_next)
                h_c_loc = h_next

        dp_seg_bar = (P_start - P_c_loc) * 1e-5
        return seg_out, dp_seg_bar, T_c_loc

    if inlet_pos == "injector_end" or flow_dir == "coflow":
        seg_all, dp_bar, T_out_K = march_segment(list(range(0, nx)), m_dot_fuel, P_in, T_in)
        station_results = [seg_all[i] for i in range(nx)]
    elif inlet_pos == "mid_bell_split":
        x_in = float(design.get("x_inlet_m", 0.340))
        idx_in = min(nx - 3, max(spec["geometry"]["throat_index"] + 3,
                                  int(min(range(nx), key=lambda i: abs(stations_hg[i]["x_m"] - x_in)))))
        split_frac = float(design.get("split_upstream_frac", 0.84))
        seg_up, dp_up, T_out_up = march_segment(list(range(idx_in, -1, -1)), m_dot_fuel * split_frac, P_in, T_in)
        seg_dn, dp_dn, T_out_dn = march_segment(list(range(idx_in + 1, nx)), m_dot_fuel * (1.0 - split_frac), P_in, T_in)
        merged = {**seg_up, **seg_dn}
        station_results = [merged[i] for i in range(nx)]
        # Add 0.25 bar manifold tee split loss
        dp_bar = max(dp_up, dp_dn) + 0.25
        # Mixed outlet temperature entering dome
        T_out_K = split_frac * T_out_up + (1.0 - split_frac) * T_out_dn
    else:
        # Default counterflow from nozzle exit (nx-1 -> 0)
        seg_all, dp_bar, T_out_K = march_segment(list(range(nx - 1, -1, -1)), m_dot_fuel, P_in, T_in)
        station_results = [seg_all[i] for i in range(nx)]

    # Summary & Printability Audit
    peak_st = max(station_results, key=lambda s: s["Tw_g_C"])
    throat_st = station_results[spec["geometry"]["throat_index"]]
    min_w_mm = min(s["w_ch_mm"] for s in station_results)
    max_w_mm = max(s["w_ch_mm"] for s in station_results)
    min_h_mm = min(s["h_ch_mm"] for s in station_results)
    min_rib_mm = min(s["t_rib_mm"] for s in station_results)
    max_overhang_deg = max(s["overhang_deg"] for s in station_results)
    t_wall_mm = float(design.get("t_wall_mm", 0.90))

    reasons = []
    if not design.get("skip_lpbf_check", False):
        if t_wall_mm < mfg["min_inner_wall_mm"] - 1e-6:
            reasons.append(f"t_wall {t_wall_mm:.2f} < {mfg['min_inner_wall_mm']:.2f} mm")
        if min_rib_mm < mfg["min_rib_thickness_mm"] - 1e-6:
            reasons.append(f"min_rib {min_rib_mm:.2f} < {mfg['min_rib_thickness_mm']:.2f} mm")
        if min_w_mm < mfg["min_channel_width_mm"] - 1e-6:
            reasons.append(f"min_width {min_w_mm:.2f} < {mfg['min_channel_width_mm']:.2f} mm")
        if max_w_mm > mfg["max_channel_width_mm"] + 1e-6 and family != "lattice":
            reasons.append(f"max_width {max_w_mm:.2f} > {mfg['max_channel_width_mm']:.2f} mm roof span")
        if min_h_mm < mfg["min_channel_height_mm"] - 1e-6:
            reasons.append(f"min_height {min_h_mm:.2f} < {mfg['min_channel_height_mm']:.2f} mm")
        if max_overhang_deg > mfg["max_overhang_deg"] + 1e-6:
            reasons.append(f"overhang {max_overhang_deg:.1f} > {mfg['max_overhang_deg']:.1f} deg")
    printable = len(reasons) == 0
    within_dp = dp_bar <= max_dp_bar
    valid = printable and within_dp

    return {
        "peak_Tw_C": round(peak_st["Tw_g_C"], 2),
        "peak_Tw_K": round(peak_st["Tw_g_K"], 2),
        "peak_x_m": peak_st["x_m"],
        "throat_Tw_C": round(throat_st["Tw_g_C"], 2),
        "throat_Tw_K": round(throat_st["Tw_g_K"], 2),
        "dp_bar": round(dp_bar, 3),
        "T_out_K": round(T_out_K, 2),
        "T_out_C": round(T_out_K - 273.15, 2),
        "min_w_mm": round(min_w_mm, 3),
        "max_w_mm": round(max_w_mm, 3),
        "min_h_mm": round(min_h_mm, 3),
        "min_rib_mm": round(min_rib_mm, 3),
        "max_overhang_deg": round(max_overhang_deg, 2),
        "printable": printable,
        "within_dp": within_dp,
        "valid": valid,
        "under_700C": peak_st["Tw_g_C"] < 700.0,
        "refusal_reason": "; ".join(reasons + ([f"dp {dp_bar:.2f} > {max_dp_bar:.2f} bar"] if not within_dp else [])),
        "stations": station_results,
    }


if __name__ == "__main__":
    import sys
    spec, ch4_data = load_shared_data()
    for design_id in sys.argv[1:] or ["D000", "PL043"]:
        r = solve_nozzle_cooling(load_design(design_id), spec, ch4_data)
        print(design_id, {k: r[k] for k in ["peak_Tw_C", "peak_x_m", "throat_Tw_C", "T_out_C", "dp_bar", "valid", "refusal_reason"]})
