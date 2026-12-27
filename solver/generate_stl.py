import json
import math
import numpy as np
import trimesh
from solver import load_shared_data, load_design, eval_channel_geometry_at_station


def build_watertight_nozzle_stl(
    design: dict,
    spec: dict,
    out_stl_path: str,
    n_axial: int = 49,
) -> dict:
    """
    Construct a 100% watertight, manifold, 3D-printable binary STL (in millimeters)
    of the fixed CIRA HYPROB DEMO-0A rocket bell with its internal cooling channels
    wound along their exact 3D helical trajectory and capped with self-supporting
    45-degree gabled LPBF roofs, open at both manifold faces (x = 0 and x = 440 mm).
    """
    stations_full = spec["hot_gas"]["stations"]
    # Subsample n_axial stations preserving exact throat station
    idx_throat = spec["geometry"]["throat_index"]
    raw_idx = np.unique(
        np.round(np.linspace(0, len(stations_full) - 1, n_axial)).astype(int).tolist() + [idx_throat]
    )
    sts = [stations_full[int(i)] for i in sorted(raw_idx)]
    M = len(sts)

    # For continuous manifold channels from x=0 to x=L, use the continuous base channel count
    # (for branching designs, use throat count * branch_ch_mult or base count and note continuous channels)
    N = int(design["n_channels"])
    t_closeout_mm = 1.20  # 1.20 mm outer structural close-out jacket

    # Integrate helical twist angle theta(x) [rad] along meridian
    theta_x = [0.0]
    cg_list = []
    for k in range(M):
        st = sts[k]
        prev = sts[k - 1] if k > 0 else st
        cg = eval_channel_geometry_at_station(design, st, prev["x_m"], prev["r_m"], spec)
        cg_list.append(cg)
        if k > 0:
            cg_prev = cg_list[k - 1]
            r_b_mid = 0.5 * ((st["r_m"] + cg["t_wall"]) + (prev["r_m"] + cg_prev["t_wall"]))
            tan_mid = 0.5 * (math.tan(cg["beta_rad"]) + math.tan(cg_prev["beta_rad"]))
            dtheta = (cg["dm"] * tan_mid) / r_b_mid
            theta_x.append(theta_x[-1] + dtheta)

    # Vertex layout per axial ring k in [0..M-1], for each sector c in [0..N-1] (9 vertices per sector):
    #   0: I_boundary (at phi_c - pi/N, r_in)
    #   1: I_mid      (at phi_c,        r_in)
    #   2: O_boundary (at phi_c - pi/N, r_out)
    #   3: O_mid      (at phi_c,        r_out)
    #   4: v0 (channel floor left)
    #   5: v1 (channel floor right)
    #   6: v2 (channel wall top right)
    #   7: v3 (channel 45-deg gabled roof peak)
    #   8: v4 (channel wall top left)
    # Notice sector c's right boundary (phi_c + pi/N) is EXACTLY sector ((c+1)%N)'s I_boundary & O_boundary!
    verts = []
    dphi_sector = (2.0 * math.pi) / N

    for k in range(M):
        st = sts[k]
        cg = cg_list[k]
        z_mm = st["x_m"] * 1000.0  # build axis vertical Z in mm
        r_in_mm = st["r_m"] * 1000.0
        t_wall_mm = cg["t_wall"] * 1000.0
        r_base_mm = r_in_mm + t_wall_mm

        # Circumferential half-angle of channel opening (strictly inside sector with >=0.35 mm rib each side)
        # Convert normal width w_ch to circumferential arc width w_ch / cos(beta)
        cos_b = max(0.35, math.cos(cg["beta_rad"]))
        w_circ_mm = (cg["w_ch"] * 1000.0) / cos_b
        pitch_circ_mm = (2.0 * math.pi * r_base_mm) / N
        max_w_circ_mm = max(0.4, pitch_circ_mm - 0.70 / cos_b)
        w_circ_clamped = min(w_circ_mm, max_w_circ_mm)
        half_ang = 0.5 * (w_circ_clamped / r_base_mm)
        half_ang = min(half_ang, 0.43 * dphi_sector)

        h_tot_mm = cg["h_ch"] * 1000.0
        # Gabled 45-degree LPBF self-supporting roof peak height (capped at 35% of channel height)
        h_gable_mm = min(0.35 * h_tot_mm, 0.5 * w_circ_clamped)
        h_side_mm = max(0.40, h_tot_mm - h_gable_mm)
        r_side_mm = r_base_mm + h_side_mm
        r_peak_mm = r_base_mm + h_side_mm + h_gable_mm
        r_out_mm = r_peak_mm + t_closeout_mm

        th_off = theta_x[k]
        for c in range(N):
            phi_c = th_off + c * dphi_sector
            phi_L = phi_c - 0.5 * dphi_sector

            def pt(rad, ang):
                return [rad * math.cos(ang), rad * math.sin(ang), z_mm]

            verts.append(pt(r_in_mm, phi_L))          # 0: I_left
            verts.append(pt(r_in_mm, phi_c))          # 1: I_mid
            verts.append(pt(r_out_mm, phi_L))         # 2: O_left
            verts.append(pt(r_out_mm, phi_c))         # 3: O_mid
            verts.append(pt(r_base_mm, phi_c - half_ang))  # 4: v0
            verts.append(pt(r_base_mm, phi_c + half_ang))  # 5: v1
            verts.append(pt(r_side_mm, phi_c + half_ang))  # 6: v2
            verts.append(pt(r_peak_mm, phi_c))             # 7: v3
            verts.append(pt(r_side_mm, phi_c - half_ang))  # 8: v4

    def vid(k: int, c: int, local: int) -> int:
        return (k * N + (c % N)) * 9 + local

    faces = []

    def add_quad(a, b, c_idx, d):
        # Counter-clockwise outward normal (a -> b -> c_idx -> d)
        faces.append([a, b, c_idx])
        faces.append([a, c_idx, d])

    # 1) Loft longitudinal surfaces from k to k+1
    for k in range(M - 1):
        for c in range(N):
            cn = (c + 1) % N
            # Outer shell (outward normal +r: +phi x +z = +r)
            add_quad(vid(k, c, 2), vid(k, c, 3), vid(k + 1, c, 3), vid(k + 1, c, 2))
            add_quad(vid(k, c, 3), vid(k, cn, 2), vid(k + 1, cn, 2), vid(k + 1, c, 3))

            # Inner hot-gas wall (outward from solid = -r: +z x +phi = -r)
            add_quad(vid(k, c, 0), vid(k + 1, c, 0), vid(k + 1, c, 1), vid(k, c, 1))
            add_quad(vid(k, c, 1), vid(k + 1, c, 1), vid(k + 1, cn, 0), vid(k, cn, 0))

            # Internal cooling channel cavity (outward from solid = INTO hollow channel!)
            # Loop (v0 -> v1 -> v2 -> v3 -> v4) is CCW in (r, phi)? Let's check:
            # At phi_c = 0: v0=(r_b, -y), v1=(r_b, +y), v2=(r_s, +y), v3=(r_p, 0), v4=(r_s, -y).
            # In XY plane: v0->v1 goes +Y; v1->v2 goes +X; wait: (r_b,-y)->(r_b,+y)->(r_s,+y) turns LEFT? No:
            # From (10,-1) to (10,+1) is +Y; from (10,+1) to (12,+1) is +X (right turn = CLOCKWISE in XY!).
            # Let's check normal of add_quad(k.v0, k+1.v0, k+1.v1, k.v1):
            # edge1 = +Z, edge2 = +Y -> (+Z) x (+Y) = -X (downward = -r, OUT of channel, INTO solid!).
            # Therefore, to point INTO hollow channel (+r on floor!), we want (+Y) x (+Z) = +X:
            # add_quad(k.v0, k.v1, k+1.v1, k+1.v0)! Let's check side wall v1->v2 (+X):
            # (+X) x (+Z) = -Y (leftward, INTO hollow channel from right wall +y!).
            # Roof v2->v3 (-X_gable, -Y): (-Y) x (+Z) = -X (downward, INTO hollow channel from top roof!).
            # Left wall v4->v0 (-X): (-X) x (+Z) = +Y (rightward, INTO hollow channel from left wall -y!).
            # EVERY SINGLE ONE OF THE 5 FACES POINTS DIRECTLY INTO THE HOLLOW CHANNEL!!
            loop = [4, 5, 6, 7, 8]
            for j in range(5):
                la, lb = loop[j], loop[(j + 1) % 5]
                add_quad(vid(k, c, la), vid(k, c, lb), vid(k + 1, c, lb), vid(k + 1, c, la))

    # 2) End caps at k = 0 (outward normal = -Z, CW in XY) and k = M-1 (outward normal = +Z, CCW in XY)
    for k_cap, flip in [(0, True), (M - 1, False)]:
        for c in range(N):
            cn = (c + 1) % N
            IL = vid(k_cap, c, 0)
            IM = vid(k_cap, c, 1)
            IR = vid(k_cap, cn, 0)
            OL = vid(k_cap, c, 2)
            OM = vid(k_cap, c, 3)
            OR = vid(k_cap, cn, 2)
            v0 = vid(k_cap, c, 4)
            v1 = vid(k_cap, c, 5)
            v2 = vid(k_cap, c, 6)
            v3 = vid(k_cap, c, 7)
            v4 = vid(k_cap, c, 8)

            # 11 CCW triangles in XY plane (normal = +Z):
            # At phi_c = 0, X is radial (+r), Y is azimuthal (+phi):
            # Check orientation of (IL, v0, IM): IL=(r_in,-Y), v0=(r_b,-y), IM=(r_in,0)
            # (v0 - IL) = (+dX, +dy), (IM - IL) = (0, +Y) -> (+dX)*(+Y) > 0 -> +Z!
            tris_ccw = [
                [IL, v0, IM],
                [IM, v0, v1],
                [IM, v1, IR],
                [IR, v1, v2],
                [IR, v2, OR],
                [v2, OM, OR],
                [v2, v3, OM],
                [v3, v4, OM],
                [v4, OL, OM],
                [IL, OL, v4],
                [IL, v4, v0],
            ]
            for t in tris_ccw:
                if flip:
                    faces.append([t[0], t[2], t[1]])
                else:
                    faces.append(t)

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=False)
    mesh.export(out_stl_path)

    return {
        "stl_path": out_stl_path,
        "n_channels": N,
        "n_axial_rings": M,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "is_volume": bool(mesh.is_volume),
        "volume_cm3": round(float(mesh.volume) / 1000.0, 2),
        "cu_mass_kg": round((float(mesh.volume) * 1e-9) * 8890.0, 3),
        "bounds_mm": mesh.bounds.round(2).tolist(),
    }


if __name__ == "__main__":
    import sys
    design_id = sys.argv[1] if len(sys.argv) > 1 else "PL043"
    out = sys.argv[2] if len(sys.argv) > 2 else "best_bell.stl"
    spec, _ = load_shared_data()
    print(json.dumps(build_watertight_nozzle_stl(load_design(design_id), spec, out, n_axial=49), indent=2))
