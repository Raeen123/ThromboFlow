import io
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import streamlit as st
from pathlib import Path

MMHG = 133.322
BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "ThromboFlow.png"

st.set_page_config(
    page_title="ThromboFlow",
    page_icon=str(LOGO_PATH),
    layout="wide",
)

st.markdown("""<style>
/* Main content spacing */
.st-emotion-cache-lhe5w4 {
    width: 100%;
    padding: 2rem 1rem 10rem;
    max-width: initial;
    min-width: auto;
}

/* Keep section navigation visible at the top */
.stTabs [data-baseweb="tab-list"] {
    position: sticky;
    top: 0;
    z-index: 999;
    background: var(--background-color);
    padding-top: 0.35rem;
}

/* Result cards */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:14px}
.card{border-left:4px solid #e11d48;border-radius:6px;padding:12px 16px;min-height:92px}
.card span{display:block;font-size:14px}
.card small{font-size:14px;color:#fbbf24;margin-left:6px}
.card b{display:block;font-size:22px;margin-top:8px}
</style>""", unsafe_allow_html=True)

# Vessel diameters (mm). Sources are listed in the documentation tab.
VESSELS = {
    "ICA (distal)": 3.6, "M1 (mean)": 3.1, "M1 distal, occlusion site": 2.17,
    "M2 (mean)": 2.4, "M2 proximal, occlusion site": 1.67,
    "M2 distal, occlusion site": 1.50, "M3": 1.24, "P1 (PCA)": 1.88,
    "Basilar (assumed)": 3.0,
}
# (ID, OD) in mm. Nominal/approximate: verify against the manufacturer's IFU.
IC = {".035 in class": (0.89, 1.27), ".041 in class": (1.04, 1.45),
      ".055 in class": (1.40, 1.72), ".068 in class": (1.73, 2.11),
      ".072 in class": (1.83, 2.16)}
MC = {".017 in class": (0.43, 0.70), ".021 in class": (0.53, 0.80),
      ".027 in class": (0.69, 0.95)}

WIRE = {".010 in": 0.25, ".014 in": 0.36, ".016 in": 0.41, ".018 in": 0.46}
CUSTOM = "Custom"
DEFAULTS = dict(vessel_preset="M2 (mean)", vessel=2.4,
                ic_preset=".055 in class", ic_id=1.40, ic_od=1.72,
                mc_preset=".021 in class", mc_id=0.53, mc_od=0.80,
                wire_preset=".014 in", wire_od=0.36)
for key, val in DEFAULTS.items():
    # re-assigning keeps the value while a device is disabled (its widgets are hidden)
    st.session_state[key] = st.session_state.get(key, val)

PRESETS = {"vessel_preset": (VESSELS, ["vessel"]), "ic_preset": (IC, ["ic_id", "ic_od"]),
           "mc_preset": (MC, ["mc_id", "mc_od"]), "wire_preset": (WIRE, ["wire_od"])}


def apply_preset(preset):
    table, keys = PRESETS[preset]
    choice = st.session_state[preset]
    if choice != CUSTOM:
        values = table[choice] if len(keys) > 1 else (table[choice],)
        for k, v in zip(keys, values):
            st.session_state[k] = v


def to_custom(preset):
    st.session_state[preset] = CUSTOM


def preset_box(label, preset):
    st.selectbox(label, list(PRESETS[preset][0]) + [CUSTOM], key=preset,
                 on_change=apply_preset, args=(preset,))


def dim(label, lo, hi, key, preset):
    return st.number_input(label, lo, hi, step=0.01, key=key, on_change=to_custom, args=(preset,))


@st.cache_data(show_spinner=False)
def solve(c):
    R = c["vessel"] / 2
    nz, nr = 260, 120
    z, r = np.linspace(0, c["length"], nz), np.linspace(0, R, nr)
    dz, dr = z[1] - z[0], r[1] - r[0]
    Z, RR = np.meshgrid(z, r, indexing="ij")
    ct = np.zeros((nz, nr), int)  # 0 free, 1 solid, 2 fixed pressure
    fixed = np.zeros((nz, nr))
    kappa = np.where((Z >= c["face"]) & (RR <= 0.94 * R), c["perm"], 1.0)

    ic_i, ic_o = c["ic_id"] / 2, c["ic_od"] / 2
    mc_i, mc_o = c["mc_id"] / 2, c["mc_od"] / 2
    rw = c["wire_od"] / 2 if c["wire_on"] else 0.0
    core = mc_o if c["mc_on"] else rw  # what occupies the middle of the IC
    outer = ic_o if c["ic_on"] else core

    def suction(mask, p):
        ct[mask], fixed[mask] = 2, p

    if c["ic_on"] and c["ic_suction"]:
        suction((Z <= c["ic_tip"]) & (RR > core) & (RR < ic_i), c["p_ic"])
    if c["mc_on"] and c["mc_suction"]:
        suction((Z <= c["mc_tip"]) & (RR > rw) & (RR < mc_i), c["p_mc"])
    suction((Z == z[0]) & (RR > outer), c["p_sys"])
    suction(Z == z[-1], c["p_dist"])

    if c["ic_on"]:
        ct[(Z <= c["ic_tip"]) & (RR >= ic_i) & (RR <= ic_o)] = 1
    if c["mc_on"]:
        ct[(Z <= c["mc_tip"]) & (RR >= mc_i) & (RR <= mc_o)] = 1
    if c["wire_on"]:
        ct[(Z <= c["wire_tip"]) & (RR <= rw)] = 1

    idx = np.arange(nz * nr).reshape(nz, nr)
    flat, kap = ct.ravel(), kappa.ravel()
    diag = np.zeros(nz * nr)
    rows, cols, vals = [], [], []

    def link(a, b, geom):
        a, b = a.ravel(), b.ravel()
        geom = np.broadcast_to(geom, a.shape)
        m = (flat[a] == 0) & (flat[b] != 1)
        w = geom[m] * 2 * kap[a[m]] * kap[b[m]] / (kap[a[m]] + kap[b[m]])
        rows.append(a[m]); cols.append(b[m]); vals.append(-w)
        np.add.at(diag, a[m], w)

    link(idx[:-1], idx[1:], 1 / dz**2)
    link(idx[1:], idx[:-1], 1 / dz**2)
    up = np.r_[4.0, 0.5 * (r[1:-1] + r[2:]) / r[1:-1]] / dr**2
    down = 0.5 * (r[1:] + r[:-1]) / r[1:] / dr**2
    link(idx[:, :-1], idx[:, 1:], np.tile(up, nz))
    link(idx[:, 1:], idx[:, :-1], np.tile(down, nz))

    diag[diag == 0] = 1
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag)
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    rhs = np.where(flat == 2, fixed.ravel(), 0.0)
    return z, r, spla.spsolve(A, rhs).reshape(nz, nr), ct


def annular_flow(ro_mm, ri_mm, dp_mmhg, length_m, mu):
    """Laminar Poiseuille flow (mL/min) in a tube or annulus."""
    ro, ri = ro_mm * 1e-3, ri_mm * 1e-3
    shape = ro**4
    if ri > 0:
        shape = ro**4 - ri**4 - (ro**2 - ri**2) ** 2 / np.log(ro / ri)
    return np.pi * max(dp_mmhg, 0) * MMHG * shape / (8 * mu * length_m) * 6e7


# ---------------- Sidebar ----------------
c = {}
with st.sidebar:
    st.image(str(LOGO_PATH), use_container_width=True)
    st.markdown("---")

    with st.expander("Vessel", expanded=True):
        preset_box("Vessel", "vessel_preset")
        c["vessel"] = dim("Vessel diameter (mm)", 0.5, 6.0, "vessel", "vessel_preset")
    with st.expander("Hemodynamics", expanded=True):
            c["p_sys"] = st.number_input("Mean arterial pressure (mmHg)", 20, 200, 90, 1)
            c["p_dist"] = st.number_input("Distal collateral pressure (mmHg)", 0, 120, 30, 1)
            mu = st.number_input("Blood viscosity (mPa·s)", 1.0, 10.0, 3.5, 0.1) / 1000
            cath_len = st.number_input("Catheter length (cm)", 50, 180, 135, 1) / 100
    with st.expander("Clot", expanded=True):
        clot_len = st.number_input("Clot length (mm)", 0.5, 30.0, 8.0, 0.5)
        c["perm"] = st.number_input("Relative clot permeability", 0.001, 0.5, 0.06, 0.001, format="%.3f")

    with st.expander("Intermediate catheter", expanded=True):
        c["ic_on"] = st.toggle("Enable intermediate catheter", True)
        if c["ic_on"]:
            preset_box("IC class", "ic_preset")
            c["ic_id"] = dim("IC inner diameter (mm)", 0.20, 3.0, "ic_id", "ic_preset")
            c["ic_od"] = dim("IC outer diameter (mm)", 0.30, 3.5, "ic_od", "ic_preset")
            ic_gap = st.number_input("IC tip to clot gap (mm)", 0.0, 10.0, 3.0, 0.1)
            c["ic_suction"] = st.toggle("IC aspiration", True)
            c["p_ic"] = st.number_input("IC suction (mmHg)", -760, 0, -250, 5)
        else:
            c.update(ic_id=0.0, ic_od=0.0, ic_suction=False, p_ic=0)
            ic_gap = 3.0

    with st.expander("Microcatheter", expanded=True):
        c["mc_on"] = st.toggle("Enable microcatheter", True)
        if c["mc_on"]:
            preset_box("MC class", "mc_preset")
            c["mc_id"] = dim("MC inner diameter (mm)", 0.10, 1.50, "mc_id", "mc_preset")
            c["mc_od"] = dim("MC outer diameter (mm)", 0.20, 2.00, "mc_od", "mc_preset")
            mc_gap = st.number_input("MC tip to clot gap (mm)", 0.0, 10.0, 1.0, 0.1)
            c["mc_suction"] = st.toggle("MC aspiration", True)
            c["p_mc"] = st.number_input("MC suction (mmHg)", -760, 0, -250, 5)
        else:
            c.update(mc_id=0.0, mc_od=0.0, mc_suction=False, p_mc=0)
            mc_gap = 1.0

    with st.expander("Pusher wire", expanded=True):
        c["wire_on"] = st.toggle("Enable pusher wire", True)
        wire_in = 0.0
        if c["wire_on"]:
            preset_box("Wire class", "wire_preset")
            c["wire_od"] = dim("Wire diameter (mm)", 0.05, 1.00, "wire_od", "wire_preset")
            wire_in = st.number_input("Wire depth into clot (mm)", 0.0, clot_len, min(0.5, clot_len), 0.1)
        else:
            c["wire_od"] = 0.0

    

# ---------------- Geometry checks ----------------
chain = [("Vessel diameter", c["vessel"])]
if c["ic_on"]:
    chain += [("IC OD", c["ic_od"]), ("IC ID", c["ic_id"])]
if c["mc_on"]:
    chain += [("MC OD", c["mc_od"]), ("MC ID", c["mc_id"])]
if c["wire_on"]:
    chain += [("Wire diameter", c["wire_od"])]
problems = [f"{a[0]} ({a[1]:.2f} mm) must be larger than {b[0]} ({b[1]:.2f} mm)."
            for a, b in zip(chain, chain[1:]) if a[1] <= b[1] + 0.05]

sim_tab, doc_tab = st.tabs(["Simulation", "Methods"])

with doc_tab:
    st.markdown(r"""
## Methods
**Author:** Raeen Ahani Azari · [GitHub](https://github.com/Raeen123) · [LinkedIn](https://www.linkedin.com/in/raeen-ahani-azari-255b87166)

### 1. Governing equation
Flow is modelled as steady, axisymmetric Darcy flow with spatially varying relative permeability $\kappa$ ($\kappa = 1$ in open lumen, $\kappa < 1$ in thrombus):

$$\mathbf{u} \propto -\kappa\nabla P, \qquad \frac{1}{r}\frac{\partial}{\partial r}\left(r\kappa\frac{\partial P}{\partial r}\right) + \frac{\partial}{\partial z}\left(\kappa\frac{\partial P}{\partial z}\right) = 0$$

### 2. Boundary conditions
Proximal inlet: $P$ = mean arterial pressure. Distal outlet: $P$ = collateral pressure. Aspirating lumens: $P$ = pump pressure, neglecting pressure loss along the catheter. Vessel wall, catheter walls and wire: $\partial P/\partial n = 0$. Axis: symmetry. Pressures are gauge values.

### 3. Numerical method
Second-order finite differences on a 260 × 120 (axial × radial) grid, harmonic averaging of $\kappa$ between nodes, $\nabla^2 P$ regularised at $r=0$, and a sparse direct solver.

### 4. Output metrics
**Net axial force on the clot** (positive towards the catheter), with $1\,\mathrm{mmHg} = 133.322\,\mathrm{Pa}$ and $1\,\mathrm{gf} = 9.80665\,\mathrm{mN}$:

$$F = \int_0^{0.94R} \left(P_{distal} - P_{face}(r)\right) 2\pi r\,dr$$

**Clot face pressure** (area-weighted mean):

$$\bar{P}_{face} = \frac{\int P_{face}\,r\,dr}{\int r\,dr}$$

**Maximum tip force** (upper bound, full tip contact), summed over aspirating lumens:

$$F_{tip} = \sum |P_{vac}|\,\pi (r_o^2 - r_i^2)$$

**Ideal aspiration flow** (laminar, Newtonian, annular Poiseuille; $\Delta P = P_{MAP} - P_{vac}$):

$$Q = \frac{\pi\,\Delta P}{8\mu L}\left[r_o^4 - r_i^4 - \frac{(r_o^2 - r_i^2)^2}{\ln(r_o/r_i)}\right]$$

For an unobstructed tube ($r_i = 0$), $Q = \pi\,\Delta P\,r_o^4 / (8\mu L)$.

### 5. Limitations
The model has not been validated experimentally. Vessel collapse, clot deformation and wall friction, stent retrievers, pulsatility and turbulence are not represented. It is a research tool and must not guide clinical decisions.

### 6. Parameter sources
Mean ICA, M1 and M2 diameters: [J NeuroIntervent Surg 13:1040](https://jnis.bmj.com/content/13/11/1040). Occlusion-site diameters (M1, M2, M3, P1): [angiographic vessel-size study](https://scholarship.miami.edu/esploro/outputs/journalArticle/Variation-in-Vessel-Size-and-Angiographic/991032860788502976). Basilar diameter, device dimensions and pressures are nominal assumptions; verify against the manufacturer's instructions for use and patient data.
""")

with sim_tab:
    if problems:
        st.error("This setup does not fit:\n\n" + "\n\n".join(problems))
        st.stop()

    length = clot_len + 12.0
    face = 12.0
    c.update(length=length, face=face, ic_tip=face - ic_gap, mc_tip=face - mc_gap,
             wire_tip=face + wire_in)
    z, r, P, ct = solve(c)
    R = c["vessel"] / 2

    keep = r <= 0.94 * R
    rm = r[keep] * 1e-3
    p_face = P[np.argmin(abs(z - face)), keep]
    y = (c["p_dist"] - p_face) * MMHG * 2 * np.pi * rm
    force = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(rm)))
    area_mean = float(np.sum(p_face * rm) / np.sum(rm))

    core = c["mc_od"] / 2 if c["mc_on"] else c["wire_od"] / 2
    lumens = []
    if c["ic_on"]:
        lumens.append(("Intermediate catheter", c["ic_id"] / 2, core, c["ic_suction"], c["p_ic"]))
    if c["mc_on"]:
        lumens.append(("Microcatheter", c["mc_id"] / 2, c["wire_od"] / 2, c["mc_suction"], c["p_mc"]))
    rows, tip_force, flow = [], 0.0, 0.0
    for name, ro, ri, on, p in lumens:
        area = np.pi * (ro**2 - ri**2)
        f = abs(p) * MMHG * area * 1e-6 if on else 0.0
        q = annular_flow(ro, ri, c["p_sys"] - p, cath_len, mu) if on else 0.0
        tip_force, flow = tip_force + f, flow + q
        rows.append({"Lumen": name, "Aspiration": "On" if on else "Off",
                     "Suction (mmHg)": p if on else 0, "Open area (mm²)": round(area, 3),
                     "Hydraulic diameter (mm)": round(2 * (ro - ri), 3),
                     "Max tip force (mN)": round(f * 1000, 2), "Ideal flow (mL/min)": round(q, 1)})

    cards = [("Net force on clot", f"{force*1000:.2f} mN <small>({force/0.00980665:.3f} gf)</small>"),
             ("Clot face pressure", f"{area_mean:.1f} mmHg"),
             ("Max tip force", f"{tip_force*1000:.1f} mN <small>({tip_force/0.00980665:.3f} gf)</small>"),
             ("Ideal aspiration flow", f"{flow:.0f} mL/min")]
    st.markdown('<div class="cards">' + "".join(
        f'<div class="card"><span>{a}</span><b>{b}</b></div>' for a, b in cards) + "</div>",
        unsafe_allow_html=True)

    full = lambda a: np.concatenate((a[:, :0:-1], a), axis=1)
    rf = np.r_[-r[:0:-1], r]
    Pm = np.ma.masked_where(full(ct) == 1, full(P))
    plt.style.use("default")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), dpi=260, sharex=True,
                                  height_ratios=[2.2, 1], layout="constrained")
    cf = ax.contourf(z, rf, Pm.T, levels=60, cmap="turbo")
    gz, gr = np.gradient(full(P), z[1] - z[0], r[1] - r[0])
    free = full(ct) == 0
    ax.streamplot(z, np.linspace(-R, R, len(rf)), np.where(free, -gz, np.nan).T,
                  np.where(free, -gr, np.nan).T, color="#111827", density=1.1,
                  linewidth=0.6, arrowsize=0.8)

    def tube(end, ri, ro, color):
        for y0 in (ri, -ro):
            ax.add_patch(Rectangle((0, y0), end, ro - ri, color=color, zorder=5))

    tube(length, R, R * 1.08, "#e11d48")
    if c["ic_on"]:
        tube(c["ic_tip"], c["ic_id"] / 2, c["ic_od"] / 2, "#334155")
    if c["mc_on"]:
        tube(c["mc_tip"], c["mc_id"] / 2, c["mc_od"] / 2, "#94a3b8")
    if c["wire_on"]:
        rw = c["wire_od"] / 2
        ax.add_patch(Rectangle((0, -rw), c["wire_tip"], 2 * rw, color="#111827", zorder=7))
    ax.add_patch(Rectangle((face, -0.94 * R), clot_len, 1.88 * R, fc="#7f1d1d",
                           ec="#450a0a", alpha=0.6, hatch="xx", zorder=4))
    ax.set_ylim(-1.1 * R, 1.1 * R)
    ax.set_ylabel("r (mm)")
    fig.colorbar(cf, ax=ax, label="Pressure (mmHg)", pad=0.01)
    open_p = np.ma.masked_where(ct == 1, P)
    ax2.plot(z, open_p.mean(axis=1), color="#0369a1", lw=2.5, label="Cross-section mean")
    ax2.plot(z, open_p[:, int(0.93 * (len(r) - 1))], color="#fb7185", ls="--", label="Near wall")
    ax2.axvline(face, color="#7f1d1d", ls=":", label="Clot face")
    ax2.set_xlabel("z (mm)")
    ax2.set_ylabel("mmHg")
    ax2.grid(alpha=0.2)
    ax2.legend()
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    st.image(png.getvalue())
    st.download_button("Download figure (300 DPI)", png.getvalue(), "thrombectomy.png", "image/png")

    st.subheader("Lumens")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("No catheter in the vessel. Turn one on in the sidebar.")

    st.subheader("Compare setups")
    saved = st.session_state.setdefault("saved", [])
    if st.button("Save this setup"):
        saved.append({"Vessel (mm)": c["vessel"],
                      "IC ID": c["ic_id"] if c["ic_on"] else None,
                      "IC mmHg": c["p_ic"] if c["ic_suction"] else 0,
                      "MC ID": c["mc_id"] if c["mc_on"] else None,
                      "MC mmHg": c["p_mc"] if c["mc_suction"] else 0,
                      "Wire": c["wire_od"] if c["wire_on"] else None,
                      "Net force (mN)": round(force * 1000, 2),
                      "Face P (mmHg)": round(area_mean, 1), "Flow (mL/min)": round(flow)})
    if saved:
        table = pd.DataFrame(saved)
        st.dataframe(table)
        st.download_button("Download table (CSV)", table.to_csv(index=False), "setups.csv")