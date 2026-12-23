<p align="center">
  <img src="ThromboFlow.png" alt="ThromboFlow" width="650">
</p>

# ThromboFlow — Neurovascular Thrombectomy Simulator

**An interactive, physics-based simulator for exploring aspiration mechanics in neurovascular thrombectomy.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://thromboflow.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

**Author:** Raeen Ahani Azari  
[GitHub](https://github.com/raeen123) · [Kaggle](https://www.kaggle.com/raeenahaniazari)

## Overview

ThromboFlow is a computational research and educational tool designed to explore how catheter geometry, aspiration pressure, vessel diameter, and thrombus permeability influence pressure distribution and estimated aspiration mechanics during neurovascular thrombectomy.

The simulator supports single- and dual-catheter aspiration configurations, including nested intermediate catheters, microcatheters, and pusher wires. Its purpose is to make the physical relationships between device configuration and aspiration mechanics transparent and interactive, rather than to predict clinical outcomes.

**[Launch ThromboFlow](https://thromboflow.streamlit.app/)**

## Simulation Output

<p align="center">
  <img src="thrombectomy.png" alt="Simulated pressure field and axial pressure profiles" width="950">
</p>

*Example simulation showing the pressure field, pressure-gradient streamlines, nested catheter geometry, thrombus region, and axial pressure profiles. These are numerical model outputs, not experimental or patient measurements.*

## Features

- Configurable cerebral vessel diameters, including ICA, MCA, PCA and basilar artery presets.
- Adjustable intermediate catheter, microcatheter and pusher wire dimensions.
- Independent aspiration pressure settings for each catheter.
- Configurable catheter-to-clot distance, clot length and relative permeability.
- Adjustable arterial pressure, distal collateral pressure, blood viscosity and catheter length.
- Automatic geometric compatibility checks.
- Interactive pressure maps and quantitative output metrics.
- Side-by-side comparison of saved configurations, CSV export and 300-DPI figure export.

## Computational Methods

### 1. Pressure field

The model uses a steady, axisymmetric Darcy-type formulation with spatially varying relative permeability:

$$
\frac{1}{r}\frac{\partial}{\partial r}\left(r\kappa\frac{\partial P}{\partial r}\right)+\frac{\partial}{\partial z}\left(\kappa\frac{\partial P}{\partial z}\right)=0
$$

Here, $P$ is pressure, $r$ is radial position, $z$ is axial position, and $\kappa$ is relative permeability. The thrombus is represented as a lower-permeability region.

The pressure equation is discretized on a 260 × 120 axial–radial grid using finite differences, harmonic averaging of permeability and a SciPy sparse linear solver. Vessel and device walls are treated as impermeable boundaries. Aspirating lumens are assigned prescribed pressures.

### 2. Aspiration flow

Ideal flow through a concentric annular lumen is estimated separately using the laminar Poiseuille relation:

$$
Q=\frac{\pi\Delta P}{8\mu L}\left[r_o^4-r_i^4-\frac{(r_o^2-r_i^2)^2}{\ln(r_o/r_i)}\right]
$$

For an unobstructed circular lumen, the standard Hagen–Poiseuille equation is used. These analytical flow estimates are not coupled to the numerical pressure solver.

### 3. Output metrics

| Metric | Interpretation |
|---|---|
| Estimated axial clot force (mN) | Pressure-difference integral over the modeled clot face |
| Clot face pressure (mmHg) | Area-weighted mean pressure at the proximal clot surface |
| Maximum tip force (mN) | Idealized full-contact suction force based on open lumen area |
| Ideal aspiration flow (mL/min) | Analytical flow estimate under laminar, Newtonian assumptions |
| Open lumen area (mm²) | Cross-sectional area available for aspiration |
| Hydraulic diameter (mm) | Equivalent hydraulic diameter of the modeled lumen |

## Simulation Workflow

```mermaid
flowchart LR
    A[Vessel and clot parameters] --> D[Geometry and boundary conditions]
    B[Catheter and wire geometry] --> D
    C[Aspiration and arterial pressures] --> D
    D --> E[Sparse pressure solver]
    D --> F[Analytical flow model]
    E --> G[Pressure maps and force estimates]
    F --> H[Flow and tip-force estimates]
    G --> I[Visualization and export]
    H --> I
```

## Getting Started

Python 3 is required. With `app.py` in your working directory:

```bash
pip install streamlit numpy pandas scipy matplotlib
streamlit run app.py
```

Alternatively, use the [hosted application](https://thromboflow.streamlit.app/) without local installation.

## Technology Stack

| Library | Purpose |
|---|---|
| Streamlit | Interactive web interface |
| NumPy | Numerical operations and geometry |
| SciPy | Sparse matrix assembly and linear solving |
| Pandas | Configuration comparison and CSV export |
| Matplotlib | Scientific visualization |

## Limitations

- The model has not been experimentally or clinically validated.
- Geometry is idealized, axisymmetric and concentric; patient-specific anatomy and vessel tortuosity are not represented.
- The pressure model is steady-state and does not resolve full Navier–Stokes fluid dynamics.
- Pressure losses along the aspiration catheters are neglected in the pressure-field boundary conditions.
- Clot deformation, fragmentation, adhesion, wall friction, vessel collapse, pulsatility and stent retriever mechanics are not modeled.
- Device dimensions and some physiological parameters are nominal assumptions; manufacturer specifications and patient-specific measurements may differ.
- Estimated forces and flows should not be interpreted as measured performance or clinical predictions.

## Future Directions

- [ ] Analytical benchmark tests and mesh-convergence analysis.
- [ ] Experimental validation using controlled aspiration and vascular phantom setups.
- [ ] Couple catheter hydraulic resistance to the local pressure field.
- [ ] Explore eccentric catheter positioning and more realistic vessel geometries.
- [ ] Add parameter sensitivity and uncertainty analysis.

## Parameter References

- [Journal of NeuroInterventional Surgery, 13(11), 1040](https://jnis.bmj.com/content/13/11/1040) — mean cerebral vessel diameters.
- [Variation in Vessel Size and Angiographic Measurements](https://scholarship.miami.edu/esploro/outputs/journalArticle/Variation-in-Vessel-Size-and-Angiographic/991032860788502976) — occlusion-site vessel diameter reference used in the application.

## Disclaimer

ThromboFlow is a research prototype for educational and exploratory computational modeling. It is not a validated medical device and must not be used for patient-specific treatment planning, device selection or clinical decision-making.

## Author

**Raeen Ahani Azari**

Research interests: neurovascular medicine, neurointervention, computational modeling and medical AI.

- GitHub: https://github.com/raeen123
- Kaggle: https://www.kaggle.com/raeenahaniazari
