# MitoFold — Retrograde Calcium Resonance Tuning Engine

> **Mito**chondrial resonance simulation on the **fold**ed cristae.

A multi-compartment biophysical engine that couples mitochondrial calcium dynamics with plasma membrane potential via retrograde calcium signaling. Simulate how the inner mitochondrial membrane talks to the cell surface through calcium oscillations — from milliseconds to hours.

---

## Quick Start

### Run in Google Colab (1 click, no install)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/MitoFold/blob/main/notebooks/MitoFold_Simulation.ipynb)

### Run in GitHub Codespaces (1 click, full IDE)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/YOUR_USERNAME/MitoFold)

### Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/MitoFold.git
cd MitoFold
pip install -r requirements.txt
streamlit run src/app.py
```

Or open the Jupyter notebook:
```bash
jupyter notebook notebooks/MitoFold_Simulation.ipynb
```

---

## What It Simulates

MitoFold models the **retrograde calcium feedback loop** — how mitochondria extract calcium from the cytosol, which changes their membrane potential, which changes local ATP production, which alters the plasma membrane, which changes calcium entry. This creates **coupled oscillations** that can be tuned.

### The Biology

```
Cytosolic Ca²⁺ ──[MCU]──> Mitochondrial Matrix
       ↑                        │
       │                        │ NCLX/mHCX
       │                        ↓
       │              Matrix Ca²⁺ ↑
       │                        │
       │              ΔΨm changes
       │                        │
       │              ATP synthesis ↓
       │                        │
       │              V-ATPase slows
       │                        │
       └────[SOCE/PMCA]──── V_mem changes
```

### Key Equations

- **MCU Flux**: Goldman-Hodgkin-Katz electro-diffusion with Hill-type gating
- **NCLX**: 3Na⁺:1Ca²⁺ electrogenic exchanger
- **mHCX**: 2H⁺:1Ca²⁺ electroneutral backup
- **Ca-Phosphate Precipitate**: Formation above ~5 µM (10 nmol/mg threshold)
- **Gap Junction Coupling**: Dynamic Cx26/Cx43 conductance modulation

---

## Three Timescales

| Mode | Max Duration | What You See | Slow Feedback |
|------|:-----------:|-------------|:-------------:|
| **Fast** | 60 s | Spikes, buffering, early NCLX response | ❌ |
| **Medium** | 600 s (10 min) | + Buffer saturation, precipitates, ΔΨm drift | ✅ Volume, ATP |
| **Slow** | 3600 s (60 min) | + Transcriptional upregulation, metabolic crisis | ✅ Volume, ATP, Expression, Leak |

---

## 12 + 4 State Variables

### Core (always active)

| Index | Variable | Description | Resting Value |
|:------|:---------|:------------|:-------------:|
| 0 | `V_mem` | Plasma membrane potential | -70 mV |
| 1 | `Ca_cyt` | Cytosolic free Ca²⁺ | **100 nM** |
| 2 | `Ca_matrix` | Matrix free Ca²⁺ | **100 nM** |
| 3 | `Ca_cleft` | Sub-mitochondrial cleft Ca²⁺ | 100 nM |
| 4 | `Ca_er` | ER Ca²⁺ | **500 µM** |
| 5 | `Delta_Psi_m` | Inner mitochondrial membrane potential | -180 mV |
| 6 | `Ca_precip` | Ca-phosphate precipitate | 0 |
| 7 | `Ca_buf_cyt` | Cytosolically bound Ca²⁺ | — |
| 8 | `Ca_buf_matrix` | Matrix bound Ca²⁺ | — |
| 9 | `ATP` | Local ATP | 2.5 mM |
| 10 | `Na_cyt` | Cytosolic Na⁺ | 10 mM |
| 11 | `K_cyt` | Cytosolic K⁺ | 140 mM |

### Slow feedback (medium/slow modes only)

| Index | Variable | Description | Timescale |
|:------|:---------|:------------|:---------:|
| 12 | `V_mito` | Mitochondrial volume fraction | ~3 min |
| 13 | `MCU_expr_dyn` | Transcriptional MCU upregulation | ~30 min |
| 14 | `NCLX_expr_dyn` | Transcriptional NCLX upregulation | ~40 min |
| 15 | `leak_accum` | Proton leak damage accumulation | ~20 min |

---

## Suggested Experiments

| # | Experiment | Parameters | What You See |
|---|-----------|------------|-------------|
| 1 | **Healthy Baseline** | All defaults, no stimulus | Flat lines, stable equilibrium |
| 2 | **Calcium Pulse** | Stim = 5 µM | Spike to ~10 µM, recovery in ~10 s |
| 3 | **Overload** | MCU = 5×, Stim = 10 µM | Matrix overload, ΔΨm collapse |
| 4 | **Oscillation** | MCU = 2×, NCLX = 0.5×, mHCX = 2×, Stim = 2 µM | Sustained limit cycle |
| 5 | **NCLX Blockade** | NCLX = 0.1×, Stim = 3 µM | Sustained elevation, no recovery |
| 6 | **Buffer Comparison** | Buffer = 5 vs 50 µM | Sharp spikes vs damped response |

---

## File Structure

```
MitoFold/
├── src/
│   ├── utils.py              # Physical constants & helpers
│   ├── biophysics.py         # Core biophysical kernel (MCU, NCLX, mHCX, buffering)
│   ├── ode_system.py         # 16-state coupled ODE solver (solve_ivp Radau/BDF)
│   ├── spatial_microdomain.py # Compartmentalized spatial grid
│   └── app.py                # Streamlit dashboard
├── notebooks/
│   └── MitoFold_Simulation.ipynb  # Interactive Jupyter notebook
├── tests/
│   └── test_core.py          # Unit tests
├── docs/
│   └── USER_MANUAL.md        # Detailed user manual
├── requirements.txt          # Dependencies
├── LICENSE                   # MIT License
└── README.md                 # This file
```

---

## Dependencies

```
python >= 3.9
streamlit >= 1.30.0
numpy >= 1.24.0
scipy >= 1.11.0
matplotlib >= 3.7.0
plotly >= 5.18.0
pandas >= 2.0.0
jupyter >= 1.0.0
```

---

## Citation

If you use MitoFold in your research, please cite:

```bibtex
@software{mitofold2026,
  title = {MitoFold: Retrograde Calcium Resonance Tuning Engine},
  year = {2026},
  url = {https://github.com/YOUR_USERNAME/MitoFold}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
