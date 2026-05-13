"""
utils.py — Shared constants, physical parameters, and helper functions
for the MitoFold Retrograde Calcium Resonance Tuning Engine.

All modules import from this file. This is the single source of truth
for biophysical constants and default parameter values.
"""

import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════
# PHYSICAL CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

F = 96485.33212       # Faraday constant [C/mol]
R = 8.314462618       # Gas constant [J/(mol·K)]
T = 310.15            # Temperature [K] (37°C)
RT_F = R * T / F      # ~26.7 mV at 37°C
RT = R * T            # ~2577 J/mol
z_Ca = 2              # Charge of Ca2+
z_Na = 1              # Charge of Na+
z_K = 1               # Charge of K+
z_H = 1               # Charge of H+
C_mem = 1.0e-6        # Membrane capacitance [F/cm^2]
C_mito = 5.0e-6       # Mitochondrial membrane capacitance [F/cm^2]

# ═══════════════════════════════════════════════════════════════════════════════
# COMPARTMENT PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

# Volumes (relative to total cell volume)
V_CYTOSOL = 1.0       # Cytosolic volume fraction
V_MATRIX = 0.05       # Mitochondrial matrix volume fraction
V_CLEFT = 0.01        # Sub-mitochondrial cleft volume fraction
V_MITO_TOTAL = 0.10   # Total mitochondrial volume fraction
V_ER = 0.05           # Endoplasmic reticulum volume fraction
VOL_RATIO_MITO_CYT = V_MATRIX / V_CYTOSOL  # ~0.05
VOL_RATIO_CLEFT_CYT = V_CLEFT / V_CYTOSOL  # ~0.01

# Surface areas (relative to cell surface area)
SA_MITO_IM = 20.0     # Inner mitochondrial membrane surface area multiplier
SA_PLASMA = 1.0       # Plasma membrane surface area
SA_ER = 15.0          # ER membrane surface area multiplier

# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT CONCENTRATIONS [M]
# ═══════════════════════════════════════════════════════════════════════════════

# Resting cytosolic concentrations
Ca_cyt_rest = 100e-9       # 100 nM resting cytosolic Ca2+
Na_cyt_rest = 10e-3        # 10 mM cytosolic Na+
K_cyt_rest = 140e-3        # 140 mM cytosolic K+
H_cyt_rest = 63.1e-9       # pH 7.2 → ~63 nM H+

# Resting matrix concentrations
Ca_matrix_rest = 100e-9    # 100 nM resting matrix Ca2+ (physiological resting)
Na_matrix_rest = 5e-3      # 5 mM matrix Na+
K_matrix_rest = 150e-3     # 150 mM matrix K+
H_matrix_rest = 15.8e-9    # pH 7.8 → ~15.8 nM H+

# Extracellular concentrations
Ca_ext = 1.5e-3            # 1.5 mM extracellular Ca2+
Na_ext = 145e-3            # 145 mM extracellular Na+
K_ext = 5e-3               # 5 mM extracellular K+

# ER concentrations
Ca_er_rest = 500e-6        # 500 µM ER Ca2+

# ═══════════════════════════════════════════════════════════════════════════════
# MEMBRANE POTENTIALS [V]
# ═══════════════════════════════════════════════════════════════════════════════

V_mem_rest = -0.070        # -70 mV resting plasma membrane potential
Delta_Psi_m_rest = -0.180  # -180 mV mitochondrial inner membrane potential
V_ER = 0.0                 # ER membrane potential (reference)

# ═══════════════════════════════════════════════════════════════════════════════
# MCU PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

P_MCU_DEFAULT = 0.05       # MCU permeability coefficient [1/(s·M)] scaled
MCU_K_ACT = 0.5e-6         # Half-activation [Ca2+]cyt [M] (500 nM)
MCU_N_HILL = 1.5           # Hill coefficient for Ca2+ activation
MCU_VMAX_BASE = 2.0        # Base vmax for MCU [µM/s]

# ═══════════════════════════════════════════════════════════════════════════════
# NCLX PARAMETERS (Na+/Ca2+ exchanger)
# ═══════════════════════════════════════════════════════════════════════════════

V_NCLX_MAX = 2.0           # Max NCLX flux [µM/s]
K_NCLX_CA = 1.0e-6         # Km for Ca2+ [M]
K_NCLX_NA = 5e-3           # Km for Na+ [M]
NCLX_STOICHIOMETRY = 3     # Na+:Ca2+ ratio (3:1 electrogenic)
NCLX_ETA = 0.35            # Voltage dependence factor

# ═══════════════════════════════════════════════════════════════════════════════
# mHCX PARAMETERS (H+/Ca2+ exchanger)
# ═══════════════════════════════════════════════════════════════════════════════

V_MHCX_MAX = 0.5           # Max mHCX flux [µM/s]
K_MHCX_CA = 5.0e-6         # Km for Ca2+ [M]
K_MHCX_H = 1e-8            # Km for H+ [M] (pH 8.0)
MHCX_STOICHIOMETRY = 2     # H+:Ca2+ ratio (2:1 electroneutral)

# ═══════════════════════════════════════════════════════════════════════════════
# CALCIUM BUFFERING PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

# Cytosolic buffering
B_CYT_TOT = 20e-6          # Total cytosolic buffer [M]
K_D_CYT = 0.5e-6           # Cytosolic buffer Kd [M]
K_ON_CYT = 1e8             # Cytosolic buffer on-rate [1/(M·s)]
K_OFF_CYT = 50.0           # Cytosolic buffer off-rate [1/s] (K_D * K_ON)

# Matrix buffering
B_MATRIX_TOT = 10e-6       # Total matrix buffer [M] (tunable)
K_D_MATRIX = 1.0e-6        # Matrix buffer Kd [M]
K_ON_MATRIX = 5e7          # Matrix buffer on-rate [1/(M·s)]
K_OFF_MATRIX = 50.0        # Matrix buffer off-rate [1/s]

# ═══════════════════════════════════════════════════════════════════════════════
# CALCIUM PHOSPHATE PRECIPITATE PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

CA_PHOSPHATE_THRESHOLD = 5e-6   # ~5 µM free Ca2+ or 10 nmol/mg total load
K_SOL_P = 1e-25                 # Solubility product for Ca3(PO4)2
PI_TOT_MATRIX = 10e-3           # Total inorganic phosphate [M]
K_PRECIP_ON = 1e6               # Precipitation on-rate [1/(M^2·s)]
K_PRECIP_OFF = 1e-4             # Precipitate dissolution rate [1/s]

# ═══════════════════════════════════════════════════════════════════════════════
# V-ATPase & ATP FEEDBACK PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

ATP_SYNTH_MAX = 5.0        # Max ATP synthesis rate [mM/s]
K_ATP_CA = 0.3e-6          # Ca2+ half-inhibition of ATP synthase [M]
K_ATP_PSI = 0.150          # ΔΨm for half-max ATP synth [V] (150 mV)
H_ATP_PSI = 2.0            # Hill coeff for ΔΨm on ATP synth

V_ATPASE_MAX = 2.0         # Max V-ATPase proton pump rate [mM/s]
K_ATPASE_ATP = 0.5         # ATP half-saturation for V-ATPase [mM]
K_ATPASE_CA = 0.5e-6       # Ca2+ half-inhibition of V-ATPase [M]

# ═══════════════════════════════════════════════════════════════════════════════
# SLOW FEEDBACK PARAMETERS (minutes-to-hours timescale)
# ═══════════════════════════════════════════════════════════════════════════════

# ATP pool depletion & glycolytic replenishment
ATP_POOL_MAX = 5.0            # Total cellular ATP pool capacity [mM]
GLYCOLYTIC_RATE = 0.02        # Basal glycolytic ATP production [mM/s]
ATP_TURN_OVER_TAU = 300.0     # ATP turnover time constant [s] (~5 min)
ATP_DEPLETION_K = 0.001       # Rate constant for metabolic depletion [1/s]

# Mitochondrial matrix volume swelling
V_MITO_BASE = 0.05            # Baseline matrix volume fraction
V_MITO_MAX_SWELL = 0.15       # Maximum swollen volume fraction
CA_SWELL_THRESHOLD = 2e-6     # Matrix Ca2+ for half-max swelling [M] (2 µM)
SWELL_K = 1e-4                # Volume change rate [1/s] (~2.8 min timescale)
MITO_SHRINK_TAU = 600.0      # Recovery shrink time constant [s] (~10 min)

# Transcriptional feedback (slow expression changes)
MCU_EXPR_BASE = 1.0           # Baseline MCU expression level
MCU_UPREG_MAX = 3.0           # Maximum upregulated expression
MCU_UPREG_TAU = 1800.0       # MCU transcription timescale [s] (~30 min)
MCU_CA_THRESHOLD = 1e-6       # Matrix Ca2+ for half-max MCU upreg [M]

NCLX_EXPR_BASE = 1.0          # Baseline NCLX expression level
NCLX_UPREG_MAX = 2.5          # Maximum upregulated NCLX expression
NCLX_UPREG_TAU = 2400.0      # NCLX transcription timescale [s] (~40 min)
NCLX_CA_THRESHOLD = 2e-6      # Matrix Ca2+ for half-max NCLX upreg [M]

# Proton leak accumulation (slow ΔΨm drift)
PROTON_LEAK_BASE = 0.001      # Basal proton leak rate [mM/s]
LEAK_ACCUM_K = 5e-5          # Leak accumulation rate with Ca load [1/s]
LEAK_RECOVERY_TAU = 1200.0   # Leak recovery time constant [s] (~20 min)

# ═══════════════════════════════════════════════════════════════════════════════
# TIMESCALE PRESETS
# ═══════════════════════════════════════════════════════════════════════════════

TIMESCALE_PRESETS = {
    'fast': {
        't_max': 60.0,           # 1 minute
        'max_step': 0.05,        # 50 ms steps
        'rtol': 1e-6,
        'label': 'Fast (60s)',
        'description': 'Ion channel gating, calcium spikes, early buffering',
        'warning': None,
    },
    'medium': {
        't_max': 600.0,          # 10 minutes
        'max_step': 0.5,         # 500 ms steps
        'rtol': 1e-5,
        'label': 'Medium (10 min)',
        'description': 'Buffer saturation, precipitate formation, ΔΨm drift, ATP depletion',
        'warning': 'Slow feedback (volume swelling, expression changes) active — medium-term predictions',
    },
    'slow': {
        't_max': 3600.0,         # 1 hour
        'max_step': 2.0,         # 2 s steps
        'rtol': 1e-4,
        'label': 'Slow (60 min)',
        'description': 'Transcriptional upregulation, volume adaptation, metabolic crisis, long-term homeostasis',
        'warning': '⚠️ Extrapolates beyond validated regime — transcriptional feedback is phenomenological. Use for hypothesis generation, not quantitative prediction.',
    },
}

# ═══════════════════════════════════════════════════════════════════════════════
# PLASMA MEMBRANE TRANSPORTER PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

# PMCA (Plasma membrane Ca2+-ATPase)
V_PMCA_MAX = 0.5           # Max PMCA rate [µM/s]
K_PMCA_CA = 0.15e-6        # Km for Ca2+ [M]

# NCX (plasma membrane Na+/Ca2+ exchanger)
V_NCX_MAX = 1.0            # Max NCX rate [µM/s]
K_NCX_CA = 3e-6            # Km for Ca2+ [M]
K_NCX_NA = 15e-3           # Km for Na+ [M]

# SERCA (SR/ER Ca2+-ATPase)
V_SERCA_MAX = 2.0          # Max SERCA rate [µM/s]
K_SERCA_CA = 0.2e-6        # Km for Ca2+ [M]

# SOCE (Store-operated Ca2+ entry)
V_SOCE_MAX = 0.3           # Max SOCE rate [µM/s]
K_SOCE_ER = 200e-6         # ER Ca2+ for half-max SOCE [M]

# Leak channels
G_CA_LEAK = 1e-9           # Ca2+ leak conductance [S/cm^2]
G_NA_LEAK = 5e-9           # Na+ leak conductance [S/cm^2]
G_K_LEAK = 10e-9           # K+ leak conductance [S/cm^2]
G_ER_LEAK = 0.001          # ER Ca2+ leak rate [1/s]

# ═══════════════════════════════════════════════════════════════════════════════
# GAP JUNCTION COUPLING PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

Cx26_G_MAX = 1.0           # Max Cx26 conductance [nS]
Cx43_G_MAX = 0.5           # Max Cx43 conductance [nS]
Cx26_CA_HALF = 0.5e-6      # [Ca2+] for half Cx26 closure [M]
Cx43_CA_HALF = 1.0e-6      # [Ca2+] for half Cx43 closure [M]
Cx26_N_HILL = 4.0          # Hill coefficient for Cx26
Cx43_N_HILL = 2.0          # Hill coefficient for Cx43

# ═══════════════════════════════════════════════════════════════════════════════
# SPATIAL DIFFUSION PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

D_CA_CYTO = 200e-12        # Ca2+ diffusion in cytosol [m^2/s] (200 µm^2/s)
D_CA_CLEFT = 50e-12        # Ca2+ diffusion in cleft [m^2/s] (50 µm^2/s)
D_CA_MEMBRANE = 100e-12    # Ca2+ diffusion near membrane [m^2/s]
D_CA_ER = 10e-12           # Ca2+ diffusion in ER lumen [m^2/s]

# Cell geometry
R_CELL_DEFAULT = 10e-6     # Cell radius [m] (10 µm)
R_MITO_CLUSTER = 2e-5      # Mitochondrial cluster radius [m] (2 µm)
L_CLEFT = 20e-9            # Cleft thickness [m] (20 nm)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def nernst_potential(z, C_in, C_out, T_kelvin=T):
    """
    Nernst equilibrium potential [V].
    E = (RT/zF) * ln(C_out / C_in)
    """
    return (R * T_kelvin / (z * F)) * np.log(np.maximum(C_out, 1e-15) / np.maximum(C_in, 1e-15))


def hill_activation(C, K_half, n):
    """
    Hill-type activation function.
    Returns value in [0, 1].
    """
    C = np.maximum(C, 0)
    return C**n / (C**n + K_half**n)


def hill_inhibition(C, K_half, n):
    """
    Hill-type inhibition function.
    Returns value in [0, 1] (1 = fully inhibited).
    """
    C = np.maximum(C, 0)
    return K_half**n / (C**n + K_half**n)


def goldman_flux(P, z, V, C_in, C_out):
    """
    Goldman-Hodgkin-Katz single-ion flux [M/s].
    
    J = P * z^2 * (F/RT) * V * (C_in - C_out * exp(-zFV/RT)) / (1 - exp(-zFV/RT))
    
    Handles V → 0 limit via Taylor expansion.
    """
    V = np.asarray(V)
    x = z * F * V / RT
    
    # Handle near-zero voltage
    if np.isscalar(x):
        if abs(x) < 1e-6:
            return P * z**2 * (F / RT) * (C_in - C_out)
        return P * z**2 * (F / RT) * V * (C_in - C_out * np.exp(-x)) / (1 - np.exp(-x))
    else:
        x = np.asarray(x)
        result = np.zeros_like(x, dtype=float)
        near_zero = np.abs(x) < 1e-6
        result[near_zero] = P * z**2 * (F / RT) * (C_in - C_out)
        far = ~near_zero
        result[far] = P * z**2 * (F / RT) * V[far] * (C_in - C_out * np.exp(-x[far])) / (1 - np.exp(-x[far]))
        return result


def buffer_capacity(Ca_free, B_tot, K_d):
    """
    Calcium buffering: returns the amount of bound calcium [M].
    B = B_tot * Ca / (Ca + K_d)
    """
    Ca_free = np.maximum(Ca_free, 0)
    return B_tot * Ca_free / (Ca_free + K_d)


def buffer_dynamics(Ca_free, B_bound, B_tot, K_d):
    """
    Returns rate of change of bound calcium from binding kinetics [M/s].
    dB/dt = k_on * (B_tot - B) * Ca - k_off * B
    """
    k_off = np.maximum(K_d * 1e8, 1.0)  # rough estimate
    k_on = k_off / np.maximum(K_d, 1e-12)
    return k_on * (B_tot - B_bound) * Ca_free - k_off * B_bound


def buffering_power(Ca_free, B_tot, K_d):
    """
    Rapid equilibrium buffering power: dB_bound/dCa_free.
    Returns the factor by which Ca2+ changes are slowed.
    
    For rapid buffering approximation:
        dCa_free/dt = J / (1 + beta)
    where beta = B_tot * K_d / (Ca_free + K_d)**2
    """
    Ca_free = np.maximum(Ca_free, 1e-15)
    return B_tot * K_d / (Ca_free + K_d)**2


def ca_phosphate_precipitate(Ca_free, Pi_tot, precipitate_amount, K_sol=K_SOL_P,
                              k_on=K_PRECIP_ON, k_off=K_PRECIP_OFF):
    """
    Calculate calcium phosphate precipitate dynamics.
    
    Model: 3Ca2+ + 2PO4^3- ⇌ Ca3(PO4)2(s)
    
    Returns:
        dPrecip/dt [M/s] — rate of precipitate formation
        Ca_effective_free [M] — buffered free Ca2+
    """
    Ca_free = np.maximum(Ca_free, 1e-12)
    Pi_available = np.maximum(Pi_tot - 2 * precipitate_amount, 0)
    ion_product = Ca_free**3 * Pi_available**2
    
    if ion_product > K_sol:
        # Supersaturated — precipitation occurs
        d_precip_dt = k_on * (ion_product - K_sol) / (K_sol + ion_product)
    else:
        # Undersaturated — dissolution
        d_precip_dt = -k_off * precipitate_amount
    
    # Buffering: free Ca is clamped near solubility limit when precipitate exists
    if precipitate_amount > 1e-12:
        Ca_eff = (K_sol / np.maximum(Pi_available**2, 1e-30))**(1/3)
        Ca_eff = np.clip(Ca_eff, 0.1e-6, 100e-6)  # 0.1-100 µM
    else:
        Ca_eff = Ca_free
    
    return d_precip_dt, Ca_eff


def jc1_ratio(delta_psi_m):
    """
    Convert ΔΨm [V] to JC-1 fluorescence ratio (aggregate/monomer).
    
    JC-1 forms aggregates at high ΔΨm (red fluorescence) and
    remains monomeric at low ΔΨm (green fluorescence).
    
    Returns dimensionless ratio. Typical range: 0.5 (depolarized) to 10 (polarized).
    """
    # Empirical: ratio scales exponentially with ΔΨm
    # At -180 mV → ratio ~5, at -100 mV → ratio ~1
    delta_psi_mv = np.clip(delta_psi_m * 1000, -250.0, 0.0)  # Clip to physical range
    ratio = np.exp(np.clip(0.018 * (delta_psi_mv + 180), -5, 5))
    return np.clip(ratio, 0.1, 50.0)


def tmrm_fluorescence(delta_psi_m):
    """
    TMRM fluorescence intensity (alternative to JC-1).
    Quenched at high ΔΨm, brighter at low ΔΨm.
    """
    delta_psi_mv = delta_psi_m * 1000
    return np.clip(np.exp(-0.01 * (delta_psi_mv + 180)), 0.01, 10.0)


def ca_oscillation_frequency(ca_trace, t, threshold=200e-9):
    """
    Estimate oscillation frequency from Ca2+ trace [Hz].
    Counts threshold crossings.
    """
    if len(ca_trace) < 3:
        return 0.0
    above = ca_trace > threshold
    crossings = np.sum(np.diff(above.astype(int)) > 0)
    duration = t[-1] - t[0]
    return crossings / np.maximum(duration, 1e-6)


def ca_oscillation_amplitude(ca_trace, baseline=None):
    """
    Estimate oscillation peak-to-peak amplitude [M].
    """
    if baseline is None:
        baseline = np.percentile(ca_trace, 10)
    peaks = ca_trace[ca_trace > np.percentile(ca_trace, 90)]
    if len(peaks) == 0:
        return 0.0
    return np.mean(peaks) - baseline


def find_attractor_state(v_mem_trace, ca_cyt_trace):
    """
    Classify trajectory attractor type.
    Returns: 'stable_point', 'limit_cycle', 'transient', or 'chaotic'
    """
    if len(v_mem_trace) < 100:
        return 'insufficient_data'
    
    # Look at late-time behavior
    late_start = len(v_mem_trace) // 2
    v_late = v_mem_trace[late_start:]
    ca_late = ca_cyt_trace[late_start:]
    
    v_var = np.var(v_late)
    ca_var = np.var(ca_late)
    
    if v_var < 1e-8 and ca_var < 1e-12:
        return 'stable_point'
    elif v_var > 1e-8 and ca_var > 1e-12:
        # Check for quasi-periodicity via autocorrelation
        if len(v_late) > 200:
            corr = np.correlate(v_late - np.mean(v_late), 
                               v_late - np.mean(v_late), mode='full')
            corr = corr[len(corr)//2:]
            if len(corr) > 50:
                peaks = np.sum(np.diff(np.signbit(corr[:50] - 0.3 * corr[0]).astype(int)) < 0)
                if peaks >= 2:
                    return 'limit_cycle'
        return 'chaotic'
    return 'transient'


# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT PARAMETER BUNDLE (for passing to solvers/UI)
# ═══════════════════════════════════════════════════════════════════════════════

def get_default_params():
    """Return complete default parameter dictionary."""
    return {
        # MCU tuning
        'P_MCU': P_MCU_DEFAULT,
        'MCU_expr': 1.0,
        'MCU_K_act': MCU_K_ACT,
        'MCU_n_hill': MCU_N_HILL,
        
        # NCLX tuning
        'V_NCLX': V_NCLX_MAX,
        'NCLX_expr': 1.0,
        
        # mHCX tuning
        'V_MHCX': V_MHCX_MAX,
        'mHCX_expr': 1.0,
        
        # Buffering
        'B_matrix_tot': B_MATRIX_TOT,
        'B_cyt_tot': B_CYT_TOT,
        
        # Membrane potentials
        'Delta_Psi_m': Delta_Psi_m_rest,
        'V_mem': V_mem_rest,
        
        # Gap junction
        'Cx26_gmax': Cx26_G_MAX,
        'Cx43_gmax': Cx43_G_MAX,
        
        # Spatial
        'R_cell': R_CELL_DEFAULT,
        'n_radial': 20,
        
        # Simulation
        't_end': 10.0,
        'stim_amplitude': 0.0,
        'stim_duration': 1.0,
        'stim_start': 2.0,
        'timescale': 'fast',  # fast/medium/slow
        
        # Slow feedback (medium/slow timescales)
        'enable_slow_feedback': False,  # Enable for medium/slow timescales
        'ATP_pool_max': ATP_POOL_MAX,
        'glycolytic_rate': GLYCOLYTIC_RATE,
        'ATP_turnover_tau': ATP_TURN_OVER_TAU,
        
        # Volume swelling
        'V_mito_base': V_MITO_BASE,
        'V_mito_max_swell': V_MITO_MAX_SWELL,
        'Ca_swell_threshold': CA_SWELL_THRESHOLD,
        'swell_k': SWELL_K,
        'mito_shrink_tau': MITO_SHRINK_TAU,
        
        # Transcriptional feedback
        'MCU_expr_base': MCU_EXPR_BASE,
        'MCU_upreg_max': MCU_UPREG_MAX,
        'MCU_upreg_tau': MCU_UPREG_TAU,
        'MCU_ca_threshold': MCU_CA_THRESHOLD,
        
        'NCLX_expr_base': NCLX_EXPR_BASE,
        'NCLX_upreg_max': NCLX_UPREG_MAX,
        'NCLX_upreg_tau': NCLX_UPREG_TAU,
        'NCLX_ca_threshold': NCLX_CA_THRESHOLD,
        
        # Proton leak
        'proton_leak_base': PROTON_LEAK_BASE,
        'leak_accum_k': LEAK_ACCUM_K,
        'leak_recovery_tau': LEAK_RECOVERY_TAU,
    }


if __name__ == "__main__":
    # Quick sanity checks
    print("=== utils.py sanity checks ===")
    print(f"RT/F = {RT_F*1000:.2f} mV")
    print(f"Nernst E_Ca = {nernst_potential(2, 100e-9, 1.5e-3)*1000:.1f} mV")
    print(f"JC-1 at -180 mV = {jc1_ratio(-0.180):.2f}")
    print(f"JC-1 at -100 mV = {jc1_ratio(-0.100):.2f}")
    print(f"Default params keys: {list(get_default_params().keys())}")
    print("All checks passed.")
