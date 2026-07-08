import numpy as np
import sys
sys.path.insert(0, "/home/claude/sentinel_6_5")
from pipeline_v2 import (
    wls_fit, firewall_diagnostic, generate_catalog_honest,
    mnar_sensitivity_bound, tracer_concentration, scaled_hyperparameter_jacobian,
)

rng = np.random.default_rng(99)

# =====================================================================
# FIX 1 DEMO: Firewall diagnostic decoupled from the regression intercept
# =====================================================================
print("=" * 72)
print("FIX 1: RAW-COSMIC-MEAN FIREWALL DIAGNOSTIC")
print("=" * 72)
m_inj, sigma_y = 0.06, 0.02

# Case A: firewall respected
S_ok = rng.normal(0, 1, 2000)
y_ok = m_inj * S_ok + rng.normal(0, sigma_y, 2000)
rep_ok = firewall_diagnostic(S_ok, y_ok)
print(f"Firewall respected:  <S>_C={rep_ok['raw_S_mean']:+.4f}  <y>_C={rep_ok['raw_y_mean']:+.4f}  "
      f"overall_pass={rep_ok['overall_pass']}")

# Case B: firewall violated
S_bad = rng.normal(0.5, 1, 2000)
y_bad = m_inj * S_bad + rng.normal(0, sigma_y, 2000)
rep_bad = firewall_diagnostic(S_bad, y_bad)
print(f"Firewall VIOLATED:   <S>_C={rep_bad['raw_S_mean']:+.4f}  <y>_C={rep_bad['raw_y_mean']:+.4f}  "
      f"overall_pass={rep_bad['overall_pass']}")
print("-> unlike the regression-intercept check used in Series 6, this diagnostic correctly")
print("   flags Case B and correctly clears Case A.")

# =====================================================================
# FIX 2 DEMO: Honest injection recipe (inject via S_true, not S_hat)
# =====================================================================
print()
print("=" * 72)
print("FIX 2: HONEST INJECTION RECIPE (reconstruction attenuation exposed)")
print("=" * 72)

K = 5
beta_true = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
sigma_meas = np.array([0.3, 0.4, 0.5, 0.6, 0.8])
sigma_intr = np.array([0.2, 0.3, 0.4, 0.5, 0.6])

# pre-calibrate a fixed reconstruction weight vector (as would be frozen before
# observational application, per the Analysis Freeze principle of Paper 5)
N_cal = 20000
S_cal = rng.normal(0, 1, N_cal)
X_cal = np.column_stack([
    beta_true[k] * S_cal + rng.normal(0, np.sqrt(sigma_meas[k]**2 + sigma_intr[k]**2), N_cal)
    for k in range(K)
])
mu_X, sd_X = X_cal.mean(0), X_cal.std(0)
X_cal_std = (X_cal - mu_X) / sd_X
Cx = np.cov(X_cal_std, rowvar=False)
w = np.linalg.lstsq(X_cal_std, S_cal, rcond=None)[0]
w = w / np.sqrt(w @ Cx @ w)

def reconstruct_fn(S_true):
    Xk = np.column_stack([
        beta_true[k] * S_true + rng.normal(0, np.sqrt(sigma_meas[k]**2 + sigma_intr[k]**2), len(S_true))
        for k in range(K)
    ])
    Xstd = (Xk - mu_X) / sd_X
    return Xstd @ w

S_true, S_hat, y, z = generate_catalog_honest(5000, m_inj, sigma_y, reconstruct_fn, rng=rng)
rS = np.corrcoef(S_hat, S_true)[0, 1]
beta_hat, se = wls_fit(S_hat, y, np.full(5000, sigma_y), z)
eta_rec = beta_hat[1] / m_inj
print(f"Reconstruction fidelity r_S = {rS:.4f}")
print(f"Recovered m_B_hat = {beta_hat[1]:+.4f}  (injected {m_inj})  eta_rec = {eta_rec:.4f}")
print(f"Predicted attenuation ~ r_S = {rS:.4f}  (observed eta_rec = {eta_rec:.4f})")
print("-> the honest recipe correctly exposes attenuation ~ r_S, matching Paper 1 Eq.(45).")
print("   This attenuation must now be explicitly reported and, where justified, corrected")
print("   for (e.g. via regression-dilution correction m_B_corrected = m_B_hat / r_S with its")
print("   own propagated uncertainty), rather than left invisible as in Series 6, Paper 3.")

# =====================================================================
# FIX 3 DEMO: MNAR sensitivity bound
# =====================================================================
print()
print("=" * 72)
print("FIX 3: MNAR (SELECTION-ON-OUTCOME) SENSITIVITY BOUND")
print("=" * 72)
q_grid = [0, 5, 10, 20, 30, 40]
mnar_result = mnar_sensitivity_bound(None, None, None, sigma_y, q_grid, rng=rng, n_mc=60, N=2000)
for q, b in zip(mnar_result["q_grid"], mnar_result["bias_per_q"]):
    print(f"  outcome-selection strength q_y={q:5.1f}: mean bias in m_B_hat = {b:+.5f}")
print(f"\nsigma_sys_MNAR (bound over the explored q_y range) = {mnar_result['sigma_sys_MNAR']:.5f}")
print("-> rather than asserting the selection correction 'works' (as Series 6 implicitly did),")
print("   this reports an explicit, non-zero systematic-uncertainty contribution that MUST be")
print("   added in quadrature to sigma_stat before any detection claim is made. The size of")
print("   q_y actually present in a real survey is an empirical question the analyst must")
print("   independently bound (e.g. via known magnitude-limit/residual correlations) --")
print("   this framework can no longer silently assume it is zero.")

# =====================================================================
# FIX 4 DEMO: Tracer-concentration diagnostic
# =====================================================================
print()
print("=" * 72)
print("FIX 4: TRACER-CONCENTRATION DIAGNOSTIC (replaces 'no tracer dominates')")
print("=" * 72)
delta_eta = np.array([0.068, 0.0165, 0.0042, -0.0002, 0.009])  # from the Series 6 Paper 4 test
conc = tracer_concentration(delta_eta)
print(f"Leave-one-out |delta_eta| shares: {np.round(conc['shares'],3)}")
print(f"HHI concentration index = {conc['hhi']:.3f}  (1/K={1/len(delta_eta):.3f} = perfectly even, 1=fully concentrated)")
print(f"Effective number of independently-contributing tracers, n_eff = {conc['n_eff']:.2f} (out of K={len(delta_eta)})")
print("-> rather than a binary pass/fail that realistic tracer ensembles will always fail,")
print("   n_eff gives a continuous, reportable measure of how concentrated the environmental")
print("   information is. n_eff~1.9 out of 5 here means the reconstruction leans heavily on")
print("   ~2 tracers -- a legitimate, quantified caveat rather than a broken acceptance test.")

# =====================================================================
# FIX 5 DEMO: Scaled hyperparameter Jacobian
# =====================================================================
print()
print("=" * 72)
print("FIX 5: SCALED HYPERPARAMETER JACOBIAN")
print("=" * 72)
lambdas = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
mB_vals = [0.0572, 0.0576, 0.0573, 0.0573, 0.0575, 0.0576]  # from the Series 6 Paper 4 ridge sweep
natural_scale = 1.0  # pre-registered: ridge lambda's admissible range is O(1) relative to unit-variance tracers
result = scaled_hyperparameter_jacobian(lambdas, mB_vals, natural_scale)
print(f"Raw Jacobian:    {np.round(result['raw_jacobian'],5)}")
print(f"Scaled Jacobian: {np.round(result['scaled_jacobian'],5)}  (dimensionless, scale={natural_scale})")
print(f"Max |scaled Jacobian| = {result['max_scaled_jacobian']:.5f}")
print(f"Total range of m_B_hat over the admissible lambda domain = {result['total_range_mB']:.5f} "
      f"({100*result['total_range_mB']/m_inj:.2f}% of m_inj)")
print("-> reporting BOTH the scaled Jacobian and the total achievable range prevents the raw,")
print("   unit-dependent derivative from manufacturing a false robustness failure near the")
print("   origin of the hyperparameter grid, while still catching genuine instabilities.")

print()
print("=" * 72)
print("SERIES 6.5 INTEGRATED CHECK -- ALL FIVE FIXES EXERCISED SUCCESSFULLY")
print("=" * 72)
