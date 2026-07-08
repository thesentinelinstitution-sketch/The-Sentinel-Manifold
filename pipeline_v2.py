"""
Series 6.5 - Tightened Sentinel Empirical Pipeline
====================================================
Implements five targeted fixes to the acceptance criteria identified as
under-specified or exploitable-by-construction in Series 6, Papers 1-4:

  FIX 1 (Firewall diagnostic):      Raw cosmic-mean check, independent of
                                     the regression intercept.
  FIX 2 (Honest injection recipe):  Mocks inject the boundary signal into the
                                     TRUE latent field, never into the
                                     reconstructed proxy used for regression.
  FIX 3 (MNAR sensitivity bound):   Selection-on-outcome can't be corrected
                                     with an ignorable propensity model, so
                                     instead of a silent pass/fail, report a
                                     quantified systematic-bias bound.
  FIX 4 (Tracer-concentration diagnostic): Replace the unachievable
                                     "no tracer dominates" pass/fail with a
                                     continuous concentration statistic
                                     (effective number of tracers).
  FIX 5 (Scaled hyperparameter Jacobian): Report sensitivity relative to each
                                     hyperparameter's own natural scale, plus
                                     the total range of m_B_hat across the
                                     admissible domain, instead of a raw,
                                     unit-dependent derivative.
"""
import numpy as np


# ---------------------------------------------------------------------
# Shared regression utility
# ---------------------------------------------------------------------
def wls_fit(Sfeat, y, sigma, z):
    """WLS fit of y = b + mB*S + gz*z + eps. Returns (b, mB, gz), (se_b, se_mB, se_gz)."""
    n = len(y)
    Xd = np.column_stack([np.ones(n), Sfeat, z])
    w_ = 1.0 / sigma**2
    W = np.diag(w_)
    cov = np.linalg.inv(Xd.T @ W @ Xd)
    beta_hat = cov @ Xd.T @ W @ y
    se = np.sqrt(np.diag(cov))
    return beta_hat, se


# ---------------------------------------------------------------------
# FIX 1: Firewall diagnostic decoupled from the regression intercept
# ---------------------------------------------------------------------
def firewall_diagnostic(S, y, omega=None, tol_S=0.05, tol_y=0.01):
    """
    Report the RAW cosmic-ensemble means directly (Eq. 1 / Eq. 14 of Paper 1),
    rather than relying on the regression intercept as a proxy for them.

    Returns a dict with the raw (and IPW-weighted, if omega given) means and
    an explicit pass/fail against fixed, pre-registered tolerances.
    """
    S = np.asarray(S); y = np.asarray(y)
    raw_S_mean = S.mean()
    raw_y_mean = y.mean()
    report = {
        "raw_S_mean": raw_S_mean,
        "raw_y_mean": raw_y_mean,
        "pass_S": abs(raw_S_mean) < tol_S,
        "pass_y": abs(raw_y_mean) < tol_y,
    }
    if omega is not None:
        omega = np.asarray(omega)
        w_S_mean = np.sum(omega * S) / np.sum(omega)
        w_y_mean = np.sum(omega * y) / np.sum(omega)
        report["weighted_S_mean"] = w_S_mean
        report["weighted_y_mean"] = w_y_mean
        report["pass_S_weighted"] = abs(w_S_mean) < tol_S
        report["pass_y_weighted"] = abs(w_y_mean) < tol_y
    report["overall_pass"] = all(v for k, v in report.items() if k.startswith("pass"))
    return report


# ---------------------------------------------------------------------
# FIX 2: Honest mock generation - inject through the TRUE latent field
# ---------------------------------------------------------------------
def generate_catalog_honest(ND, m_inj, sigma_y, reconstruct_fn, sigma_D=1.0,
                             b_true=0.0, gz_true=0.0, rng=None):
    """
    Generates a mock catalog where the injected relationship is defined on the
    TRUE latent field S_true, and the regression is performed against the
    RECONSTRUCTED estimator S_hat = reconstruct_fn(S_true), exactly mirroring
    what a real observational analysis must do (S_true is never observed).

    This replaces Paper 3 Sec.8's recipe, which injected y directly from
    S_hat and could never expose reconstruction-driven attenuation bias.

    reconstruct_fn: callable S_true (array) -> S_hat (array), representing
        the full tracer-generation + reconstruction chain.
    """
    if rng is None:
        rng = np.random.default_rng()
    S_true = rng.normal(0, sigma_D, size=ND)
    z = rng.normal(0, 1, size=ND)
    eps = rng.normal(0, sigma_y, size=ND)
    y = b_true + m_inj * S_true + gz_true * z + eps
    S_hat = reconstruct_fn(S_true)
    return S_true, S_hat, y, z


# ---------------------------------------------------------------------
# FIX 3: MNAR (selection-on-outcome) sensitivity bound
# ---------------------------------------------------------------------
def mnar_sensitivity_bound(S, y, z, sigma_y, q_grid, rng=None, n_mc=200, N=3000):
    """
    Selection depending on the outcome/residual itself cannot be corrected by
    a propensity model that only conditions on S, z, host mass (Paper 1 Eq.68).
    Rather than silently reporting a "corrected" slope that may still be
    biased, this function scans a grid of plausible outcome-selection
    strengths q_y and reports the resulting bias in m_B_hat as an explicit
    SYSTEMATIC UNCERTAINTY CONTRIBUTION, sigma_sys_MNAR, to be added in
    quadrature to the statistical uncertainty budget (Eq. Ctotal, Paper 4
    Sec.11) rather than assumed to be zero.
    """
    if rng is None:
        rng = np.random.default_rng()
    biases = []
    for q_y in q_grid:
        realiz = []
        for _ in range(n_mc):
            Sg = rng.normal(0, 1, size=N)
            zg = rng.normal(0, 1, size=N)
            epsg = rng.normal(0, sigma_y, size=N)
            m_inj = 0.06
            yg = m_inj * Sg + epsg
            qi = q_y * yg  # selection depends on the outcome itself
            Psel = 1.0 / (1.0 + np.exp(-qi))
            obs = rng.uniform(size=N) < Psel
            # analyst can only build a propensity model from S, z (never y)
            q_s_hat = 1.2  # assume analyst has correctly modeled the S-dependence part
            Phat = 1.0 / (1.0 + np.exp(-(q_s_hat * Sg[obs])))
            omega = 1.0 / np.maximum(Phat, 0.01)
            beta_hat, _ = wls_fit(Sg[obs], yg[obs], np.full(obs.sum(), sigma_y), zg[obs])
            realiz.append(beta_hat[1] - m_inj)
        biases.append(np.mean(realiz))
    biases = np.array(biases)
    sigma_sys_mnar = np.max(np.abs(biases))
    return {
        "q_grid": np.array(q_grid),
        "bias_per_q": biases,
        "sigma_sys_MNAR": sigma_sys_mnar,
    }


# ---------------------------------------------------------------------
# FIX 4: Tracer-concentration diagnostic (replaces "no tracer dominates")
# ---------------------------------------------------------------------
def tracer_concentration(delta_eta_vector):
    """
    Replace the unachievable binary criterion "no individual tracer
    dominates" with a continuous concentration statistic borrowed from the
    Herfindahl-Hirschman Index (HHI), applied to the (non-negative,
    normalized) leave-one-out influence vector.

    Returns:
      hhi: sum of squared influence shares (1/K = perfectly even, 1 = fully
           concentrated in one tracer)
      n_eff: effective number of independently contributing tracers, 1/hhi
    """
    d = np.abs(np.asarray(delta_eta_vector))
    if d.sum() == 0:
        return {"hhi": 1.0 / len(d), "n_eff": float(len(d))}
    shares = d / d.sum()
    hhi = np.sum(shares**2)
    n_eff = 1.0 / hhi
    return {"hhi": hhi, "n_eff": n_eff, "shares": shares}


# ---------------------------------------------------------------------
# FIX 5: Scaled hyperparameter Jacobian
# ---------------------------------------------------------------------
def scaled_hyperparameter_jacobian(param_grid, mB_values, natural_scale):
    """
    Report BOTH:
      (a) the raw derivative d(mB)/d(param), which is unit-dependent and can
          be misleadingly large purely from small step sizes near the origin
      (b) a SCALED derivative, d(mB)/d(param) * natural_scale, which is
          dimensionless and comparable across hyperparameters of different
          natural units
      (c) the total range of mB across the full admissible grid, which is
          the quantity that actually matters operationally

    natural_scale: the characteristic scale over which this hyperparameter is
        expected to vary in realistic use (must be pre-specified per
        hyperparameter, e.g. from the range explored in the robustness study
        itself, NOT tuned post-hoc).
    """
    param_grid = np.asarray(param_grid, dtype=float)
    mB_values = np.asarray(mB_values, dtype=float)
    raw_jac = np.gradient(mB_values, param_grid)
    scaled_jac = raw_jac * natural_scale
    total_range = mB_values.max() - mB_values.min()
    return {
        "raw_jacobian": raw_jac,
        "scaled_jacobian": scaled_jac,
        "max_scaled_jacobian": np.max(np.abs(scaled_jac)),
        "total_range_mB": total_range,
    }
