"""DSC 291 final project: MJD data release analysis (NLDBD search on the Target cohort).

All functions are pure NumPy/SciPy/iminuit so that the notebook only orchestrates and plots.
Conventions
-----------
* ``theta_X`` is the expected number of Target events from component X *before* the score cut,
  over the full energy range (the quantity the calibration estimates refer to).
* ``eff_X`` is the fraction of component X that passes the cut *and* lands in the fit window,
  estimated from the reference cohort X itself (for the NLDBD signal: TPR x Gaussian window
  fraction).  The expected post-cut yield in the fit window is then ``theta_X * eff_X``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from iminuit import Minuit
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

Q_BB = 2039.06  # keV, 76Ge Q-value
# Th-228 chain lines used for the energy calibration (keV).  The 2103.5 keV SEP is Doppler
# broadened (annihilation photon escapes), so it is used for the peak position only.
CAL_LINES = {
    "Pb-212 238.6": 238.63,
    "Tl-208 583.2": 583.19,
    "Bi-212 727.3": 727.33,
    "Tl-208 860.6": 860.56,
    "Tl-208 DEP 1592.5": 1592.5,
    "Bi-212 1620.5": 1620.5,
    "Tl-208 SEP 2103.5": 2103.5,
    "Tl-208 2614.5": 2614.51,
}
CALIBRATION_PRIORS = {"A": (1350.0, 100.0), "B": (770.0, 270.0)}


# --------------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------------
def load(pred_path=None, idx_path=None):
    """Return dict cohort -> (score, energy) using the same indices for both prediction rows."""
    pred_path = pred_path or os.path.join(DATA, "final_project_predictions.npy")
    idx_path = idx_path or os.path.join(DATA, "final_cohort_indices.npz")
    predictions = np.load(pred_path).astype(float)
    assert predictions.shape == (2, 35000) and np.isfinite(predictions).all()
    out = {}
    with np.load(idx_path) as indices:
        for name in ("A", "B", "C", "Target"):
            score, energy = predictions[:, indices[name]]
            out[name] = (score, energy)
    return out


# --------------------------------------------------------------------------------------------
# Peak fitting
# --------------------------------------------------------------------------------------------
def _gauss_bins(edges, mu, sig):
    return norm.cdf(edges[1:], mu, sig) - norm.cdf(edges[:-1], mu, sig)


@dataclass
class PeakFit:
    E0: float
    mu: float
    mu_err: float
    sigma: float
    sigma_err: float
    n_peak: float
    n_peak_err: float
    valid: bool
    edges: np.ndarray = field(repr=False, default=None)
    counts: np.ndarray = field(repr=False, default=None)
    model: np.ndarray = field(repr=False, default=None)


def fit_peak(energy, E0, half=25.0, bw=1.0, sigma0=2.5):
    """Binned Poisson fit of Gaussian + linear background in [E0-half, E0+half]."""
    edges = np.arange(E0 - half, E0 + half + bw / 2, bw)
    c = 0.5 * (edges[1:] + edges[:-1])
    n, _ = np.histogram(energy, edges)

    def expected(N, mu, sig, b0, b1):
        return N * _gauss_bins(edges, mu, sig) + bw * np.clip(b0 + b1 * (c - E0), 1e-9, None)

    def cost(N, mu, sig, b0, b1):
        m = expected(N, mu, sig, b0, b1)
        return 2 * np.sum(m - n * np.log(m))

    side = max(np.mean(np.r_[n[:8], n[-8:]]), 0.1) / bw
    m = Minuit(cost, N=max(n.sum() - side * bw * len(n), 3), mu=E0, sig=sigma0, b0=side, b1=0)
    m.errordef = Minuit.LEAST_SQUARES
    m.limits["N"] = (0, None)
    m.limits["sig"] = (0.3, 15)
    m.limits["mu"] = (E0 - 10, E0 + 10)
    m.migrad()
    m.hesse()
    v, e = m.values, m.errors
    return PeakFit(E0, v["mu"], e["mu"], v["sig"], e["sig"], v["N"], e["N"], m.valid,
                   edges, n, expected(*m.values))


def passfail_acceptance(energy, score, threshold, E0, half=30.0, bw=1.0):
    """Fraction of the *net peak* at E0 that passes ``score >= threshold``.

    Pass and fail spectra are fitted jointly with a shared Gaussian (mu, sigma), separate peak
    yields, and separate linear backgrounds, so the continuum under the peak is subtracted
    in each subsample.  Returns (acceptance, uncertainty, info).
    """
    edges = np.arange(E0 - half, E0 + half + bw / 2, bw)
    c = 0.5 * (edges[1:] + edges[:-1])
    n1, _ = np.histogram(energy[score >= threshold], edges)
    n0, _ = np.histogram(energy[score < threshold], edges)

    def cost(Np, Nf, mu, sig, bp, sp, bf, sf):
        g = _gauss_bins(edges, mu, sig)
        m1 = Np * g + bw * np.clip(bp + sp * (c - E0), 1e-9, None)
        m0 = Nf * g + bw * np.clip(bf + sf * (c - E0), 1e-9, None)
        return 2 * (np.sum(m1 - n1 * np.log(m1)) + np.sum(m0 - n0 * np.log(m0)))

    side = lambda n: max(np.mean(np.r_[n[:10], n[-10:]]), 0.05) / bw
    m = Minuit(cost, Np=max(n1.sum() / 2, 1), Nf=max(n0.sum() / 2, 1), mu=E0, sig=2.5,
               bp=side(n1), sp=0, bf=side(n0), sf=0)
    m.errordef = Minuit.LEAST_SQUARES
    for p in ("Np", "Nf"):
        m.limits[p] = (0, None)
    m.limits["sig"] = (0.5, 10)
    m.limits["mu"] = (E0 - 8, E0 + 8)
    m.migrad()
    m.hesse()
    Np, Nf = m.values["Np"], m.values["Nf"]
    cov = np.array(m.covariance)[:2, :2]
    acc = Np / (Np + Nf)
    grad = np.array([Nf, -Np]) / (Np + Nf) ** 2
    err = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
    # A yield on its boundary (0 or 100% acceptance) has no Gaussian error; use the
    # binomial (Clopper-Pearson-like, 1 sigma) width of an all-or-nothing outcome instead.
    n_tot = Np + Nf
    if err == 0 or not np.isfinite(err):
        err = 1.0 - 0.3173 ** (1.0 / max(n_tot, 1))
    return acc, err, dict(Np=Np, Nf=Nf, mu=m.values["mu"], sigma=m.values["sig"], valid=m.valid)


# --------------------------------------------------------------------------------------------
# Energy scale and resolution at Q_bb
# --------------------------------------------------------------------------------------------
@dataclass
class EnergyModel:
    lines: np.ndarray
    fits: list
    lin: np.ndarray        # mu_reco = lin[0] + lin[1] * E_true
    lin_cov: np.ndarray
    res: np.ndarray        # sigma^2 = res[0] + res[1] * E + res[2] * E^2
    res_cov: np.ndarray
    res_used: np.ndarray = None

    def mu(self, E):
        return self.lin[0] + self.lin[1] * E

    def mu_err(self, E):
        J = np.array([1.0, E])
        return float(np.sqrt(J @ self.lin_cov @ J))

    def sigma(self, E):
        return float(np.sqrt(self.res[0] + self.res[1] * E + self.res[2] * E**2))

    def sigma_err(self, E):
        s = self.sigma(E)
        J = np.array([1.0, E, E**2]) / (2 * s)
        return float(np.sqrt(J @ self.res_cov @ J))


def _wls(x, y, yerr, design):
    X = design(x)
    W = np.diag(1 / yerr**2)
    cov = np.linalg.inv(X.T @ W @ X)
    beta = cov @ X.T @ W @ y
    chi2 = float(np.sum(((y - X @ beta) / yerr) ** 2))
    dof = len(y) - X.shape[1]
    # Inflate errors when the points scatter more than their errors (PDG scale factor).
    if dof > 0 and chi2 / dof > 1:
        cov = cov * chi2 / dof
    return beta, cov, chi2, dof


def energy_model(energy, lines=CAL_LINES, exclude_width=("Tl-208 SEP 2103.5", "Bi-212 1620.5")):
    """Fit calibration peaks, then a linear scale and a sigma^2 = a + b E + c E^2 resolution
    curve (electronic noise + Fano/charge statistics + a term proportional to energy, the usual
    form for Ge detectors).  The SEP is Doppler broadened and the 1620.5 keV line has too few
    events (and sits on the DEP shoulder) for a stable width, so both are excluded from the
    width fit; every line is used for the energy scale."""
    fits, E_true = [], []
    for name, E0 in lines.items():
        f = fit_peak(energy, E0, half=20 if E0 < 1000 else 30)
        fits.append((name, f))
        E_true.append(E0)
    E_true = np.array(E_true)
    mu = np.array([f.mu for _, f in fits])
    mu_err = np.array([f.mu_err for _, f in fits])
    lin, lin_cov, _, _ = _wls(E_true, mu, mu_err, lambda x: np.c_[np.ones_like(x), x])
    use = np.array([(name not in exclude_width) and f.valid and f.sigma_err < 0.5 * f.sigma
                    for name, f in fits])
    s = np.array([f.sigma for _, f in fits])
    s_err = np.array([f.sigma_err for _, f in fits])
    res, res_cov, _, _ = _wls(E_true[use], s[use] ** 2, 2 * s[use] * s_err[use],
                              lambda x: np.c_[np.ones_like(x), x, x**2])
    return EnergyModel(E_true, fits, lin, lin_cov, res, res_cov, use)


# --------------------------------------------------------------------------------------------
# Template fit of the Target cohort
# --------------------------------------------------------------------------------------------
def make_edges(lo=100.0, hi=3000.0, coarse=10.0, fine=2.0, roi=(1950.0, 2130.0)):
    """Coarse bins outside the region around Q_bb, fine bins inside it."""
    a = np.arange(lo, roi[0], coarse)
    b = np.arange(roi[0], roi[1], fine)
    c = np.arange(roi[1], hi + coarse / 2, coarse)
    return np.unique(np.r_[a, b, c])


@dataclass
class FitSetup:
    edges: np.ndarray
    n_target: np.ndarray            # observed Target counts per bin (one or more categories)
    templates: dict                 # X -> raw template counts per bin (same shape as n_target)
    n_ref: dict                     # X -> number of events in reference cohort X
    signal_pdf: np.ndarray          # signal bin probabilities (same shape as n_target)
    priors: dict                    # X -> (mean, sigma) Gaussian constraint on theta_X
    eff: dict = field(default_factory=dict)  # X -> fraction of cohort in window per category
    raw: dict = field(default_factory=dict)  # X -> raw (unsmoothed) template counts
    tvar: dict = field(default_factory=dict)  # X -> template variance per bin (for Barlow-Beeston)
    smooth: dict = None             # ROI smoothing config (None = raw histograms everywhere)
    nseg: int = 1                   # number of concatenated categories (pass / pass+fail)

    @property
    def components(self):
        return list(self.templates)


def smooth_segment(counts, edges, roi, sep_mu, sep_sig):
    """Replace the template counts inside ``roi`` by a binned Poisson fit of a linear continuum
    plus the 2103.5 keV single-escape peak (fixed position and width from the calibration).

    The reference cohorts have only a handful of events per 2 keV bin around Q_bb after the cut.
    Using those spiky histograms directly lets the narrow signal Gaussian absorb downward template
    fluctuations, which biases theta_NLDBD upward by about 0.3-0.6 events (see the toy studies). Near
    Q_bb the background is a smooth Compton continuum, so a smooth model removes that noise.
    """
    counts = np.asarray(counts, float)
    lo = np.searchsorted(edges, roi[0]); hi = np.searchsorted(edges, roi[1])
    e = edges[lo:hi + 1]; n = counts[lo:hi]; c = 0.5 * (e[1:] + e[:-1]); w = np.diff(e)
    x0 = 0.5 * (roi[0] + roi[1])
    g = _gauss_bins(e, sep_mu, sep_sig)

    def model(b0, b1, A):
        return np.clip(w * (b0 + b1 * (c - x0)), 1e-9, None) + A * g

    def cost(b0, b1, A):
        m = model(b0, b1, A)
        return 2 * np.sum(m - n * np.log(m))

    m = Minuit(cost, b0=max(n.sum(), 0.5) / w.sum(), b1=0.0, A=0.0)
    m.errordef = Minuit.LEAST_SQUARES
    m.limits["A"] = (0, None)
    m.print_level = 0
    m.migrad()
    out = counts.copy()
    out[lo:hi] = model(*m.values)
    return out


def _apply_smoothing(arr, edges, nseg, cfg):
    if cfg is None:
        return arr
    nb = len(edges) - 1
    return np.concatenate([smooth_segment(arr[k * nb:(k + 1) * nb], edges, **cfg) for k in range(nseg)])


def _roi_mask(edges, nseg, cfg):
    nb = len(edges) - 1
    c = 0.5 * (edges[1:] + edges[:-1])
    m = np.zeros(nb, bool) if cfg is None else (c > cfg["roi"][0]) & (c < cfg["roi"][1])
    return np.tile(m, nseg)


def build_setup(data, threshold, emodel, tpr, edges=None, categories=("pass",),
                E_sig=Q_BB, smooth_roi=(1950.0, 2130.0)):
    """Histogram Target and the A/B/C templates after the cut (category 'pass') and, optionally,
    for the failing events too (category 'fail'), concatenated along the bin axis.

    With ``smooth_roi`` (default) the A/B/C templates inside that energy range are replaced by
    smooth fits (see :func:`smooth_segment`); pass ``smooth_roi=None`` for raw histograms."""
    edges = make_edges() if edges is None else edges
    mu, sig = emodel.mu(E_sig), emodel.sigma(E_sig)
    g = _gauss_bins(edges, mu, sig)

    def hist(name, cat):
        s, e = data[name]
        sel = s >= threshold if cat == "pass" else s < threshold
        return np.histogram(e[sel], edges)[0].astype(float)

    n_target = np.concatenate([hist("Target", c) for c in categories])
    templates = {X: np.concatenate([hist(X, c) for c in categories]) for X in ("A", "B", "C")}
    sig_frac = {"pass": tpr, "fail": 1 - tpr}
    signal_pdf = np.concatenate([sig_frac[c] * g for c in categories])
    n_ref = {X: len(data[X][0]) for X in ("A", "B", "C")}
    nseg = len(categories)
    cfg = None
    if smooth_roi is not None:
        sep = dict(emodel.fits)["Tl-208 SEP 2103.5"]
        cfg = dict(roi=tuple(smooth_roi), sep_mu=sep.mu, sep_sig=sep.sigma)
    setup = FitSetup(edges, n_target, {}, n_ref, signal_pdf, dict(CALIBRATION_PRIORS),
                     smooth=cfg, nseg=nseg)
    _set_templates(setup, templates)
    setup.eff = {X: templates[X].sum() / n_ref[X] for X in templates}
    setup.eff["S"] = signal_pdf.sum()
    return setup


def _set_templates(setup, raw):
    """Store raw templates, the (optionally ROI-smoothed) templates used in the fit, and the
    Barlow-Beeston variance: raw counts outside the ROI, none inside the smoothed ROI (where the
    template is a fit with only a few parameters, not a per-bin count)."""
    roi = _roi_mask(setup.edges, setup.nseg, setup.smooth)
    setup.raw = {X: np.asarray(t, float) for X, t in raw.items()}
    setup.templates = {X: _apply_smoothing(t, setup.edges, setup.nseg, setup.smooth)
                       for X, t in setup.raw.items()}
    setup.tvar = {X: np.where(roi, 0.0, t) for X, t in setup.raw.items()}


def expected_counts(setup, thetaA, thetaB, thetaC, thetaS):
    """Expected Target counts per bin: sum_X theta_X * (template_X / N_ref_X) + theta_S * pdf_S."""
    th = {"A": thetaA, "B": thetaB, "C": thetaC}
    mu = thetaS * setup.signal_pdf
    for X, t in setup.templates.items():
        mu = mu + th[X] * t / setup.n_ref[X]
    return mu


def make_cost(setup, use_priors=True, barlow_beeston=True):
    """-2 ln L for the Target histogram.

    With ``barlow_beeston`` the finite size of the A/B/C reference cohorts is treated with the
    Barlow-Beeston-lite approximation (one scaling nuisance per bin, profiled analytically):
    the bin expectation mu_i has a relative template variance
    v_i = sum_X (theta_X/N_X)^2 t_Xi / mu_i^2, and the per-bin likelihood becomes
    Poisson(n | mu * beta) x Gaussian(beta | 1, v) with beta profiled in closed form.
    """
    n = setup.n_target
    nz = n > 0

    def cost(thetaA, thetaB, thetaC, thetaS):
        th = {"A": thetaA, "B": thetaB, "C": thetaC}
        mu = expected_counts(setup, thetaA, thetaB, thetaC, thetaS)
        mu = np.clip(mu, 1e-12, None)
        if barlow_beeston:
            var = np.zeros_like(mu)
            for X, t in (setup.tvar or setup.templates).items():
                var += (th[X] / setup.n_ref[X]) ** 2 * t
            v = var / mu**2
            # closed-form profile of beta: v beta^2 + (mu v - v... ) -> solve
            # d/dbeta [mu beta - n ln(mu beta) + (beta-1)^2/(2v)] = 0
            # => beta^2 + (mu v - 1) beta - n v = 0
            bq = mu * v - 1
            beta = np.where(v > 0, 0.5 * (-bq + np.sqrt(bq**2 + 4 * v * n)), 1.0)
            beta = np.clip(beta, 1e-12, None)
            m = mu * beta
            c = 2 * np.sum(m - n + np.where(nz, n * np.log(np.where(nz, n, 1) / m), 0.0))
            c += np.sum(np.where(v > 0, (beta - 1) ** 2 / np.where(v > 0, v, 1), 0.0))
        else:
            c = 2 * np.sum(mu - n + np.where(nz, n * np.log(np.where(nz, n, 1) / mu), 0.0))
        if use_priors:
            for X, (m0, s0) in setup.priors.items():
                c += ((th[X] - m0) / s0) ** 2
        return c

    return cost


def fit(setup, thetaS=None, use_priors=True, barlow_beeston=True, start=None, minos=False):
    """Maximum-likelihood fit (thetaS >= 0).  If ``thetaS`` is given it is fixed (for profiling)."""
    cost = make_cost(setup, use_priors, barlow_beeston)
    tot = setup.n_target.sum()
    start = start or dict(thetaA=1350.0, thetaB=770.0,
                          thetaC=max(tot / max(setup.eff["C"], 1e-3) * 0.3, 10.0),
                          thetaS=5.0 if thetaS is None else thetaS)
    m = Minuit(cost, **start)
    m.errordef = Minuit.LEAST_SQUARES
    for p in ("thetaA", "thetaB", "thetaC"):
        m.limits[p] = (0, None)
    m.limits["thetaS"] = (0, None)
    if thetaS is not None:
        m.values["thetaS"] = thetaS
        m.fixed["thetaS"] = True
    m.migrad(ncall=20000)
    if not m.valid:
        m.simplex().migrad()
    if thetaS is None:
        m.hesse()
        if minos:
            try:
                m.minos("thetaS")
            except Exception:
                pass
    return m


def profile_scan(setup, grid, **kw):
    """Profile -2 ln L as a function of thetaS on ``grid``; returns (grid, delta) with delta >= 0."""
    best = fit(setup, **kw)
    start = {k: best.values[k] for k in ("thetaA", "thetaB", "thetaC", "thetaS")}
    vals = []
    for s in grid:
        start["thetaS"] = s
        m = fit(setup, thetaS=s, start=dict(start), **kw)
        vals.append(m.fval)
        start = {k: m.values[k] for k in ("thetaA", "thetaB", "thetaC")} | {"thetaS": s}
    vals = np.array(vals)
    return grid, vals - min(vals.min(), best.fval), best


def upper_limit_profile(setup, cl=0.90, smax=None, crit=None, **kw):
    """One-sided profile-likelihood upper limit (Wilks with the thetaS >= 0 boundary):
    the largest thetaS above the best fit where -2 Delta ln L <= z_{cl}^2 (1.64 for 90%).

    ``crit`` overrides the threshold on -2 Delta ln L, e.g. 2.71 = chi2_1(0.90) for the upper edge
    of a two-sided 90% interval (the same as a one-sided 95% limit)."""
    best = fit(setup, **kw)
    s_hat = best.values["thetaS"]
    crit = norm.ppf(cl) ** 2 if crit is None else crit
    cost = make_cost(setup, kw.get("use_priors", True), kw.get("barlow_beeston", True))
    start = {k: best.values[k] for k in ("thetaA", "thetaB", "thetaC")}

    def delta(s):
        m = fit(setup, thetaS=s, start=dict(start, thetaS=s), **kw)
        return m.fval - best.fval

    lo, hi = s_hat, max(s_hat + 5, 5.0) if smax is None else smax
    while delta(hi) < crit:
        lo, hi = hi, hi * 2
    for _ in range(40):  # bisection
        mid = 0.5 * (lo + hi)
        if delta(mid) < crit:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-3:
            break
    return 0.5 * (lo + hi), best


# --------------------------------------------------------------------------------------------
# Bayesian analysis (emcee)
# --------------------------------------------------------------------------------------------
def log_posterior(setup, use_priors=True, barlow_beeston=True):
    """Flat priors on thetaC >= 0 and thetaS >= 0; Gaussian calibration priors on thetaA,
    thetaB (inside ``make_cost``) truncated at zero."""
    cost = make_cost(setup, use_priors, barlow_beeston)

    def logp(theta):
        if np.any(np.asarray(theta) < 0):
            return -np.inf
        return -0.5 * cost(*theta)

    return logp


def sample_posterior(setup, best, nwalkers=32, nsteps=6000, burn=1000, seed=1, **kw):
    import emcee

    rng = np.random.default_rng(seed)
    x0 = np.array([best.values[k] for k in ("thetaA", "thetaB", "thetaC", "thetaS")])
    x0[3] = max(x0[3], 1.0)
    scale = np.array([30.0, 30.0, 20.0, 1.0])
    p0 = np.abs(x0 + scale * rng.normal(size=(nwalkers, 4)))
    sampler = emcee.EnsembleSampler(nwalkers, 4, log_posterior(setup, **kw))
    sampler.random_state = np.random.RandomState(seed).get_state()  # reproducible chains
    sampler.run_mcmc(p0, nsteps, progress=False)
    chain = sampler.get_chain(discard=burn, flat=True)
    try:
        tau = sampler.get_autocorr_time(discard=burn, quiet=True)
    except Exception:
        tau = np.full(4, np.nan)
    return chain, tau, sampler.acceptance_fraction.mean()


# --------------------------------------------------------------------------------------------
# Toy Monte Carlo for the sensitivity
# --------------------------------------------------------------------------------------------
def toy_setup(setup, theta, rng, resample_templates=True):
    """Pseudo-experiment: Poisson-fluctuate the Target expectation at ``theta`` and, optionally,
    the reference templates (so the template uncertainty enters the toys too)."""
    toy = FitSetup(setup.edges, None, {}, dict(setup.n_ref), setup.signal_pdf,
                   dict(setup.priors), dict(setup.eff), smooth=setup.smooth, nseg=setup.nseg)
    # The true expectation uses the original (smoothed) templates.  The fit sees templates
    # re-sampled from the raw reference histograms and then re-smoothed, as for the real data.
    toy.n_target = rng.poisson(expected_counts(setup, *theta)).astype(float)
    if resample_templates:
        _set_templates(toy, {X: rng.poisson(t).astype(float) for X, t in setup.raw.items()})
    else:
        toy.raw, toy.templates, toy.tvar = dict(setup.raw), dict(setup.templates), dict(setup.tvar)
    # Calibration priors are themselves measurements: fluctuate their central values.
    toy.priors = {X: (rng.normal(theta["ABC".index(X)], s0), s0)
                  for X, (m0, s0) in setup.priors.items()}
    return toy


def asimov_setup(setup, theta):
    """Asimov dataset: Target counts set to their expectation (no fluctuations)."""
    a = FitSetup(setup.edges, expected_counts(setup, *theta), dict(setup.templates),
                 dict(setup.n_ref), setup.signal_pdf, dict(setup.priors), dict(setup.eff),
                 dict(setup.raw), dict(setup.tvar), setup.smooth, setup.nseg)
    a.priors = {X: (theta["ABC".index(X)], s0) for X, (m0, s0) in setup.priors.items()}
    return a


def injection_test(setup, theta_bkg, n_inject, ntoys=300, seed=11, **kw):
    """Fit toys generated with thetaS = n_inject; returns fitted thetaS values (bias/linearity)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(ntoys):
        toy = toy_setup(setup, (*theta_bkg, float(n_inject)), rng)
        m = fit(toy, **kw)
        out.append(m.values["thetaS"])
    return np.array(out)


def sensitivity(setup, theta_bkg, ntoys=500, seed=7, cl=0.90, crit=None, **kw):
    """Profile upper limits (see :func:`upper_limit_profile`) for background-only toys; their median
    is the sensitivity."""
    rng = np.random.default_rng(seed)
    uls = []
    for _ in range(ntoys):
        toy = toy_setup(setup, (*theta_bkg, 0.0), rng)
        try:
            ul, _ = upper_limit_profile(toy, cl=cl, crit=crit, **kw)
            uls.append(ul)
        except Exception:
            continue
    return np.array(uls)
