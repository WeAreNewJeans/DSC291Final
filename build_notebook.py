"""Generate final_analysis.ipynb from the cell sources below (keeps the notebook diff-friendly).

Run:  python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace final_analysis.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# DSC 291 Final Project — MJD data release analysis: search for NLDBD in the Target cohort

Inputs (in `data/`):

* `final_project_predictions.npy` — shape `(2, 35000)`, our group's evaluated midterm submission
  (2026-11-03), in the original waveform order. **Row 0** is the classification score; **row 1** is the
  reconstructed energy in keV. Both rows come from the same evaluated submission.
  * Row 0 (receiver operating characteristic area under the curve, ROC AUC 0.971344): weighted-logit ensemble of five gradient-boosted tree models on
    pulse-shape features. Code and saved models are in `midterm_model/`.
  * Row 1 (root mean squared error, RMSE 5.12987 keV): pole-zero-corrected charge times a gain predicted by gradient-boosted
    trees, with separate regressors for four gain groups. Code and saved models are also in `midterm_model/`.
* `final_cohort_indices.npz` — zero-based event indices for disjoint cohorts `A`, `B`, `C`, `Target` (12,000, 12,000, 5,000, 3,026). The 2,974 other predictions are not assigned to these cohorts.

Conventions: $\theta_X$ is the expected number of Target events from component $X$ **before** the
score cut, over the full energy range. $\varepsilon_X$ is the fraction of component $X$ that passes
the cut and lands in the fit window; the expected post-cut yield in the window is
$\theta_X\varepsilon_X$. All numerical work lives in `mjd_analysis.py`; this notebook orchestrates
and plots.
""")

code(r"""
import os, time, warnings
import numpy as np
import matplotlib.pyplot as plt
import mjd_analysis as M

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})
os.makedirs("figures", exist_ok=True)
save = lambda name: plt.savefig(f"figures/{name}.pdf", bbox_inches="tight")

COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "Target": "k", "S": "#d62728"}
data = M.load()
for k, (s, e) in data.items():
    print(f"{k:6s} n={len(s):6d}  score mean {s.mean():.3f}  energy median {np.median(e):7.1f} keV")
NTOYS = 1000  # pseudo-experiments for sensitivity / bias studies
""")

# ------------------------------------------------------------------------------------------ 1
md(r"""
## 1. Reconstructed energy spectra (pre-cut)

A and B are dominated by the $^{228}$Th calibration chain (238.6, 583.2, 727.3, 860.6, 1592.5 DEP,
1620.5, 2103.5 SEP and 2614.5 keV lines). C has a broad excess between ~1.8 and 2.6 MeV and a strong
2614.5 keV line. Target is the mixture we want to decompose.
""")
code(r"""
edges = np.arange(0, 3205, 10)
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for k in ("A", "B", "C", "Target"):
    e = data[k][1]
    axes[0].hist(e, edges, histtype="step", color=COLORS[k], label=f"{k} (n={len(e)})")
    axes[1].hist(e, edges, histtype="step", color=COLORS[k], density=True)
for ax in axes:
    ax.set_yscale("log")
    for name, E0 in M.CAL_LINES.items():
        ax.axvline(E0, color="gray", lw=0.6, ls=":")
    ax.axvline(M.Q_BB, color=COLORS["S"], lw=1, ls="--")
axes[0].set_ylabel("counts / 10 keV"); axes[1].set_ylabel("normalized density / keV")
axes[1].set_xlabel("reconstructed energy [keV]"); axes[0].legend(ncol=2)
axes[0].set_title("Pre-cut spectra (dotted: $^{228}$Th lines; dashed: $Q_{\\beta\\beta}$ = 2039 keV)")
save("spectra_precut"); plt.show()
""")

# ------------------------------------------------------------------------------------------ 2-3
md(r"""
## 2–3. Score threshold from the DEP (1592.5 keV, signal-like) and false-positive rate from the SEP (2103.5 keV, background-like)

The double-escape peak (DEP) in A (pair production with both annihilation photons escaping) is dominated by single-site,
NLDBD-like events; the single-escape peak (SEP) in B (one escaping photon) by multi-site events. For each threshold $t$ we
fit the pass and fail spectra **jointly** around the peak (shared Gaussian mean and width, separate
peak yields, separate linear continua). This subtracts the Compton continuum under each peak, so
$\mathrm{TPR}(t)=N^{\rm DEP}_{\rm pass}/(N^{\rm DEP}_{\rm pass}+N^{\rm DEP}_{\rm fail})$ and
$\mathrm{FPR}(t)$ for the SEP are net-peak quantities, not raw window counts.

**Threshold rule:** choose the threshold whose DEP acceptance is closest to 90%, the standard working
point for MJD-style pulse-shape cuts. The rule uses only cohort A; no Target event enters it. The
analysis as a whole was not blind: we looked at Target spectra while developing it. The peak-fit errors are approximate standard errors, not bounded confidence intervals. Local non-monotonicity in the peak-based ROC can arise from separate fits to finite samples. DEP acceptance is a proxy for the NLDBD selection efficiency.
""")
code(r"""
sA, eA = data["A"]; sB, eB = data["B"]
ts = np.round(np.arange(0.30, 0.951, 0.01), 2)
scan = np.array([[t, *M.passfail_acceptance(eA, sA, t, 1592.5)[:2],
                  *M.passfail_acceptance(eB, sB, t, 2103.5)[:2]] for t in ts])
THRESH = float(ts[np.argmin(np.abs(scan[:, 1] - 0.90))])
TPR, TPR_ERR, dep_info = M.passfail_acceptance(eA, sA, THRESH, 1592.5)
FPR, FPR_ERR, sep_info = M.passfail_acceptance(eB, sB, THRESH, 2103.5)
n_sep = sep_info["Np"] + sep_info["Nf"]
# With ~0 SEP events passing, quote a one-sided 90% CL Poisson-binomial bound as well.
FPR_UL90 = 1 - 0.10 ** (1 / n_sep) if sep_info["Np"] < 0.5 else np.nan
print(f"Chosen threshold t* = {THRESH:.2f}")
print(f"TPR (DEP, A) = {TPR:.3f} +/- {TPR_ERR:.3f}   [net DEP: {dep_info['Np']:.1f} pass / {dep_info['Np']+dep_info['Nf']:.1f} total]")
print(f"FPR (SEP, B) = {FPR:.4f} +/- {FPR_ERR:.4f}   [net SEP: {sep_info['Np']:.1f} pass / {n_sep:.1f} total]"
      + (f";  90% CL upper limit {FPR_UL90:.3f}" if np.isfinite(FPR_UL90) else ""))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].errorbar(scan[:, 0], scan[:, 1], scan[:, 2], fmt=".", color=COLORS["A"], label="TPR: DEP 1592.5 keV (A)")
ax[0].errorbar(scan[:, 0], scan[:, 3], scan[:, 4], fmt=".", color=COLORS["B"], label="FPR: SEP 2103.5 keV (B)")
ax[0].axvline(THRESH, color="k", ls="--", lw=1); ax[0].axhline(0.9, color="gray", ls=":", lw=1)
ax[0].set_xlabel("score threshold $t$"); ax[0].set_ylabel("net-peak acceptance"); ax[0].legend()
ax[0].set_ylim(-0.05, 1.08)
ax[1].plot(scan[:, 3], scan[:, 1], ".-", color="k")
ax[1].plot(FPR, TPR, "o", color=COLORS["S"], label=f"$t^*$={THRESH:.2f}")
ax[1].set_xlabel("FPR (SEP)"); ax[1].set_ylabel("TPR (DEP)"); ax[1].set_title("Peak-based ROC"); ax[1].legend()
save("threshold_scan"); plt.show()
""")
code(r"""
# Visual check of the pass/fail peak fits at the chosen threshold.
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, (e, s, E0, name) in zip(ax, [(eA, sA, 1592.5, "DEP in A"), (eB, sB, 2103.5, "SEP in B")]):
    ed = np.arange(E0 - 30, E0 + 31, 1.0)
    a.hist(e[s >= THRESH], ed, histtype="step", color="tab:green", label="pass")
    a.hist(e[s < THRESH], ed, histtype="step", color="tab:red", label="fail")
    a.set_title(f"{name}, t = {THRESH:.2f}"); a.set_xlabel("energy [keV]"); a.legend()
save("dep_sep_passfail"); plt.show()
""")

# ------------------------------------------------------------------------------------------ 4
md(r"""
## 4. Signal PDF at 2039 keV from the energy calibration

We fit each calibration line in the pre-cut combined A+B spectrum with a Gaussian plus a linear background
(binned Poisson likelihood). Then:

* **Energy scale:** $\mu_{\rm reco}=a+bE$, a weighted fit over all lines.
* **Resolution:** $\sigma^2(E)=c_0+c_1E+c_2E^2$ (electronic noise, charge statistics, and a term
  proportional to energy), fitted to lines with stable widths. The SEP is Doppler broadened and the
  1620.5 keV line is too weak (and sits on the DEP shoulder), so both are excluded from the width
  fit but kept for the scale.

The selected signal PDF is approximated by a Gaussian with $\mu(Q_{\beta\beta})$ and $\sigma(Q_{\beta\beta})$. In each weighted calibration fit, the coefficient covariance is scaled by $\chi^2/\mathrm{dof}$ when the ratio exceeds one and dof is positive.
""")
code(r"""
emodel = M.energy_model(np.r_[eA, eB])
print(f"{'line':20s} {'mu_reco':>10s} {'sigma':>12s} {'N_peak':>8s}  width-fit")
for (name, f), used in zip(emodel.fits, emodel.res_used):
    print(f"{name:20s} {f.mu:8.2f}±{f.mu_err:4.2f} {f.sigma:6.2f}±{f.sigma_err:4.2f} {f.n_peak:8.0f}  {'yes' if used else 'no'}")
MU_S, MU_S_ERR = emodel.mu(M.Q_BB), emodel.mu_err(M.Q_BB)
SIG_S, SIG_S_ERR = emodel.sigma(M.Q_BB), emodel.sigma_err(M.Q_BB)
print(f"\nSignal PDF at Q_bb: mean {MU_S:.2f} ± {MU_S_ERR:.2f} keV, sigma {SIG_S:.2f} ± {SIG_S_ERR:.2f} keV "
      f"(FWHM {2.3548*SIG_S:.2f} keV)")

E = emodel.lines; Eg = np.linspace(100, 2800, 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mu = np.array([f.mu for _, f in emodel.fits]); mue = np.array([f.mu_err for _, f in emodel.fits])
ax[0].errorbar(E, mu - emodel.mu(E), mue, fmt="o", color="k")
ax[0].axhline(0, color="gray"); ax[0].axvline(M.Q_BB, color=COLORS["S"], ls="--")
ax[0].set_xlabel("true line energy [keV]"); ax[0].set_ylabel("$\\mu_{\\rm reco}$ − linear fit [keV]")
ax[0].set_title(f"scale: $\\mu$ = {emodel.lin[0]:.2f} + {emodel.lin[1]:.5f} E")
sg = np.array([f.sigma for _, f in emodel.fits]); sge = np.array([f.sigma_err for _, f in emodel.fits])
u = emodel.res_used
ax[1].errorbar(E[u], sg[u], sge[u], fmt="o", color="k", label="used in fit")
ax[1].errorbar(E[~u], sg[~u], sge[~u], fmt="o", mfc="white", color="gray", label="excluded")
ax[1].plot(Eg, [emodel.sigma(x) for x in Eg], color="tab:blue", label="$\\sqrt{c_0+c_1E+c_2E^2}$")
ax[1].errorbar([M.Q_BB], [SIG_S], [SIG_S_ERR], fmt="s", color=COLORS["S"], label="$Q_{\\beta\\beta}$ interpolation")
ax[1].set_xlabel("energy [keV]"); ax[1].set_ylabel("$\\sigma$ [keV]"); ax[1].legend(); ax[1].set_ylim(0, 6)
save("energy_calibration"); plt.show()
""")

# ------------------------------------------------------------------------------------------ 5
md(r"""
## 5. Apply the cut: energy PDFs for A, B, C and the Target histogram

Binning: 10 keV from 100 to 3000 keV, refined to 2 keV in 1950–2130 keV around $Q_{\beta\beta}$ so the
narrow signal is resolved. The A/B/C PDFs are the post-cut reference-cohort histograms, with one change.

**Smooth background model around $Q_{\beta\beta}$.** Each selected reference cohort has 0–6 events per 2 keV bin. Downward template fluctuations near the signal can increase the fitted yield. In 1950–2130 keV we replace raw counts by a binned Poisson fit of a linear continuum plus the SEP Gaussian (position and width fixed from calibration). Smoothing was introduced after a first fit to Target. Paired tests under a common smooth generating model give positive raw-minus-smooth shifts; they do not show universal bias removal. Outside this region we retain raw counts with Barlow–Beeston-lite penalties. The smoothed shape is fixed for the observed profile interval; reference fluctuations are propagated through the specified toy experiments.
""")
code(r"""
setup = M.build_setup(data, THRESH, emodel, TPR, categories=("pass",))
centers = 0.5 * (setup.edges[1:] + setup.edges[:-1]); widths = np.diff(setup.edges)
print("Fraction of each cohort passing the cut and inside the 100-3000 keV window (epsilon_X):")
for X in ("A", "B", "C"):
    print(f"  {X}: {setup.eff[X]:.4f}   (pass fraction overall {np.mean(data[X][0] >= THRESH):.4f})")
print(f"  NLDBD: {setup.eff['S']:.4f}  (= TPR x Gaussian window fraction)")
print(f"Target after cut: {int(setup.n_target.sum())} of {len(data['Target'][0])} events in window")

fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for X in ("A", "B", "C"):
    pdf = setup.templates[X] / setup.templates[X].sum() / widths
    ax[0].step(setup.edges[:-1], pdf, where="post", color=COLORS[X], label=f"{X} PDF (post-cut)")
g = setup.signal_pdf / setup.signal_pdf.sum() / widths
ax[0].step(setup.edges[:-1], g, where="post", color=COLORS["S"], label="NLDBD PDF")
ax[0].set_yscale("log"); ax[0].set_ylim(1e-6, 0.3); ax[0].set_ylabel("PDF [1/keV]"); ax[0].legend()
ax[1].errorbar(centers, setup.n_target / widths, np.sqrt(setup.n_target) / widths, fmt=".", color="k", ms=3,
               label="Target, post-cut")
ax[1].set_yscale("log"); ax[1].set_ylabel("counts / keV"); ax[1].set_xlabel("energy [keV]"); ax[1].legend()
save("pdfs_postcut"); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(13, 3.5), sharex=True)
roi = (centers > 1950) & (centers < 2130)
for a, X in zip(ax, ("A", "B", "C")):
    a.step(setup.edges[:-1][roi], setup.raw[X][roi], where="post", color=COLORS[X], alpha=0.6, label="raw template")
    a.plot(centers[roi], setup.templates[X][roi], color="k", label="smooth model")
    a.axvline(MU_S, color=COLORS["S"], ls="--", lw=1); a.set_title(f"{X}, post-cut, 2 keV bins")
    a.set_xlabel("energy [keV]")
ax[0].set_ylabel("events / bin"); ax[0].legend()
save("roi_templates"); plt.show()
""")

# ------------------------------------------------------------------------------------------ 6
md(r"""
## 6. Fit of the Target histogram

**Penalised likelihood (frequentist).** Let $t_{Xi}$ denote the raw selected count and $\widetilde t_{Xi}$ the template used in the fit (smoothed in the local region). For bin $i$,
$$\nu_i=\sum_{X\in\{A,B,C\}}\theta_X\frac{\widetilde t_{Xi}}{N_X}+\theta_{\rm S}\,\mathrm{TPR}\,g_i(\mu_S,\sigma_S),$$
where $N_X$ is the full reference cohort size and $g_i$ is the Gaussian bin probability. Raw cut-and-window efficiencies are $\sum_i t_{Xi}/N_X$; smoothing can change the template integral slightly, with no subsequent renormalisation. The parameters are pre-cut expected yields.

Define $u_{Xi}=t_{Xi}$ outside the smoothed region and zero inside it, and $v_i=\sum_X(\theta_X/N_X)^2u_{Xi}/\nu_i^2$. The objective is
$$-2\ln L=2\sum_i\Big[\nu_i\beta_i-n_i+n_i\ln\frac{n_i}{\nu_i\beta_i}\Big]+\sum_{i:v_i>0}\frac{(\beta_i-1)^2}{v_i}+\Big(\frac{\theta_A-1350}{100}\Big)^2+\Big(\frac{\theta_B-770}{270}\Big)^2.$$
For $v_i>0$, the bin scale $\beta_i$ is profiled using the nonnegative root of $\beta_i^2+(\nu_i v_i-1)\beta_i-n_i v_i=0$; otherwise it is one. The implementation floors $\nu_i$ and $\beta_i$ at $10^{-12}$ and uses zero for the log term if $n_i=0$. The objective is not a fully normalised joint density with parameter-dependent variance. All four yields are nonnegative; A/B have Gaussian calibration constraints.

The GOF statistic is the maximum absolute cumulative residual $\max_j|\sum_{i\le j}(n_i-\nu_i)|$, using unscaled predictions and the same definition on the observed data and each refitted toy. The plotted residuals are $(n_i-\nu_i)/\sqrt{\max(\nu_i,10^{-3})}$. Figure legends round fitted values; the precise result is reported in the numerical table.
""")
code(r"""
best = M.fit(setup, minos=True)
pars = ("thetaA", "thetaB", "thetaC", "thetaS")
print(f"valid={best.valid}  -2lnL={best.fval:.2f}  bins={len(setup.n_target)}")
for p in pars:
    line = f"{p:7s} = {best.values[p]:8.2f} ± {best.errors[p]:6.2f}"
    if p == "thetaS" and "thetaS" in best.merrors:
        me = best.merrors["thetaS"]; line += f"   (MINOS {me.lower:+.2f} / {me.upper:+.2f})"
    print(line)
TH = {p: best.values[p] for p in pars}
COV = np.array(best.covariance)
print(f"Sum of pre-cut contributions: {sum(TH.values()):.0f} ± {np.sqrt(COV.sum()):.0f} with the full covariance "
      f"(± {np.sqrt(np.trace(COV)):.0f} if correlations are ignored); Target has {len(data['Target'][0])} events")
corr = np.array(best.covariance.correlation()); print("correlation matrix:\n", np.round(corr, 2))

# Broad spectral GOF: all bins, no division by zero or bin masking.
def cumulative_residual(st, th):
    mu = M.expected_counts(st, *th)
    return np.max(np.abs(np.cumsum(st.n_target - mu)))
C_obs = cumulative_residual(setup, tuple(TH.values()))
rng = np.random.default_rng(3)
C_toys = []
for _ in range(500):
    toy = M.toy_setup(setup, tuple(TH.values()), rng)
    m = M.fit(toy)
    if not m.valid:
        raise RuntimeError("Invalid GOF toy fit; investigate before reporting a p-value")
    C_toys.append(cumulative_residual(toy, tuple(m.values[p] for p in pars)))
GOF_P = np.mean(np.array(C_toys) >= C_obs)
print(f"Full-window cumulative residual: {C_obs:.2f} events; {sum(np.array(C_toys) >= C_obs)}/500 toys, p={GOF_P:.3f}")
print("This checks broad spectral discrepancies, not individual sparse bins.")
""")
code(r"""
def stack_plot(st, th, fname, xlim=None, title=""):
    widths = np.diff(st.edges); c = 0.5 * (st.edges[1:] + st.edges[:-1])
    parts = {X: th[f"theta{X}"] * st.templates[X] / st.n_ref[X] for X in ("A", "B", "C")}
    parts["S"] = th["thetaS"] * st.signal_pdf
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    bottom = np.zeros_like(c)
    for X, lab in [("A", "A"), ("B", "B"), ("C", "C"), ("S", "NLDBD")]:
        a0.bar(st.edges[:-1], parts[X] / widths, widths, bottom=bottom, align="edge", color=COLORS[X],
               alpha=0.6, label=f"{lab}: $\\theta$={th['theta'+X]:.1f}")
        bottom += parts[X] / widths
    n = st.n_target
    a0.errorbar(c, n / widths, np.sqrt(n) / widths, fmt="o", ms=3, color="k", label="Target (post-cut)")
    tot = sum(parts.values())
    a1.errorbar(c, (n - tot) / np.sqrt(np.maximum(tot, 1e-3)), 1, fmt="o", ms=2, color="k")
    a1.axhline(0, color="gray"); a1.set_ylabel("pull"); a1.set_xlabel("energy [keV]"); a1.set_ylim(-4, 4)
    a0.set_ylabel("counts / keV"); a0.legend(fontsize=8); a0.set_title(title)
    if xlim:
        a0.set_xlim(*xlim); m = (c > xlim[0]) & (c < xlim[1])
        a0.set_ylim(0, 1.6 * max((n / widths)[m].max(), 0.5))
    else:
        a0.set_yscale("log")
    save(fname); plt.show()

stack_plot(setup, TH, "fit_full", title="Post-cut fit, full window")
stack_plot(setup, TH, "fit_roi", xlim=(1950, 2130), title="Post-cut fit, region around $Q_{\\beta\\beta}$")
""")
md(r"""
### Bayesian fit (MCMC with `emcee`)

The approximate posterior uses the profiled penalised likelihood (bin nuisances are not marginalised; the ROI shape is fixed). The A/B Gaussian penalties supply the truncated calibration priors once; C and signal have flat nonnegative priors. The 192,000 retained MCMC samples are correlated. Printed posterior intervals are credible intervals, not frequentist confidence intervals.
""")
code(r"""
t0 = time.time()
chain, tau, acc = M.sample_posterior(setup, best, nwalkers=32, nsteps=8000, burn=2000)
print(f"{len(chain)} samples, mean acceptance {acc:.2f}, autocorrelation times {np.round(tau, 1)}, {time.time()-t0:.0f}s")
names = ["$\\theta_A$", "$\\theta_B$", "$\\theta_C$", "$\\theta_{\\rm NLDBD}$"]
post = {}
for i, p in enumerate(pars):
    q16, q50, q84 = np.percentile(chain[:, i], [16, 50, 84])
    post[p] = (chain[:, i].mean(), q50, q16, q84)
    print(f"{p:7s} mean {chain[:, i].mean():8.2f}  median {q50:8.2f}  68% CI [{q16:.2f}, {q84:.2f}]")
S_MODE = None
h, ed = np.histogram(chain[:, 3], bins=np.arange(0, chain[:, 3].max() + 0.25, 0.25))
S_MODE = 0.5 * (ed[np.argmax(h)] + ed[np.argmax(h) + 1])
BAYES_UL = np.percentile(chain[:, 3], 90)
print(f"theta_NLDBD posterior mode {S_MODE:.2f};  90% credible upper limit {BAYES_UL:.2f}")

fig, axes = plt.subplots(4, 4, figsize=(9, 9))
for i in range(4):
    for j in range(4):
        a = axes[i, j]
        if j > i: a.axis("off"); continue
        if i == j:
            a.hist(chain[:, i], 60, histtype="step", color="k", density=True)
            if i == 3: a.axvline(BAYES_UL, color=COLORS["S"], ls="--")
        else:
            a.hist2d(chain[:, j], chain[:, i], 50, cmap="Greys")
        if i == 3: a.set_xlabel(names[j])
        if j == 0 and i > 0: a.set_ylabel(names[i])
plt.tight_layout(); save("posterior_corner"); plt.show()
""")

# ------------------------------------------------------------------------------------------ 7
md(r"""
## 7. 90% upper limit on $\theta_{\rm NLDBD}$

* **Frequentist:** nominal one-sided profile upper limit, above the best fit at
  $-2\ln\lambda=z_{0.90}^2\simeq1.64$, with
  $\lambda(\theta_S)=L(\theta_S,\hat{\hat{\boldsymbol\eta}}(\theta_S))/L(\hat\theta_S,\hat{\boldsymbol\eta})$. Double hats denote conditional optima; single hats global optima. The physical boundary $\theta_S\ge0$ is respected by profiling
  from the constrained best fit. The coverage of this construction is checked with toys below.
* **For comparison, $\Delta\chi^2=2.71$:** the same profile with threshold
  $\chi^2_1(0.90)=z_{0.95}^2=2.71$. Asymptotically this is the upper edge of a central 90% interval, i.e. a one-sided
  95% limit, so it is more conservative than the one-sided 90% limit above.
* **Approximate Bayesian:** the 90% quantile of the yield distribution from Section 6.
""")
code(r"""
FREQ_UL, _ = M.upper_limit_profile(setup)
grid = np.linspace(0, max(15, 1.5 * FREQ_UL), 61)
g, dll, _ = M.profile_scan(setup, grid)
UL_271, _ = M.upper_limit_profile(setup, crit=2.71)
print(f"Frequentist 90% CL upper limit: theta_NLDBD < {FREQ_UL:.2f}")
print(f"With the Delta chi2 = 2.71 threshold:  theta_NLDBD < {UL_271:.2f}")
print(f"Bayesian   90% credible limit: theta_NLDBD < {BAYES_UL:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(g, dll, color="k"); ax[0].axhline(M.norm.ppf(0.9) ** 2, color="gray", ls=":")
ax[0].axhline(2.71, color="gray", ls="-.", label=f"$\\Delta\\chi^2=2.71$: UL = {UL_271:.1f}")
ax[0].axvline(FREQ_UL, color=COLORS["S"], ls="--", label=f"90% CL UL = {FREQ_UL:.1f}")
ax[0].set_xlabel("$\\theta_{\\rm NLDBD}$"); ax[0].set_ylabel("$-2\\Delta\\ln L$ (profiled)"); ax[0].legend()
ax[0].set_ylim(0, 6)
ax[1].hist(chain[:, 3], np.arange(0, 25, 0.5), density=True, histtype="stepfilled", alpha=0.4, color=COLORS["S"])
ax[1].axvline(BAYES_UL, color=COLORS["S"], ls="--", label=f"90% credible UL = {BAYES_UL:.1f}")
ax[1].set_xlabel("$\\theta_{\\rm NLDBD}$"); ax[1].set_ylabel("posterior density"); ax[1].legend()
save("upper_limits"); plt.show()
""")

# ------------------------------------------------------------------------------------------ 8
md(r"""
## 8. Experimental sensitivity

The sensitivity is the **median nominal 90% profile upper limit under the background-only hypothesis**. We generate 1,000 pseudo-Target datasets by Poisson-fluctuating the bin means at the background-only best fit, independently Poisson-resampling raw A/B/C bins and re-smoothing, and drawing Gaussian A/B calibration measurements around the generating yields. Each toy is refitted and its limit computed. The 68% and 95% bands are central percentiles of the toy-limit distribution, not confidence intervals for its median.
""")
code(r"""
b0 = M.fit(setup, thetaS=0.0)
TH_BKG = tuple(b0.values[p] for p in ("thetaA", "thetaB", "thetaC"))
t0 = time.time()
uls = M.sensitivity(setup, TH_BKG, ntoys=NTOYS)
SENS = np.median(uls); band68 = np.percentile(uls, [16, 84]); band95 = np.percentile(uls, [2.5, 97.5])
print(f"{len(uls)} toys in {time.time()-t0:.0f}s")
print(f"Sensitivity (median 90% CL UL): {SENS:.2f}   68% band [{band68[0]:.2f}, {band68[1]:.2f}]   95% band [{band95[0]:.2f}, {band95[1]:.2f}]")
print(f"Observed limit {FREQ_UL:.2f} lies at the {100*np.mean(uls <= FREQ_UL):.0f}th percentile of the background-only toys")
print(f"Expected background in the five 2 keV bins from 2034 to 2044 keV after cut (background-only fit): "
      f"{sum(TH_BKG[i] * setup.templates[X][(centers > MU_S-2*SIG_S) & (centers < MU_S+2*SIG_S)].sum() / setup.n_ref[X] for i, X in enumerate('ABC')):.2f} events")
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(uls, np.arange(0, uls.max() + 0.5, 0.5), color="gray", alpha=0.6, label="background-only toys")
ax.axvline(SENS, color="k", ls="--", label=f"median (sensitivity) = {SENS:.1f}")
ax.axvline(FREQ_UL, color=COLORS["S"], label=f"observed = {FREQ_UL:.1f}")
ax.set_xlabel("90% CL upper limit on $\\theta_{\\rm NLDBD}$"); ax.set_ylabel("toys"); ax.legend()
save("sensitivity"); plt.show()
""")
code(r"""
# The same toys (same seed) with the Delta chi2 = 2.71 threshold, for comparison.
uls_271 = M.sensitivity(setup, TH_BKG, ntoys=NTOYS, crit=2.71)
SENS_271 = np.median(uls_271)
print(f"Sensitivity with Delta chi2 = 2.71: {SENS_271:.2f}   68% band "
      f"[{np.percentile(uls_271, 16):.2f}, {np.percentile(uls_271, 84):.2f}]")
""")

md(r"""
### Significance of the excess (test of $\theta_{\rm NLDBD}=0$)

The test statistic is $q_0=-2\ln\big[L(\theta_S=0,\hat{\hat\nu})/L(\hat\theta_S,\hat\nu)\big]$ for
$\hat\theta_S\ge0$. Asymptotically $Z=\sqrt{q_0}$. We also compute the $p$-value directly as the
fraction of the background-only toys from Section 8 whose $q_0$ is at least the observed value.
""")
code(r"""
def q0(st):
    b = M.fit(st); b0 = M.fit(st, thetaS=0.0)
    return max(b0.fval - b.fval, 0.0) if b.values["thetaS"] > 0 else 0.0
Q0_OBS = q0(setup)
rng = np.random.default_rng(99)
q0_toys = np.array([q0(M.toy_setup(setup, (*TH_BKG, 0.0), rng)) for _ in range(2000)])
P0 = (np.sum(q0_toys >= Q0_OBS) + 1) / (len(q0_toys) + 1)
Z_TOY = M.norm.isf(P0)
print(f"q0 = {Q0_OBS:.2f}  ->  asymptotic Z = {np.sqrt(Q0_OBS):.2f} sigma")
print(f"toy p-value = {P0:.4f} ({np.sum(q0_toys >= Q0_OBS)} of {len(q0_toys)} toys)  ->  Z = {Z_TOY:.2f} sigma")
""")

# ------------------------------------------------------------------------------------------ validation
md(r"""
## 9. Validation: bias, linearity and coverage

We inject a known Poisson mean of NLDBD events into toys built from the background-only fit, then refit.
This checks (i) estimator bias under the assumed model and (ii) how often the nominal 90% limit
covers the true value. The coverage test uses 1000 toys per point, so its statistical error is about 1%.
""")
code(r"""
inj = [0, 3, 5, 10, 20]
rows = []
for n_in in inj:
    fitted = M.injection_test(setup, TH_BKG, n_in, ntoys=400, seed=100 + n_in)
    rows.append((n_in, fitted.mean(), np.median(fitted), fitted.std()))
    print(f"inject {n_in:3d}: fitted mean {fitted.mean():6.2f}  median {np.median(fitted):6.2f}  "
          f"std {fitted.std():5.2f}  bias {fitted.mean()-n_in:+5.2f}")
VAL = np.array(rows)

# Coverage of the 90% CL upper limit.
rng_cov = np.random.default_rng(21)
cov_rows = []
for n_in in (0, 1, 2, 3, 5, 10, 20):
    covered = np.array([M.upper_limit_profile(M.toy_setup(setup, (*TH_BKG, float(n_in)), rng_cov))[0] >= n_in
                        for _ in range(NTOYS)])
    c = covered.mean(); cov_rows.append((n_in, c, np.sqrt(c * (1 - c) / NTOYS)))
    print(f"inject {n_in:3d}: 90% UL coverage {c:.3f} ± {cov_rows[-1][2]:.3f}  ({NTOYS} toys)")
COV = np.array(cov_rows)
setup_raw = M.build_setup(data, THRESH, emodel, TPR, smooth_roi=None)
b_raw = M.fit(setup_raw, thetaS=0.0); th_raw = tuple(b_raw.values[p] for p in ("thetaA", "thetaB", "thetaC"))
RAW_BIAS = [(n_in, M.injection_test(setup_raw, th_raw, n_in, ntoys=400, seed=200 + n_in).mean()) for n_in in inj]
print("for comparison, raw templates with their own generating model (no ROI smoothing): " +
      ", ".join(f"inject {n} -> mean {m:.2f}" for n, m in RAW_BIAS))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].errorbar(VAL[:, 0], VAL[:, 1], VAL[:, 3], fmt="o", color="k", label="mean ± std of fitted")
ax[0].plot(VAL[:, 0], VAL[:, 2], "s", mfc="white", color="k", label="median")
ax[0].plot(*np.array(RAW_BIAS).T, "x", color="tab:orange", label="mean, raw templates")
ax[0].plot([0, 20], [0, 20], color="gray", ls=":"); ax[0].set_xlabel("injected $\\theta_{\\rm NLDBD}$")
ax[0].set_ylabel("fitted $\\theta_{\\rm NLDBD}$"); ax[0].legend()
ax[1].errorbar(COV[:, 0], COV[:, 1], COV[:, 2], fmt="o-", color="k", capsize=2); ax[1].axhline(0.9, color="gray", ls=":")
ax[1].set_ylim(0.7, 1.02); ax[1].set_xlabel("injected $\\theta_{\\rm NLDBD}$"); ax[1].set_ylabel("coverage of 90% UL")
save("validation"); plt.show()
""")

md(r"""
### Supplementary validation

The standalone `supplementary/paired.py` and `supplementary/integer.py` scripts compare paired
raw/smooth fits with a common smooth generating model and fixed-multiplicity vs Poisson injections.
See `supplementary/README.md` for the archived outputs. Fixed-multiplicity coverage uses the nominal one-sided profile test at fixed N and is not coverage for a Poisson mean. The raw-template comparison in the main validation figure uses its own generating model, whereas the paired tests use a common smooth truth. These additional tests are separate from the main validation figure. The legacy masked deviance had 219 infinite values among
500 toys and omitted one real event; its diagnostic is archived in `supplementary/diagnose.log`.
""")

# ------------------------------------------------------------------------------------------ systematics
md(r"""
## 10. Robustness and systematic variations

Each row changes one analysis choice and repeats the fit and the limit. The rows are: the score
threshold (with the matching TPR), signal mean and width (±1σ from the calibration), TPR (±1σ),
binning, fit window, the template treatment (raw histograms with no ROI smoothing, a narrower
smoothing range, no Barlow–Beeston), the calibration constraints, and a **joint pass+fail fit**. The joint fit also uses the events that fail the cut, so the pre-cut normalizations get
information from every Target event in the fit window, not only from those that pass. These variations
are not assumed to be independent Gaussian uncertainties and are not combined in quadrature. The observed shifts are smaller than statistical fit errors for the tested variants only. The threshold scan does not establish an optimum at 0.78.
""")
code(r"""
def run_variant(label, threshold=THRESH, tpr=None, mu=None, sig=None, edges=None,
                categories=("pass",), smooth_roi=(1950.0, 2130.0), **kw):
    tpr_v = tpr if tpr is not None else M.passfail_acceptance(eA, sA, threshold, 1592.5)[0]
    em = emodel
    if mu is not None or sig is not None:
        import copy
        em = copy.deepcopy(emodel)
        if mu is not None:  em.lin = em.lin + np.array([mu - emodel.mu(M.Q_BB), 0.0])
        if sig is not None: em.res = em.res * (sig / emodel.sigma(M.Q_BB)) ** 2
    st = M.build_setup(data, threshold, em, tpr_v, edges=edges, categories=categories, smooth_roi=smooth_roi)
    m = M.fit(st, **kw); ul, _ = M.upper_limit_profile(st, **kw)
    return dict(variant=label, t=threshold, TPR=tpr_v, thetaA=m.values["thetaA"], thetaB=m.values["thetaB"],
                thetaC=m.values["thetaC"], thetaS=m.values["thetaS"], dS=m.errors["thetaS"], UL90=ul)

variants = [run_variant("nominal")]
for t in (0.70, 0.75, 0.85):
    variants.append(run_variant(f"threshold {t:.2f}", threshold=t))
variants += [
    run_variant("signal mean +1σ", mu=MU_S + MU_S_ERR), run_variant("signal mean −1σ", mu=MU_S - MU_S_ERR),
    run_variant("signal width +1σ", sig=SIG_S + SIG_S_ERR), run_variant("signal width −1σ", sig=SIG_S - SIG_S_ERR),
    run_variant("TPR +1σ", tpr=TPR + TPR_ERR), run_variant("TPR −1σ", tpr=TPR - TPR_ERR),
    run_variant("5 keV bins everywhere", edges=np.arange(100, 3005, 5.0)),
    run_variant("raw templates (no ROI smoothing)", smooth_roi=None),
    run_variant("ROI smoothing 1990–2090 keV", smooth_roi=(1990.0, 2090.0)),
    run_variant("fine 1 keV ROI bins", edges=M.make_edges(fine=1.0)),
    run_variant("window 1000–3000 keV", edges=M.make_edges(lo=1000.0)),
    run_variant("window 1800–2400 keV", edges=M.make_edges(lo=1800.0, hi=2400.0)),
    run_variant("no Barlow–Beeston", barlow_beeston=False),
    run_variant("no calibration priors", use_priors=False),
    run_variant("joint pass+fail fit", categories=("pass", "fail")),
]
import pandas as pd
SYST = pd.DataFrame(variants).set_index("variant")
pd.set_option("display.precision", 2); display(SYST)
""")
code(r"""
# Threshold optimisation study (not used to pick t*, which is fixed by the 90% DEP rule).
rows = []
for t in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88):
    tp = M.passfail_acceptance(eA, sA, t, 1592.5)[0]
    st = M.build_setup(data, t, emodel, tp)
    b = M.fit(st, thetaS=0.0); thb = tuple(b.values[p] for p in ("thetaA", "thetaB", "thetaC"))
    u = M.sensitivity(st, thb, ntoys=300, seed=int(t * 100))
    rows.append((t, tp, np.median(u)))
    print(f"t={t:.2f}  TPR={tp:.3f}  median 90% UL={np.median(u):.2f}")
TS = np.array(rows)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(TS[:, 0], TS[:, 2], "o-", color="k"); ax.axvline(THRESH, color=COLORS["S"], ls="--", label="$t^*$ (90% DEP)")
ax.set_xlabel("score threshold"); ax.set_ylabel("sensitivity (median 90% UL)"); ax.legend()
save("threshold_sensitivity"); plt.show()
""")
code(r"""
# Sensitivity of the joint pass+fail fit, for comparison with the nominal post-cut fit.
setup_pf = M.build_setup(data, THRESH, emodel, TPR, categories=("pass", "fail"))
b_pf = M.fit(setup_pf, thetaS=0.0)
uls_pf = M.sensitivity(setup_pf, tuple(b_pf.values[p] for p in ("thetaA", "thetaB", "thetaC")), ntoys=NTOYS)
best_pf = M.fit(setup_pf, minos=True); UL_PF, _ = M.upper_limit_profile(setup_pf)
n_pass, n_fail = (int(x.sum()) for x in np.split(setup_pf.n_target, 2))
print(f"joint pass+fail fit uses {n_pass} + {n_fail} = {n_pass + n_fail} of the {len(data['Target'][0])} Target "
      f"events (the others lie outside {setup_pf.edges[0]:.0f}-{setup_pf.edges[-1]:.0f} keV)")
TOT_PF = sum(best_pf.values[p] for p in pars)
print(f"sum of pre-cut contributions: {TOT_PF:.0f} ± {np.sqrt(np.array(best_pf.covariance).sum()):.0f}")
print(f"joint pass+fail: thetaS = {best_pf.values['thetaS']:.2f} ± {best_pf.errors['thetaS']:.2f}, "
      f"90% UL {UL_PF:.2f}, sensitivity {np.median(uls_pf):.2f}  (nominal sensitivity {SENS:.2f})")
""")

# ------------------------------------------------------------------------------------------ summary
md(r"""
## 11. Summary

The primary result is the continuous pre-cut signal yield 4.92, with nominal profile UL 9.56 and sensitivity 2.65. The approximate Bayesian observed credible UL is 10.55. An independent rounded-calibration simulation with 500 common background-only toys gives median nominal/calibrated profile and approximate Bayesian QMC limits of 2.82/3.52/4.56. The 24 prespecified Minuit/emcee comparisons have mean paired difference −0.001 events and RMSE 0.071 events. See `supplementary/independent/` and `supplementary/extended_validation/`. The nominal profile limit undercovers at some tested Poisson means; the calibrated observed limit 10.57 is a model-dependent diagnostic. The local 2.2σ excess is not a discovery.

The code cells and outputs below and above retain the recorded numerical execution; explanatory Markdown has been revised without rerunning the simulations. Plot legends use rounded values.
""")
code(r"""
me = best.merrors["thetaS"] if "thetaS" in best.merrors else None
summary = pd.DataFrame({
    "quantity": ["score threshold t*", "TPR (DEP 1592.5 keV, A)", "FPR (SEP 2103.5 keV, B)",
                 "signal mean at Q_bb [keV]", "signal sigma at Q_bb [keV]",
                 "theta_A (pre-cut)", "theta_B (pre-cut)", "theta_C (pre-cut)",
                 "theta_NLDBD (frequentist best fit)", "theta_NLDBD (Bayesian posterior mode / median)",
                 "90% CL upper limit (frequentist)", "upper limit with Delta chi2 = 2.71",
                 "90% credible upper limit (Bayesian)",
                 "sensitivity (median 90% CL UL, background-only)", "sensitivity with Delta chi2 = 2.71",
                 "significance of excess over theta_NLDBD = 0 (toys)",
                 "cross-check: joint pass+fail fit (theta_NLDBD / 90% UL)"],
    "value": [f"{THRESH:.2f}", f"{TPR:.3f} ± {TPR_ERR:.3f}",
              f"{FPR:.3f} ± {FPR_ERR:.3f}" + (f" (< {FPR_UL90:.3f} at 90% CL)" if np.isfinite(FPR_UL90) else ""),
              f"{MU_S:.2f} ± {MU_S_ERR:.2f}", f"{SIG_S:.2f} ± {SIG_S_ERR:.2f}",
              f"{TH['thetaA']:.0f} ± {best.errors['thetaA']:.0f}", f"{TH['thetaB']:.0f} ± {best.errors['thetaB']:.0f}",
              f"{TH['thetaC']:.0f} ± {best.errors['thetaC']:.0f}",
              f"{TH['thetaS']:.2f}" + (f" (+{me.upper:.2f} / {me.lower:.2f})" if me else f" ± {best.errors['thetaS']:.2f}"),
              f"{S_MODE:.2f} / {post['thetaS'][1]:.2f}",
              f"{FREQ_UL:.2f}", f"{UL_271:.2f}", f"{BAYES_UL:.2f}",
              f"{SENS:.2f} (68%: {band68[0]:.2f}–{band68[1]:.2f})", f"{SENS_271:.2f}",
              f"p = {P0:.4f} (Z = {Z_TOY:.2f}; asymptotic {np.sqrt(Q0_OBS):.2f})",
              f"{best_pf.values['thetaS']:.2f} ± {best_pf.errors['thetaS']:.2f} / {UL_PF:.2f}"]})
display(summary.set_index("quantity"))
summary.to_csv("figures/summary.csv", index=False); SYST.to_csv("figures/systematics.csv")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, "final_analysis.ipynb")
print("wrote final_analysis.ipynb with", len(cells), "cells")
