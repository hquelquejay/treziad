"""
postprocess.py - Convenience post-processing for a fitted CARMA Model.

Example:
    results = ProcessResults(model)          # model.run_mcmc(...) already run

    results.corner(comp=['red_noise', 'white_noise'],
                   orders={'red_noise': (3, 1)},
                   truth=[[true_lg1, true_lw1, true_lg2, true_ls2], wn_truth])

    ax = results.psd('red_noise', freqs=f_grid)
    ax.loglog(f_grid, injected_pl(f_grid), 'k--', label='injected PL')
    ax.legend()

Design notes
------------
Because MCMC visits a *different* (p, q) at almost every sample, any
plot of a CARMA component's own parameters is only
meaningful once restricted to samples where that component sits at one
specific order. All such methods therefore select a "wanted order" per
requested CARMA component. White-noise and mu-component columns are
never order-filtered and are read from whichever sample subset the
CARMA filtering (if any) selects.
"""

from collections import Counter

import corner
import matplotlib.pyplot as plt
import numpy as np

from . import utils
from .carma import CARMA
from .model import Model, extract_component_theta_from_components

# TODO:
#   - incorporate autocorrelation time / ESS
#   - incorporate validation model functions
#   - improve order_trace to incorporate q

def formatComp(comp):
    if isinstance(comp, str):
        comp = [comp]
    else:
        comp = list(comp)
    return comp

def formatTruth(truth, N_par, labels):
    if isinstance(truth, np.ndarray) or isinstance(truth, list):
        truths = np.asarray(truth, dtype=float).ravel()
        if len(truths) != N_par:
            raise ValueError(
                f"`truth` has {len(truths)} values but {N_par} "
                f"parameters were selected ({labels}); check ordering/lengths.")
    elif isinstance(truth, dict):
        truths = np.array([truth[label] for label in labels])
    else:
        raise ValueError("'truth' argument supports only np.ndarray and dict formats.")

    return truths

class ProcessResults:
    """
    Post-processing wrapper around a fitted `Model` (after `run_mcmc`).

    Parameters
    ----------
    model : Model
        A `Model` instance with `.samples` / `.orders_samples` populated.
    """

    def __init__(self, model):
        if model.samples is None:
            raise RuntimeError(
                "Model has not been fit yet (samples is None) -- run "
                "model.run_mcmc(...) first.")

        self.model = model
        self.samples = model.samples
        self.N_samples = model.samples.shape[0]
        self.orders_samples = model.orders_samples
        self.log_posts = model.log_posts

        self.keep_hot_samples = model.keep_hot_samples
        self.hot_samples = model.hot_samples
        self.hot_orders_samples = model.hot_orders_samples
        self.hot_log_posts = model.hot_log_posts

        self._carma_name_to_idx = {
            (getattr(comp, "name", None) or f"carma_{k}"): k
            for k, comp in enumerate(model.components)
        }
        self._mu_name_to_idx = {
            comp.name: i for i, comp in enumerate(model.mu_components)
        }

        all_names = (list(self._carma_name_to_idx) + list(self._mu_name_to_idx)
                     + ["white_noise"])
        dupes = {n for n in all_names if all_names.count(n) > 1}
        if dupes:
            raise ValueError(
                f"Component name collision(s): {dupes}. Give CARMAComponent/"
                f"MuComponent distinct `name`s to use ProcessResults.")

        # (n_samples, n_carma_comp, 2) int array -- fast vectorised order
        # filtering instead of re-scanning the list-of-tuples every call.
        self._orders_arr = np.array(
            [[pq for pq in ords] for ords in self.orders_samples], dtype=int)
        self._hot_orders_arr = np.array(
            [[pq for pq in ords] for ords in self.hot_orders_samples], 
            dtype=int) if self.keep_hot_samples else None

    def __repr__(self):
        return (f"ProcessResults(n_samples={len(self.samples)}, "
                f"carma={list(self._carma_name_to_idx)}, "
                f"mu={list(self._mu_name_to_idx)})")

    # -----------------------------------------------------------------
    # Name / order resolution
    # -----------------------------------------------------------------

    def _resolve_comp(self, name):
        """('carma', k) / ('mu', i) / ('white_noise', None)."""
        if name == "white_noise":
            return "white_noise", None
        if name in self._carma_name_to_idx:
            return "carma", self._carma_name_to_idx[name]
        if name in self._mu_name_to_idx:
            return "mu", self._mu_name_to_idx[name]
        raise KeyError(
            f"Unknown component {name!r}. CARMA: {list(self._carma_name_to_idx)}, "
            f"mu: {list(self._mu_name_to_idx)}, or 'white_noise'.")

    def _check_hot_samples(self):
        if not self.keep_hot_samples:
            raise RuntimeError(
                "No hot-chain samples were stored -- re-run "
                "model.run_mcmc(..., keep_hot_samples=True) to enable "
                "hot_samples=True diagnostics.")

    def _default_order(self, k, hot_samples=False):
        """Marginal posterior mode for CARMA component k (see module docstring
        for why this -- not model.map_orders[k] -- is the sensible default)."""
        if not hot_samples:
            counts = Counter(map(tuple, self._orders_arr[:, k, :]))
        else:
            self._check_hot_samples()
            counts = Counter(map(tuple, self._hot_orders_arr[:, k, :]))
        return counts.most_common(1)[0][0]

    def _wanted_orders(self, comp, orders, hot_samples=False):
        """dict: CARMA comp name -> (p, q), for every CARMA name in `comp`."""
        if orders is None:
            orders_map = {}
        elif isinstance(orders, dict):
            orders_map = dict(orders)
        else:
            carma_names = [c for c in comp if c in self._carma_name_to_idx]
            if len(orders) != len(carma_names):
                raise ValueError(
                    f"`orders` has {len(orders)} entries but {len(carma_names)} "
                    f"CARMA components were requested in `comp`; pass a dict "
                    f"{{name: (p, q)}} instead to avoid ambiguity.")
            orders_map = dict(zip(carma_names, orders))

        wanted = {}
        for name in comp:
            if name not in self._carma_name_to_idx:
                continue
            k = self._carma_name_to_idx[name]
            pq = (tuple(orders_map[name]) if name in orders_map
                  else self._default_order(k, hot_samples=hot_samples))
            if pq == (0, 0):
                raise ValueError(
                    f"Component {name!r}'s default/requested order is (0, 0) "
                    f"(mostly absent). Pass an explicit orders={{...}} entry, "
                    f"or check results.presence_probability({name!r}).")
            wanted[name] = pq
        return wanted

    def _select_sample_mask(self, wanted_orders, hot_samples=False):
        if hot_samples:
            self._check_hot_samples()
        order_arr = self._orders_arr if not hot_samples else self._hot_orders_arr
        if not wanted_orders:
            return np.ones(order_arr.shape[0], dtype=bool)
        mask = np.ones(order_arr.shape[0], dtype=bool)
        for name, (p, q) in wanted_orders.items():
            k = self._carma_name_to_idx[name]
            mask &= (order_arr[:, k, 0] == p) & (order_arr[:, k, 1] == q)
        return mask

    @staticmethod
    def _carma_param_labels(name, p, q):
        labels = []
        n_ar_pairs = p // 2
        for j in range(n_ar_pairs):
            labels += [f"{name}\n$\\ln \u03b3_{{AR}}^{{({j+1})}}$", 
                       f"{name}\n$\\ln \u03c9_{{AR}}^{{({j+1})}}$"]
        if p % 2 == 1:
            labels.append(f"{name}\n$\\ln \u03b3_{{AR}}^{{({n_ar_pairs+1})}}$")
        n_ma_pairs = q // 2
        for j in range(n_ma_pairs):
            labels += [f"{name}\n$\\ln \u03b3_{{MA}}^{{({j+1})}}$", 
                       f"{name}\n$\\ln \u03c9_{{MA}}^{{({j+1})}}$"]
        if q % 2 == 1:
            labels.append(f"{name}\n$\\ln \u03b3_{{MA}}^{{({n_ma_pairs+1})}}$")
        labels.append(f"{name}\n$\\ln \u03c3\u00b2$")
        return labels

    def carma_pars_at(self, comp, order, ordered=True, hot_samples=False):
        """
        Collect the (log gamma, log omega, ...) AR root sub-vectors from all
        samples where component comp is at a given order, sorted within
        each conjugate-pair block by increasing log gamma for identifiability.
        """
        # Select the samples given the required order
        wanted_orders = self._wanted_orders([comp], [order], hot_samples=hot_samples)
        mask = self._select_sample_mask(wanted_orders, hot_samples=hot_samples)
        sel_samples = self.samples[mask] if not hot_samples else self.hot_samples[mask]

        kind, idx = self._resolve_comp(comp)

        cols = []
        
        if kind == "carma":
            p, q = wanted_orders[comp]
            block = np.array([
                extract_component_theta_from_components(
                    theta, idx, self.model.components, p, q,
                    self.model.pars_slices, ordered=ordered)
                for theta in sel_samples
            ])
            cols.append(block)
        else:
            raise ValueError("The provided component is not a CARMAComponent.")

        return np.hstack(cols) if cols else np.empty((0, p+q+1))

    def getSamplesAndLabels(self, comp, sel_samples, wanted_orders, ordered=True):
        cols, labels = [], []
        
        for name in comp:
            kind, idx = self._resolve_comp(name)

            if kind == "carma":
                p, q = wanted_orders[name]
                block = np.array([
                    extract_component_theta_from_components(
                        theta, idx, self.model.components, p, q,
                        self.model.pars_slices, ordered=ordered)
                    for theta in sel_samples
                ])
                cols.append(block)
                labels += self._carma_param_labels(name, p, q)

            elif kind == "white_noise":
                cols.append(sel_samples[:, self.model.pars_slices["white_noise"]])
                labels += list(self.model.white_noise.par_names)

            elif kind == "mu":
                sl = self.model.pars_slices[f"mu_{idx}"]
                mu_comp = self.model.mu_components[idx]
                if sl is None:
                    self.model.logger.warning(
                        f"mu component {name!r} is marginalised (no free "
                        f"parameters); skipping.")
                    continue
                cols.append(sel_samples[:, sl])
                labels += list(mu_comp.par_names)
            else:
                raise ValueError("Unknown component kind.")

        data = np.hstack(cols)
        return data, labels

    # -----------------------------------------------------------------
    # Recovery check
    # -----------------------------------------------------------------
    def getDataLabels(self, comp, wanted_orders, ordered=True):        
        mask = self._select_sample_mask(wanted_orders)

        sel_samples  = self.samples[mask]
        data, labels = self.getSamplesAndLabels(comp, sel_samples, wanted_orders, 
                                                ordered=ordered)
        return data, labels
    
    def getWithinCI(self, comp, 
                    truth, orders=None, ordered=True,
                    quantiles=(0.16, 0.84),
                    min_samples_warn=400):
        
        # Ensure the list format for wanted orders
        comp = formatComp(comp)
        wanted_orders = self._wanted_orders(comp, orders)
        data, labels = self.getDataLabels(comp, wanted_orders, ordered=ordered)
        n_sel = data.shape[0]
        
        if n_sel < min_samples_warn:
            self.model.logger.warning(
                f"Only {n_sel}/{self.N_samples} samples match {wanted_orders}; "
                f"we consider that parameters are not recovered.")
            return {label: None for label in labels}

        truths = formatTruth(truth, N_par=data.shape[1], labels=labels)

        data_qlow, data_qhigh = np.quantile(data, q=quantiles, axis=0)

        check_CI = {}
        for i, label in enumerate(labels):
            # Store whether the true value is within the desired CI
            is_inside = (data_qlow[i] <= truths[i]) & (data_qhigh[i] >= truths[i])
            check_CI[label] = bool(is_inside)
        return check_CI

    def getTruthQuantile(self, comp, 
                         truth, orders=None, ordered=True,
                         min_samples_warn=400):
        # Ensure the list format for wanted orders
        comp = formatComp(comp)
        wanted_orders = self._wanted_orders(comp, orders)
        data, labels = self.getDataLabels(comp, wanted_orders, ordered=ordered)
        n_sel = data.shape[0]
        
        if n_sel < min_samples_warn:
            self.model.logger.warning(
                f"Only {n_sel}/{self.N_samples} samples match {wanted_orders}; "
                f"we consider that parameters are not recovered.")
            return {label: None for label in labels}

        truths = formatTruth(truth, N_par=data.shape[1], labels=labels)
        truth_quantiles = {}
        for i, label in enumerate(labels):
            # Store the truth quantile for this parameter
            truth_quantiles[label] = float(np.mean(data[:, i] < truths[i]))
        return truth_quantiles
    
    # -----------------------------------------------------------------
    # Corner plot
    # -----------------------------------------------------------------
    def corner(self, comp, orders=None, truth=None, ordered=True, hot_samples=False,
               quantiles=(0.16, 0.5, 0.84), show_titles=True, title_fmt=".2f",
               min_samples_warn=200, **corner_kwargs):
        """
        Corner plot over one or more components' active parameters, drawn
        from the MCMC samples matching each requested CARMA component's
        order.

        Parameters
        ----------
        comp : list of str
            Names to include: CARMA component names, mu component names,
            and/or the literal 'white_noise'.
        orders : dict {name: (p, q)} or list, optional
            Fixed order for each CARMA name in `comp`. A list is matched
            positionally against the CARMA-named entries of `comp`, in
            order; a dict is safer when mixing several CARMA comps.
            Defaults to each component's marginal posterior mode.
        hot_samples : boolean
            Indicate whether to use the hot samples or the cold one.
        truth : list, optional
            One entry per `comp` name (same order), each a scalar or
            array-like matching that name's number of active parameters.
        ordered : bool
            Canonicalise conjugate-pair AR/MA blocks by increasing log
            gamma (via `sort_root_theta`) before plotting -- avoids a
            spurious multimodal look from label-switching. Default True.

        Returns
        -------
        matplotlib.figure.Figure
        """

        comp = list(comp)
        wanted_orders = self._wanted_orders(comp, orders, hot_samples=hot_samples)
        mask = self._select_sample_mask(wanted_orders, hot_samples=hot_samples)
        n_sel = int(mask.sum())
        if n_sel < min_samples_warn:
            self.model.logger.warning(
                f"Only {n_sel}/{mask.size} samples match {wanted_orders}; "
                f"the corner plot cannot be plotted.")
            return None

        sel_samples  = self.samples[mask] if not hot_samples else self.hot_samples[mask]
        data, labels = self.getSamplesAndLabels(comp, sel_samples, wanted_orders, 
                                                ordered=ordered)

        truths = None
        if truth is not None:
            if isinstance(truth, list) or isinstance(truth, np.ndarray):
                truths = np.concatenate([np.atleast_1d(t).astype(float) for t in truth])
                if len(truths) != data.shape[1]:
                    raise ValueError(
                        f"`truth` has {len(truths)} values but {data.shape[1]} "
                        f"parameters were selected ({labels}); check ordering/lengths.")
            elif isinstance(truth, dict):
                truths = np.array([truth[label] for label in labels])
            else:
                raise ValueError("'truth' must be either a list or a dictionnary.")

        fig = corner.corner(data, labels=labels, truths=truths,
                            quantiles=list(quantiles), show_titles=show_titles,
                            title_fmt=title_fmt, **corner_kwargs)
        title = " + ".join(comp)
        if wanted_orders:
            title += f"  {wanted_orders}"
        fig.suptitle(f"{title}   ({n_sel}/{mask.size} samples)", y=1.02)
        fig.tight_layout()
        return fig

    # -----------------------------------------------------------------
    # PSD reconstruction
    # -----------------------------------------------------------------

    def psd_recovery(self, comp, freqs, true_psd, 
                     n_draws=2000, ci=(16, 84), 
                     rng=None):
        kind, k = self._resolve_comp(comp)
        if kind != "carma":
            raise ValueError("psd() only applies to CARMA components.")
        # TODO: add WhiteNoise

        rng = np.random.default_rng() if rng is None else rng
        n = len(self.samples)
        n_draws = min(n_draws, n)
        draw_idx = (rng.choice(n, size=n_draws, replace=False)
                    if n_draws < n else np.arange(n))

        psd_samples = np.full((n_draws, len(freqs)), np.nan)
        for i, idx in enumerate(draw_idx):
            p, q = self.orders_samples[idx][k]
            if p == 0:
                psd_samples[i] = 0.0   # absent -> zero power; this is what folds
                continue                # P(present) directly into the band width
            comp_theta = extract_component_theta_from_components(
                self.samples[idx], k, self.model.components, p, q,
                self.model.pars_slices)
            obj = CARMA.from_theta(comp_theta, p, q)
            if obj is not None:
                psd_samples[i] = obj.psd(freqs)

        lo = np.nanpercentile(psd_samples, ci[0], axis=0)
        hi = np.nanpercentile(psd_samples, ci[1], axis=0)

        return {
            'within_CI': (true_psd >= lo) & (true_psd <= hi),
            'CI_width':  hi / lo
        }

    def psd(self, comp, freqs, n_draws=2000, ci=(16, 84), rng=None,
            ax=None, color=None, label=None, show_map=True):
        """
        Model-averaged PSD for a single CARMA component (median + credible
        band), built directly from MCMC draws -- no separate Bayesian
        model-averaging step needed, since samples with the component
        absent (p=0) contribute zero power and are already drawn in
        proportion to the posterior over (orders, theta).

        Returns the Axes so you can layer on anything else (injected PSD,
        white-noise floor, other components via repeated calls with the
        same `ax=`).
        """
        kind, k = self._resolve_comp(comp)
        if kind != "carma":
            raise ValueError("psd() only applies to CARMA components.")
        # TODO: add WhiteNoise

        rng = np.random.default_rng() if rng is None else rng
        n = len(self.samples)
        n_draws = min(n_draws, n)
        draw_idx = (rng.choice(n, size=n_draws, replace=False)
                    if n_draws < n else np.arange(n))

        psd_samples = np.full((n_draws, len(freqs)), np.nan)
        for i, idx in enumerate(draw_idx):
            p, q = self.orders_samples[idx][k]
            if p == 0:
                psd_samples[i] = 0.0   # absent -> zero power; this is what folds
                continue                # P(present) directly into the band width
            comp_theta = extract_component_theta_from_components(
                self.samples[idx], k, self.model.components, p, q,
                self.model.pars_slices)
            obj = CARMA.from_theta(comp_theta, p, q)
            if obj is not None:
                psd_samples[i] = obj.psd(freqs)

        med = np.nanmedian(psd_samples, axis=0)
        lo = np.nanpercentile(psd_samples, ci[0], axis=0)
        hi = np.nanpercentile(psd_samples, ci[1], axis=0)

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 5))
        label = label or comp
        line, = ax.loglog(freqs, med, color=color, lw=2, label=f"{label} (median)")
        ax.fill_between(freqs, lo, hi, color=line.get_color(), alpha=0.25,
                        label=f"{label} {ci[0]}-{ci[1]}% CI")

        if (show_map and self.model.map_components is not None
                and self.model.map_components[k] is not None):
            ax.loglog(freqs, self.model.map_components[k].psd(freqs),
                     color=line.get_color(), lw=1.5, ls="--", alpha=0.8,
                     label=f"{label} MAP {self.model.map_orders[k]}")

        p_present = self.presence_probability(comp)
        ax.text(0.97, 0.97, f"P(present) = {p_present:.2f}", transform=ax.transAxes,
               fontsize=9, va="top", ha="right",
               bbox=dict(boxstyle="round", fc="white", alpha=0.7))
        ax.set_xlabel("Frequency [1/yr]")
        ax.set_ylabel(r"PSD [$\mu s^2 \cdot$ yr]")
        ax.legend(loc="lower left", fontsize=8)
        return ax

    def psd_grid(self, comps, freqs, truths=None, ncols=None,
                 ci=(16,84), panel_size=(6, 5), **kwargs):
        """
        Convenience wrapper: one `psd()` panel per component in `comps`,
        laid out in a grid. `truths`, if given, is a list of callables
        (or None) aligned with `comps`, each plotted as a dashed line.

        Returns (fig, axes) -- axes is a flat array, one per component.
        """
        n = len(comps)
        ncols = ncols or n
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(panel_size[0]*ncols, panel_size[1]*nrows),
                                 squeeze=False)
        axes = axes.flatten()
        for i, name in enumerate(comps):
            self.psd(name, freqs, ax=axes[i], ci=ci, **kwargs)
            if truths is not None and truths[i] is not None:
                axes[i].loglog(freqs, truths[i](freqs), "k--", lw=2, alpha=0.9,
                               label="truth")
                axes[i].legend(loc="lower left", fontsize=8)
        for j in range(n, len(axes)):
            axes[j].axis("off")
        fig.tight_layout()
        return fig, axes[:n]

    # -----------------------------------------------------------------
    # Order / presence diagnostics
    # -----------------------------------------------------------------

    def presence_probability(self, comp=None, hot_samples=False):
        """P(component present) -- a float if `comp` given, else a dict
        for every CARMA component."""
        if hot_samples:
            self._check_hot_samples()
        order_arr = self._orders_arr if not hot_samples else self._hot_orders_arr
        if comp is not None:
            k = self._carma_name_to_idx[comp]
            return float(np.mean(order_arr[:, k, 0] > 0))
        return {name: float(np.mean(order_arr[:, k, 0] > 0))
                for name, k in self._carma_name_to_idx.items()}

    def order_posterior(self, comp, top=10, hot_samples=False):
        """[(order (p,q), posterior fraction), ...] for one CARMA component,
        most common first."""
        if hot_samples:
            self._check_hot_samples()
        order_arr = self._orders_arr if not hot_samples else self._hot_orders_arr
        k = self._carma_name_to_idx[comp]
        counts = Counter(map(tuple, order_arr[:, k, :]))
        total = order_arr.shape[0]
        return [(tuple(int(x) for x in pq), c / total)
                for pq, c in counts.most_common(top)]

    def order_trace(self, comp, ax=None, hot_samples=False):
        """
        Plot a CARMA component's AR order p across kept (post burn-in)
        samples -- visualises how well the sampler moves between models
        over the run.

        hot_samples : bool
            If True, trace the hottest tempered chain instead of the cold
            (T=1) chain.
        """
        if hot_samples:
            self._check_hot_samples()
        order_arr = self._orders_arr if not hot_samples else self._hot_orders_arr
        k = self._carma_name_to_idx[comp]
        p_trace = order_arr[:, k, 0]
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 3))
        ax.plot(p_trace, lw=0.6)
        ax.set_xlabel("Sample index (post burn-in, thinned)")
        ax.set_ylabel(f"{comp}: AR order p")
        ax.set_yticks(range(0, self.model.components[k].max_order + 1))
        chain_label = (f"hottest chain, T={self.model.temps[-1]:.1f}"
                       if hot_samples else "cold chain")
        ax.set_title(f"{comp}: order trace ({chain_label})  "
                    f"(P(present)={self.presence_probability(comp, hot_samples=hot_samples):.2f})")
        return ax

    # -----------------------------------------------------------------
    # Evidence / summary
    # -----------------------------------------------------------------

    @property
    def log_evidence(self):
        """(log_Z, +/- error estimate) via thermodynamic integration."""
        return self.model.compute_log_evidence()

    def summary(self):
        """Print (and return as a string) a compact run summary: acceptance/
        swap/jump/toggle rates, MAP orders, and per-component presence
        probability with top visited orders."""
        lines = [
            f"MCMC summary ({len(self.samples)} kept samples)",
            f"  acceptance rates : {np.round(self.model.acceptance_rates, 3)}",
            f"  swap rates       : {np.round(self.model.swap_rates, 3)}",
            f"  jump rate        : {self.model.jump_rate:.3f}",
            f"  toggle rate      : {self.model.toggle_rate:.3f}",
            f"  MAP orders       : {self.model.map_orders}",
            "",
            "Component presence & top orders:",
        ]
        for name, k in self._carma_name_to_idx.items():
            p_pres = self.presence_probability(name)
            top = self.order_posterior(name, top=3)
            top_str = ", ".join(f"{pq}: {frac:.2f}" for pq, frac in top)
            lines.append(f"  {name:<15} P(present)={p_pres:.2f}   top orders: {top_str}")
        text = "\n".join(lines)
        self.model.logger.info(text)
        return text