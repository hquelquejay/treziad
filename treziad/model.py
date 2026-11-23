"""
carma_model.py - Composite CARMA observation model with MCMC.
"""
import logging
from collections import Counter

import numpy as np
from tqdm import trange

from . import sampler
from .backends.settings import FINF_TOL
from .carma import CARMA
from .components import MuComponent, _NullTimingModel
from .likelihood import CBackend
from .utils import set_logger

# ----------- Model Helpers ------------

def sort_root_theta(root_pars, poly_order):
    """
    Canonicalise the AR or MA root parameterisation by sorting conjugate-pair
    blocks (log gamma, log omega) by increasing log gamma. A trailing
    real root (odd p) is left in place.
    """
    n_pairs = poly_order // 2
    if n_pairs == 0:
        return root_pars.copy()
    
    pairs = root_pars[:2 * n_pairs].reshape(n_pairs, 2)   # (n_pairs, [lg, lw])
    order = np.argsort(pairs[:, 0])                       # sort by log gamma
    sorted_pairs = pairs[order].reshape(-1)
    
    if poly_order % 2 == 1:
        return np.concatenate([sorted_pairs, root_pars[-1:]])
    
    return sorted_pairs

def extract_carma_pars_slices(component, off, p, q):
    """Return the slices to acces the parameter of a given component"""
    p_max = component.max_order
    ar_slice = slice(off, off + p)
    ma_slice = slice(off + p_max, off + p_max + q)
    log_s2_idx = off + 2 * p_max - 1

    return ar_slice, ma_slice, log_s2_idx

def extract_component_theta(theta, comp, off, p, q, 
                            ordered=False):
    """
    Extract the (p+q+1)-length active sub-vector for component k
    from the padded product-space theta. For driver PSD plotting.
    """
    ar_slice, ma_slice, log_s2_idx = extract_carma_pars_slices(comp, off, p, q)
    
    if not ordered:
        ar_roots = theta[ar_slice]
        ma_roots = theta[ma_slice]
    else:
        ar_roots = sort_root_theta(theta[ar_slice], p)
        ma_roots = sort_root_theta(theta[ma_slice], q)
    
    # Add the intrinsic variance
    log_sig2 = [theta[log_s2_idx]]
    
    return np.concatenate((ar_roots, ma_roots, log_sig2))

# TODO: remove this, we should use carma model objects to do this (post processing)
def extract_component_theta_from_components(theta, k, components, p, q, 
                                            pars_slices,
                                            ordered=False):
    """
    Extract the (p+q+1)-length active sub-vector for component k
    from the padded product-space theta. For driver PSD plotting.
    """
    off = pars_slices[f'carma_{k}'].start
    
    return extract_component_theta(theta, components[k], off, p, q,
                                   ordered=ordered)

class Model:
    """
    Composite CARMA observation model with product-space MCMC.

    Parameters
    ----------
    components   : list of CARMAComponent
        One entry per latent CARMA process.
    white_noise  : WhiteNoise
        White-noise model (free or fixed).
    timing_model : TimingModel or None
        Timing-model marginalisation. Pass None (default) to disable.
    mu_components: MuComponent or None
        To handle deterministic signals.
    """

    def __init__(self, components, white_noise, 
                 timing_model=None,
                 mu_components=None,
                 logger=None):
        if not components:
            raise ValueError("Provide at least one CARMAComponent.")
        self.components = list(components)
        self.white_noise = white_noise
        self.timing_model = (timing_model if timing_model is not None
                             else _NullTimingModel())
        
        # Initialize mu components and total mu delay
        self.mu_components = (mu_components if mu_components
                              else [MuComponent(tm=self.timing_model)])
        self.N_mu_components = len(self.mu_components)

        # Get dimensionality of the model
        self.d_total = self._d_total()

        # Store the active mask depending on current order
        self._mask_cache = {}

        # Define slices of the parameters for each 
        self.pars_slices = self.get_pars_slices()
        # Pre-cache the slice per (component, order) combination
        self._slice_cache = self._build_slice_cache()

        # Define the total delay function (sum of mu components)
        self.total_delay = self.get_total_delay_func()

        # Set by run_mcmc
        self.map_orders = None
        self.map_components = None
        self.map_mu = None
        self.samples = None
        self.orders_samples = None
        self.log_posts = None
        self.order_counts = None
        self.acceptance_rates = None
        self.swap_rates = None
        self.jump_rate = None
        self.toggle_rate = None
        self.chain_logps = None
        self.temps = None
        self.keep_hot_samples = False
        self.hot_samples = None
        self.hot_orders_samples = None
        self.hot_log_posts = None

        if logger is None:
            self.logger = logging.getLogger(__name__)
            set_logger()
        else:
            self.logger = logger

    # -----------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------

    @property
    def marginalizes_mu(self):
        return self.timing_model.marginalizes_mu
    
    # -----------------------------------------------------------------
    # Total delay (deterministic functions)
    # -----------------------------------------------------------------

    def get_total_delay_func(self):
        if self.marginalizes_mu and self.N_mu_components == 1:
            def total_delay(pars):
                return 0
        else:
            def total_delay(pars):
                # NOTE: fixed inputs (e.g. toas) must be given default values
                # (e.g. with functools.partial); other arguments are sampled
                t_delay = 0.0
                for i_mu, comp in enumerate(self.mu_components):
                    sl = self.pars_slices[f'mu_{i_mu}']
                    if sl is None:            # Npar == 0 → contributes nothing
                        continue
                    t_delay = t_delay + comp.delay_func(*pars[sl])
                return t_delay
            
        return total_delay

    # -----------------------------------------------------------------
    # Product-space layout
    # -----------------------------------------------------------------
    # theta = [comp_0_padded, comp_1_padded, ..., (mu), (wn_pars)]
    #
    # Each component k occupies 2*max_order slots:
    #   [AR_0..AR_{pmax-1}, MA_0..MA_{pmax-2}, log_sigma2]
    #
    # mu is present only when timing_model does not marginalise it.
    # wn_pars is present only when white_noise is free (Npar > 0).

    def get_pars_slices(self):
        pars_slices = {}

        idx = 0
        # Add the CARMA slices
        for ic, comp in enumerate(self.components):
            Npar = 2 * comp.max_order
            carma_slice = slice(idx, idx + Npar)
            pars_slices[f'carma_{ic}'] = carma_slice
            idx += Npar
        
        # Store where non-carma parameters start
        self.no_carma_start_idx = idx
        
        # Add the mu components' parameters
        for ic, comp in enumerate(self.mu_components):
            if comp.Npar > 0:
                mu_slice = slice(idx, idx + comp.Npar)
            else:
                mu_slice = None
            pars_slices[f'mu_{ic}'] = mu_slice
            idx += comp.Npar

        # Add the white noise parameters
        pars_slices['white_noise'] = slice(idx,
                                           idx + self.white_noise.Npar)

        return pars_slices

    def _d_total(self):
        """Get the dimension of the Model parameter space"""
        # CARMA comps
        d = sum(2 * c.max_order for c in self.components)
        # Mu comps
        d += sum(mu_comp.Npar for mu_comp in self.mu_components)
        # WN parameters
        d += self.white_noise.Npar
        return d

    def _active_mask(self, orders):
        mask = self._mask_cache.get(orders)
        if mask is None:
            mask = np.zeros(self.d_total, dtype=bool)
            for k, ((p, q), comp) in enumerate(zip(orders, self.components)):
                if p == 0:
                    continue
                off = self.pars_slices[f'carma_{k}'].start
                ar_slice, ma_slice, log_s2_idx = extract_carma_pars_slices(comp, off, p, q)
                mask[ar_slice] = mask[ma_slice] = mask[log_s2_idx] = True
            mask[self.no_carma_start_idx:] = True
            mask.setflags(write=False)     # guard: this array is now shared/cached
            self._mask_cache[orders] = mask
        return mask

    def _build_slice_cache(self):
        """Precompute (ar_slice, ma_slice, log_s2_idx) for every valid (k, p, q)."""
        cache = {}
        for k, comp in enumerate(self.components):
            off = self.pars_slices[f'carma_{k}'].start
            for p, q in comp.valid_orders:
                cache[(k, p, q)] = extract_carma_pars_slices(comp, off, p, q)
        return cache

    # -----------------------------------------------------------------
    # theta -> state decoding
    # -----------------------------------------------------------------

    def _theta_to_state(self, theta, orders):
        """
        Decode padded theta into (carma_objects, mu, wn_pars).
        Components with p=0 are None. Returns (None, None, None) on failure.
        """
        carma_objects = []
        for k, (p, q) in enumerate(orders):
            if p == 0:
                carma_objects.append(None)
                continue
            ar_slice, ma_slice, log_s2_idx = self._slice_cache[(k, p, q)]
            obj = CARMA.from_padded_theta(theta, 
                                          ar_slice, ma_slice, log_s2_idx, 
                                          p, q)
            if obj is None:
                return None, None, None
            carma_objects.append(obj)

        # Compute the total delay from mu components
        mu_delay = self.total_delay(theta)

        # Extract wn parameters
        wn_pars = theta[self.pars_slices['white_noise']]

        return carma_objects, mu_delay, wn_pars

    # -----------------------------------------------------------------
    # Joint state-space assembly
    # -----------------------------------------------------------------
    
    def _full_joint_state_space(self, carma_objects, wk_cache, n):
        active = [(k, comp, c)
                    for k, (comp, c) in enumerate(zip(self.components, carma_objects))
                    if c is not None]
        p_total = sum(c.p for _, _, c in active)
        if p_total == 0:
            return (
                np.array([], dtype=complex), # roots
                np.zeros((0, 0), dtype=complex), # V_all
                np.zeros((n, 0), dtype=complex) # b_tilde
            )
        
        roots_all = np.empty(p_total, dtype=complex)
        V_all = np.zeros((p_total, p_total), dtype=complex)
        B_all = np.empty((n, p_total), dtype=complex)

        offset = 0

        for k, comp, c in active:
            p = c.p
            sl = slice(offset, offset + p)

            roots_all[sl] = c.ar_roots
            V_all[sl, sl] = c.stationary_covariance
            # NOTE: the measurement equation in rotated space is b_tilde^{\dagger} x_tilde
            #       such that we take here the complex conjugate of b_tilde
            B_all[:, sl]  = np.conj(comp.b_tilde_weighted(c, wk_cache[k]))

            offset += p

        return roots_all, V_all, B_all

    # -----------------------------------------------------------------
    # Kalman filter
    # -----------------------------------------------------------------

    def _run_filter(self, carma_objects, mu, obs, wk_cache,
                    wn_pars, backend, store=False):
        """
        Run the Kalman filter (C backend). Returns log-likelihood or -inf.

        If ECORR is present, observations, measurement vectors, diagonal
        variances, and intra-epoch dt values are pre-rotated so that the
        epoch noise covariance is diagonal in the rotated basis.
        """
        # Store useful quantities
        sizes = {}
        p_carma = sum(c.p for c in carma_objects if c is not None)
        sizes['p_carma'] = p_carma
        n = len(obs)

        # Centre observations given deterministic signals
        obs_c = obs - mu

        # Update the white noise attributes and get diagonal var
        ov = self.white_noise.update_all(wn_pars)

        # Pure white noise shortcut — skip state-space assembly entirely
        if p_carma == 0 and self.timing_model.n_tm == 0:
            # Still need ECORR rotation for correct log-likelihood
            if self.white_noise.has_ecorr:
                obs_c, _ = self.white_noise.apply_ecorr_rotation(obs_c, B=None)
            ll = -0.5 * np.sum(np.log(2 * np.pi * ov) + obs_c**2 / ov)
            return float(ll) if np.isfinite(ll) else -np.inf
        
        # ---- Build joint state-space matrices ----------------------------
        roots_c, V_c, B_c = self._full_joint_state_space(carma_objects, wk_cache, n)
        # Add the diffuse part if needed
        roots, V, B, sizes['p_tot'] = backend.prepare_kalman_inputs(
                                                roots_c, V_c, B_c,
                                                p_carma,
                                                M_tm=self.timing_model.design_rows)
            
        # ---- ECORR rotation of observation and measurement vector --
        if self.white_noise.has_ecorr:
            # Rotate multi-band epochs only (NOTE: var_vec is already rotated in update_all) 
            obs_c, B = self.white_noise.apply_ecorr_rotation(obs_c, B)

        return backend.loglike(roots, V, B, obs_c, ov, sizes, store=store)

    # -----------------------------------------------------------------
    # Kalman smoother
    # -----------------------------------------------------------------
    def _run_smoother(self, 
                      obs, t, freq,
                      theta, orders,
                      backend, 
                      unit="s", normalized=True):

        # Store observation length
        n = len(obs)

        # Constant arrays
        wk_cache = self._build_wk_cache(freqs=freq)
        dt_arr = self._init_dt_arr(tobs=t)
        
        # Get parameters bounds
        ba = self._make_bounds(obs, t, dt_arr)
        lo, hi = ba[:, 0], ba[:, 1]

        mask = self._active_mask(orders)
        if (np.any(theta[mask] < lo[mask])
                or np.any(theta[mask] > hi[mask])):
            raise ValueError("Some parameters are not within their prior range.")
        
        carma_objs, mu, wn_pars = self._theta_to_state(theta, orders)
        if carma_objs is None:
            raise ValueError("Some of the CARMA components are ill-defined.")
        p_carma = sum(c.p for c in carma_objs if c is not None)
        if p_carma == 0:
            self.logger.warning("Cannot apply smoothing since p_carma = 0...")
            return None, None

        # 1. Run full Kalman filter and store both innovations and cov matrices
        _, v_s, state_s, Ps_s, Pi_s, d_idx = self._run_filter(carma_objs, mu, 
                                                              obs, wk_cache,
                                                              wn_pars, backend,
                                                              store=True)

        n_diffuse = self.timing_model.n_tm
        if n_diffuse > 0:
            self.logger.info(f"We have {n_diffuse} diffuse components while d_idx={d_idx}.")
            if d_idx < 0:
                raise ValueError(
                    "The diffuse (timing-model) directions never fully "
                    "resolved over the observed span (d_idx=-1) -- the design "
                    "matrix is not identifiable from these TOAs; "
                    "smoothing cannot proceed.")
            # d_idx is the actual observation index at which the diffuse 
            # covariance P_infty collapsed to zero in the forward filter
            n_diffuse_resolved = d_idx + 1
        else:
            n_diffuse_resolved = 0

        # 2. Recompute measurement vectors
        roots_c, V_c, B_c = self._full_joint_state_space(carma_objs, wk_cache, n)
        # Add the diffuse part if needed
        roots, V, B, p_tot = backend.prepare_kalman_inputs(
                                                roots_c, V_c, B_c,
                                                p_carma,
                                                M_tm=self.timing_model.design_rows)
            
        # 3. ECORR rotation of observation and measurement vector
        # Centre observations given deterministic signals
        obs_c = obs - mu
        # Update the white noise attributes and get diagonal var
        ov = self.white_noise.update_all(wn_pars)

        if self.white_noise.has_ecorr:
            # Rotate multi-band epochs only (NOTE: var_vec is already rotated in update_all) 
            obs_c, B = self.white_noise.apply_ecorr_rotation(obs_c, B)

        # Precompute B_c (n, p_tot)
        B_c = np.conj(B)

        # Vector and matrices used for recursion
        # NOTE: r[n] = r_n, alpha_0 needs r_{-1} (i.e., r[0])
        if n_diffuse_resolved > 0:
            r0_s = np.zeros((n_diffuse_resolved + 1, p_tot), dtype=np.complex128)
            r1_s = np.zeros((n_diffuse_resolved + 1, p_tot), dtype=np.complex128)
            N0_s = np.zeros((n_diffuse_resolved + 1, p_tot, p_tot), dtype=np.complex128)
            N1_s = np.zeros((n_diffuse_resolved + 1, p_tot, p_tot), dtype=np.complex128)
            N2_s = np.zeros((n_diffuse_resolved + 1, p_tot, p_tot), dtype=np.complex128)
        
        r_s = np.zeros((n + 1, p_tot), dtype=np.complex128)
        N_s = np.zeros((n + 1, p_tot, p_tot), dtype=np.complex128)

        # Smoothed mean state
        alphas = np.zeros((n, p_tot),        dtype=np.complex128)
        V_s    = np.zeros((n, p_tot, p_tot), dtype=np.complex128)

        # Transition vectors, size: (n - 1, p_tot)
        T_s = np.exp(dt_arr[:,None] * roots[None,:])

        iters = np.arange(0, n)[::-1]
        for it in iters:
            # Measurement vectors
            b  = np.atleast_2d(B[it]).T # (p, 1)
            b_c = np.atleast_2d(B_c[it]).T
            bcb = b_c @ b.T # (p, p)

            # Transition matrix
            # NOTE: since dt has shape n-1, need a fiducial value for it = n-1 
            #       (arbitrary since r/N are 0 there)
            T = np.diag(T_s[it]) if it < n - 1 else np.eye(b.shape[0])

            # Estimated variance (non-diffuse)
            Fs = np.real(b.T @ Ps_s[it] @ b_c) + ov[it]

            if it < n_diffuse_resolved:
                # NOTE: never happens if n_diffuse = 0
                # Still inside the overall diffuse phase (it <= d_idx), but
                # this specific observation may or may not itself resolve a
                # diffuse direction: the forward filter only takes the F_infty-based update
                # when F_infty > FINF_TOL for that observation.
                Mi   = Pi_s[it] @ b_c
                Finf = np.real(b.T @ Mi)

                if Finf > FINF_TOL:
                    # Case F_infty > 0 (Durbin & Koopman 2012, eq. 5.14/5.15)
                    F1  = 1 / Finf
                    F2  = - F1 ** 2 * Fs
                    L0  = T - F1 * T @ Pi_s[it] @ bcb
                    L0t = np.conj(L0).T
                    L1  = - (F1 * T @ Ps_s[it] @ b_c + F2 * T @ Mi) @ b.T
                    L1t = np.conj(L1).T

                    if it == n_diffuse_resolved - 1:
                        # Initialization of diffuse part
                        r0_s[it+1] = r_s[it+1]
                        N0_s[it+1] = N_s[it+1]

                    # Mean state
                    r0_s[it] = L0t @ r0_s[it+1]
                    r1_s[it] = (
                        F1 * v_s[it] * b_c.T
                      + L0t @ r1_s[it+1] + L1t @ r0_s[it+1]
                    )
                    alphas[it] = state_s[it] + Ps_s[it] @ r0_s[it] + Pi_s[it] @ r1_s[it]

                    # Variance
                    N0_s[it] = L0t @ N0_s[it+1] @ L0
                    N1_s[it] = (
                        F1 * bcb
                      + L0t @ N1_s[it+1] @ L0
                      + L1t @ N0_s[it+1] @ L0
                      + L0t @ N0_s[it+1] @ L1
                    )
                    N2_s[it] = (
                        F2 * bcb
                      + L0t @ N2_s[it+1] @ L0
                      + L0t @ N1_s[it+1] @ L1
                      + L1t @ N1_s[it+1] @ L0
                      + L1t @ N0_s[it+1] @ L1
                    )
                    V_s[it] = (
                        Ps_s[it]
                      - Ps_s[it] @ N0_s[it] @ Ps_s[it]
                      - Pi_s[it] @ N1_s[it] @ Ps_s[it] - np.conj(Pi_s[it] @ N1_s[it] @ Ps_s[it]).T
                      - Pi_s[it] @ N2_s[it] @ Pi_s[it]

                    )

                else:
                    # Case F_infty = 0 while still diffuse (Durbin & Koopman
                    # 2012, eq. 5.16): this observation carries no
                    # information about the unresolved direction(s), so r1/N1/N2
                    # merely propagate through L0 unchanged, while r0/N0 (the P_star-weighted part)
                    # update exactly like an ordinary Kalman step on F_star.
                    Finv = 1. / Fs
                    L0   = T - Finv * T @ Ps_s[it] @ bcb
                    L0t  = np.conj(L0).T

                    if it == n_diffuse_resolved - 1:
                        # Initialization of diffuse part
                        r0_s[it+1] = r_s[it+1]
                        N0_s[it+1] = N_s[it+1]

                    r0_s[it] = Finv * v_s[it] * b_c.T + L0t @ r0_s[it+1]
                    r1_s[it] = L0t @ r1_s[it+1]
                    alphas[it] = state_s[it] + Ps_s[it] @ r0_s[it] + Pi_s[it] @ r1_s[it]

                    N0_s[it] = Finv * bcb + L0t @ N0_s[it+1] @ L0
                    N1_s[it] = L0t @ N1_s[it+1] @ L0
                    N2_s[it] = L0t @ N2_s[it+1] @ L0

                    V_s[it] = (
                        Ps_s[it]
                      - Ps_s[it] @ N0_s[it] @ Ps_s[it]
                      - Pi_s[it] @ N1_s[it] @ Ps_s[it] - np.conj(Pi_s[it] @ N1_s[it] @ Ps_s[it]).T
                      - Pi_s[it] @ N2_s[it] @ Pi_s[it]
                    )

            else:
                Finv = 1. / Fs

                # Useful matrix
                L = T - Finv * T @ Ps_s[it] @ bcb
                Ltilde = np.conj(L).T

                r_s[it]    = Finv * v_s[it] * b_c.T + Ltilde @ r_s[it+1]
                alphas[it] = state_s[it] + Ps_s[it] @ r_s[it]

                N_s[it] = Finv * bcb + Ltilde @ N_s[it+1] @ L
                V_s[it] = Ps_s[it] - Ps_s[it] @ N_s[it] @ Ps_s[it]

        # --- Build smoothed observation for each component
        
        # Observation space: mean/var
        n_comp = len(carma_objs)
        mean_smooth_obs = np.zeros((n_comp, n))
        var_smooth_obs  = np.zeros((n_comp, n))
        # Index to track component indices
        start_idx = 0

        if self.white_noise.has_ecorr:
            # Rotate back the measurement vector to get non-indepent observations
            _, B = self.white_noise.apply_ecorr_rotation(None, B,
                                                         inv=True)
            B_c = np.conj(B)

        for ic, comp in enumerate(carma_objs):
            if comp is None:
                self.logger.info(f"Component {ic+1} has p=0, no smoothing performed.")
                continue

            # Component indices
            comp_sl = slice(start_idx, start_idx + comp.p)
            # Observation vectors of the component
            b   = B[:, comp_sl]       # (n, p)
            b_c = B_c[:, comp_sl]     # (n, p)
            # Mean and covariance of state vector of the component
            a   = alphas[:, comp_sl]  # (n, p)
            V   = V_s[:, comp_sl, comp_sl]  # (n, p, p)

            # Mean: sum_j b[t,j] * a[t,j]
            mean_smooth_obs[ic] = np.real(np.einsum('tj,tj->t', b, a))

            # Variance: b[t]^T @ V[t] @ b_c[t]
            var_smooth_obs[ic] = np.real(np.einsum('ti,tij,tj->t', b, V, b_c))

            start_idx += comp.p

        if unit == "s":
            # Rescale for plotting (us to s)
            mean_smooth_obs *= 1e-6
            var_smooth_obs  *= 1e-12

        if normalized:
            # Normalize amplitude to reference frequency 
            # (i.e. rescale using weight function)
            for ic, comp in enumerate(self.components):
                mean_smooth_obs[ic] /= wk_cache[ic]
                var_smooth_obs[ic]  /= (wk_cache[ic] ** 2)

        # Should return the mean smooth state and its variance at each time step
        return mean_smooth_obs, var_smooth_obs

    # -----------------------------------------------------------------
    # Bounds and starting points
    # -----------------------------------------------------------------

    def _make_bounds(self, obs, t, dt_arr, obs_based=False):
        # Use only the dt above 30 minutes (to avoid considering sub-band ToAs)
        dt_eff = np.median(dt_arr[dt_arr > 1 / (365.25 * 24 * 2)])
        T_span = max(t) - min(t)

        bounds = []
        # Set and concatenate the CARMA, Mu and WN parameters bounds
        for comp in self.components:
            comp.set_prior_bounds(obs, T_span, dt_eff, obs_based=obs_based)
            for lo_b, hi_b in comp.bounds:
                bounds.append((lo_b, hi_b))

        for mu_comp in self.mu_components:
            if mu_comp.bounds:
                if mu_comp.name == "constant" and obs_based:
                    mu_comp.bounds = [MuComponent.constant_mu_prior(obs)]

                for lo_mu_par, hi_mu_par in mu_comp.bounds:
                    bounds.append((lo_mu_par, hi_mu_par))

        for lo_wn, hi_wn in self.white_noise.bounds:
            bounds.append((lo_wn, hi_wn))

        return np.array(bounds, dtype=float)

    def _sample_theta0(self, rng, lo, hi, prior_present=0.5):
        # Sample theta from prior
        theta = rng.uniform(lo, hi)
        # Choose one order for each component
        orders = []
        for comp in self.components:
            if rng.random() < prior_present:
                # NOTE: this is not uniform over all orders (higher weight on low p)
                p = int(rng.integers(1, comp.max_order + 1))
                q = int(rng.integers(0, p)) if p > 1 else 0
            else:
                p, q = 0, 0
            orders.append((p, q))
        return theta, tuple(orders)

    def _build_backend(self, backend_name, dt_arr, n):
        if backend_name in ['c']: #, 'jax', 'prior']:
            if backend_name == 'c':
                return CBackend(dt_arr=dt_arr, n_obs=n, 
                                n_tm=self.timing_model.n_tm)
        else:
            raise ValueError("Backend type unrecognized. Only the 'c' backend is implemented.")

    def _build_wk_cache(self, freqs):
        return [np.array([comp.weight(f) for f in freqs])
                    for comp in self.components]

    def _init_dt_arr(self, tobs):
        # Compute the time steps
        dt_arr = np.diff(tobs)

        if self.white_noise.has_ecorr:
            # NOTE: we neglect the state space evolution intra epoch for ecorr epochs
            for members in self.white_noise._multiband_epoch_members:
                dt_arr[members[:-1]] = 0.0

        return dt_arr

    def _get_R0_thresholds(self, obs, R0_cap_scale, R0_floor):
        R0_cap = R0_cap_scale * np.var(obs) if R0_cap_scale is not None else np.inf
        R0_floor_val = R0_floor * np.var(obs) if R0_floor is not None else -np.inf

        return R0_floor_val, R0_cap

    # =================================================================
    # run_mcmc
    # =================================================================

    def run_mcmc(self, obs, t, freq=None,
                 n_chains=10, T_max=100.0, target_accept=0.25,
                 n_burn=5000, n_samples=15000, thin=1, seed=None,
                 p_jump=0.1, p_toggle=0.1, max_jump=2,
                 prior_present=0.5,
                 R0_cap_scale=None, R0_floor=0.01,
                 verbose=True, store_chain_logps=True,
                 backend='c', vihola_mode='block',
                 swap_cadence=50,
                 fixed_orders=None,
                 keep_hot_samples=False):
        """
        Joint Bayesian inference over component presence, model orders,
        and parameters via product-space MCMC with parallel tempering.
        Delegates the sampling machinery to a Sampler instance.

        keep_hot_samples : bool, optional
            If True, also keep the state of the hottest chain.
            Default False (no extra memory cost).
        fixed_orders : tuple of (p, q), optional
            If given, disables the toggle and jump moves entirely
            and every chain is initialised directly at this order.
        """
        obs, t, freq = self._prepare_inputs(obs, t, freq)
        n = len(obs)

        if (self.timing_model.n_tm > 0
                and self.timing_model.design_rows.shape[0] != n):
            raise ValueError(
                f"timing_model has {self.timing_model.design_rows.shape[0]} "
                f"rows but there are {n} observations.")

        rng = np.random.default_rng(seed)

        # Constant arrays
        wk_cache = self._build_wk_cache(freqs=freq)
        dt_arr = self._init_dt_arr(tobs=t)

        # ---- Initialise backend ----
        self.backend = self._build_backend(backend, dt_arr, n)

        # Bounds, priors, temperatures, variance guards
        ba = self._make_bounds(obs, t, dt_arr)
        lo, hi = ba[:, 0], ba[:, 1]
        # R0 thresholds for component presence
        R0_floor_val, R0_cap = self._get_R0_thresholds(obs, R0_cap_scale, R0_floor)

        # ---- Build sampler ----
        smp = sampler.Sampler(
            n_chain=n_chains, d=self.d_total, model=self, 
            lo=lo, hi=hi, T_max=T_max,
            prior_present=prior_present,
            R0_cap=R0_cap, R0_floor_val=R0_floor_val, 
            obs=obs, dt_arr=dt_arr,
            wk_cache=wk_cache, backend=self.backend,
            target_accept=target_accept, max_jump=max_jump,
            vihola_mode=vihola_mode, swap_cadence=swap_cadence)
        self.smp = smp
        smp.init_chains(rng, pi_present=prior_present)

        if fixed_orders is not None:
            # Freeze the order: disable toggle/jump entirely, and force
            # every chain to start at fixed_orders. 
            # Redraw initial samples to match fixed orders
            p_toggle = 0.0
            p_jump = 0.0
            for k in range(n_chains):
                lp = smp.log_posterior(smp.theta[k], fixed_orders)
                if not np.isfinite(lp):
                    for _ in range(500):
                        th = rng.uniform(lo, hi)
                        lp = smp.log_posterior(th, fixed_orders)
                        if np.isfinite(lp):
                            smp.theta[k] = th
                            break
                    else:
                        raise RuntimeError(
                            f"Could not find a valid starting point at "
                            f"fixed_orders={fixed_orders} for chain {k} "
                            f"after 500 attempts -- check that this order "
                            f"is compatible with the prior bounds and "
                            f"R0 guards.")
                smp.orders_chain[k] = fixed_orders
                smp.logp[k] = lp

        # ---- Main loop ----
        n_kept = len(range(0, n_samples, thin))
        kept = np.empty((n_kept, self.d_total))
        kept_lp = np.empty(n_kept)
        kept_orders = []
        chain_logps_history = np.empty((n_kept, n_chains))
        if keep_hot_samples:
            hot_kept = np.empty((n_kept, self.d_total))
            hot_kept_lp = np.empty(n_kept)
            hot_kept_orders = []
        total = n_burn + n_samples

        iterator = (trange(total, disable=not verbose, desc="MCMC", unit="it", mininterval=2.0)
                    if verbose else range(total))
        i_kept = 0
        for it in iterator:
            smp.sweep(rng, it, n_burn, p_toggle, p_jump)

            if it >= n_burn and (it - n_burn) % thin == 0:
                # Only store post burn-in samples
                kept[i_kept] = smp.theta[0]
                kept_lp[i_kept] = smp.logp[0]
                kept_orders.append(smp.orders_chain[0])
                if keep_hot_samples:
                    # Store hot samples
                    hot_kept[i_kept] = smp.theta[-1]
                    hot_kept_lp[i_kept] = smp.logp[-1]
                    hot_kept_orders.append(smp.orders_chain[-1])

                if store_chain_logps:
                    chain_logps_history[i_kept] = smp.logp
                i_kept += 1

            if verbose and (it + 1) % max(total // 100, 1) == 0:
                phase = "burn" if it < n_burn else "sample"
                min_acc, med_acc, max_acc = (smp.acceptance_rates.min(),
                                             np.median(smp.acceptance_rates),
                                             smp.acceptance_rates.max())
                iterator.set_postfix_str(
                    f"{phase} acc=({min_acc:.3f}|{med_acc:.3f}|{max_acc:.3f}) "
                    f"jump={smp.jump_rate:.3f} toggle={smp.toggle_rate:.3f} "
                    f"logp={smp.logp[0]:.1f}", refresh=False)

        # ---- Store results ----
        self.samples = kept
        self.orders_samples = kept_orders
        self.log_posts = kept_lp

        self.keep_hot_samples = keep_hot_samples
        self.hot_samples = hot_kept if keep_hot_samples else None
        self.hot_orders_samples = hot_kept_orders if keep_hot_samples else None
        self.hot_log_posts = hot_kept_lp if keep_hot_samples else None

        self.chain_logps = (np.array(chain_logps_history)
                            if store_chain_logps else None)
        self.temps = smp.temps
        self.acceptance_rates = smp.acceptance_rates
        self.swap_rates = smp.swap_rates
        self.jump_rate = smp.jump_rate
        self.toggle_rate = smp.toggle_rate
        self.order_counts = Counter(kept_orders)

        # Presence probability of components
        self._build_p_present()

        # MAP
        self._build_maps()

        self._print_fit_summary(R0_floor_val, R0_cap, kept)

    def _build_maps(self):
        best_idx = np.argmax(self.log_posts)
        self.map_orders = list(self.orders_samples[best_idx])
        self.map_sample = self.samples[best_idx]
        self.map_components, self.map_mu, _ = self._theta_to_state(
            self.samples[best_idx], self.orders_samples[best_idx])

    def _build_p_present(self):
        self.p_present = np.zeros(len(self.components))
        for kk in range(len(self.components)):
            n_on = sum(1 for o in self.orders_samples if o[kk][0] > 0)
            self.p_present[kk] = n_on / len(self.orders_samples)

    def _print_fit_summary(self, R0_floor_val, R0_cap, kept):
        self.logger.info(f"\n  R0 bounds: [{R0_floor_val:.2e}, {R0_cap:.2e}]")
        self.logger.info(f"  accept rates: {np.round(self.acceptance_rates, 3)}")
        self.logger.info(f"  swap rates:   {np.round(self.swap_rates, 3)}")
        self.logger.info(f"  jump rate:    {self.jump_rate:.3f}")
        self.logger.info(f"  toggle rate:  {self.toggle_rate:.3f}")
        self.logger.info(f"  MAP orders:   {self.map_orders}")
        self.logger.info(f"\n  Component presence posterior:")
        for kk, comp in enumerate(self.components):
            self.logger.info(f"    {comp}: P(present) = {self.p_present[kk]:.3f}")
        self.logger.info(f"\n  Order posterior (top 10):")
        for orders, count in self.order_counts.most_common(10):
            self.logger.info(f"    {orders}: {count / len(kept):.3f}")

    # =================================================================
    # Thermodynamic integration
    # =================================================================

    def compute_log_evidence(self, method="ti"):
        if self.chain_logps is None:
            raise RuntimeError("Run run_mcmc(store_chain_logps=True) first.")
        if method != "ti":
            raise ValueError(f"Unknown method: {method!r}")
        betas = 1.0 / self.temps
        order = np.argsort(betas)
        betas_s = betas[order]
        mean_lp = self.chain_logps.mean(axis=0)[order]
        trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        log_Z = trapz(mean_lp, betas_s)
        half = len(self.chain_logps) // 2
        lz1 = trapz(self.chain_logps[:half].mean(axis=0)[order], betas_s)
        lz2 = trapz(self.chain_logps[half:].mean(axis=0)[order], betas_s)
        return log_Z, abs(lz1 - lz2) / 2.0

    # =================================================================
    # Input normalisation
    # =================================================================

    @staticmethod
    def _prepare_inputs(obs, t, freq):
        obs = np.asarray(obs, dtype=float)
        t = np.asarray(t, dtype=float)
        freq = (np.ones(len(obs), dtype=float) if freq is None
                else np.asarray(freq, dtype=float))
        return obs, t, freq
    
    # =================================================================
    # Posterior distribution
    # =================================================================

    def get_log_posterior(self, obs, t, freq=None,
                          R0_floor=0.01, R0_cap_scale=None,
                          backend='c', store=False):
        """
        Return (log_posterior_fn, bounds) for fixed orders.

        Builds a callable mapping a compact parameter vector (only the
        active parameters for the given orders) to the log-posterior value.
        Useful for fixed-order inference with an external optimiser or
        nested sampler.

        Parameters
        ----------
        orders : list of (p, q) tuples
            Fixed model orders, one per component. Use (0, 0) for absent
            components.
        obs, t, freq : arrays
            Observation data (same as run_mcmc).
        R0_floor : float
            Minimum stationary variance as a fraction of var(obs).
        backend : string
            Name of the backend to use for the Kalman filter evaluation ('c' or 'jax')

        Returns
        -------
        log_posterior_fn : callable
            log_posterior_fn(theta_active) -> float, with theta_active of
            shape (n_active,).
        bounds : (n_active, 2) array
            Prior bounds for each active parameter.
        """
        # Prepare inputs
        obs, t, freq = self._prepare_inputs(obs, t, freq)

        # Constant arrays
        wk_cache = self._build_wk_cache(freqs=freq)
        dt_arr = self._init_dt_arr(tobs=t)

        # Build backend
        backend = self._build_backend(backend, dt_arr, len(obs))

        ba = self._make_bounds(obs, t, dt_arr)
        lo, hi = ba[:, 0], ba[:, 1]        
        # R0 thresholds for component presence
        R0_floor_val, R0_cap = self._get_R0_thresholds(obs, R0_cap_scale, R0_floor)
        check_stat_var = (R0_cap < np.inf) or (R0_floor_val > -np.inf)

        def log_posterior_fn(theta, orders):
                mask = self._active_mask(orders)
                if (np.any(theta[mask] < lo[mask])
                        or np.any(theta[mask] > hi[mask])):
                    return -np.inf
                carma_objs, mu, wn_pars = self._theta_to_state(theta, orders)
                if carma_objs is None:
                    return -np.inf
                for c in carma_objs:
                    if (c is not None) and check_stat_var:
                        sv = c.stationary_variance()
                        if sv > R0_cap or sv < R0_floor_val:
                            return -np.inf
                ll = self._run_filter(
                    carma_objs, mu, obs, wk_cache, wn_pars,
                    backend, store=store)
                if store:
                    ll = ll[0]
                return ll if np.isfinite(ll) else -np.inf

        return log_posterior_fn, (lo, hi)
    
    def __repr__(self):
        comp_str = ", ".join(repr(c) for c in self.components)
        mu_comp_str = ", ".join(repr(c) for c in self.mu_components)
        return (f"Model(\n"
                f"  components=[{comp_str}],\n"
                f"  mu components=[{mu_comp_str}],\n"
                f"  white_noise={self.white_noise!r},\n"
                f"  timing_model={self.timing_model!r},\n"
                f")")