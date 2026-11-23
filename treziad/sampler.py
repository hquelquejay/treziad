import warnings
from collections import defaultdict

import numpy as np

# =====================================================================
# Vihola Robust Adaptive Metropolis (RAM) covariance update
# =====================================================================
# Reference: Vihola (2012), "Robust Adaptive Metropolis Algorithm with
# Covariance Matrix Adaptation".
#
# After each Metropolis step, update the Cholesky factor S of the
# proposal covariance so that the acceptance rate converges towards a
# target alpha_star:
#
#   S_new = S @ chol(I + eta_n * (alpha - alpha_star) * u_hat u_hat^T)
#
# where eta_n = min(1, d / n^(2/3)) is a decreasing learning rate.
# Only applied during burn-in; frozen afterwards.

def _vihola_update(S, u, alpha, target, step, eta_exp=2.0/3.0):
    """
    Update the Cholesky factor S of the proposal covariance.

    Parameters
    ----------
    S       : (d, d) lower-triangular Cholesky factor of proposal covariance.
    u       : (d,) standardised proposal direction used in this step.
    alpha   : float, acceptance probability of this step.
    target  : float, target acceptance probability (0.25).
    step    : int, current iteration (1-indexed) -- global sweep index in
              'global' mode, local per-block visit count in 'block' mode.
    eta_exp : float, exponent for learning rate decay (default 2/3).

    Returns
    -------
    S_new : (d, d) updated Cholesky factor.
    """
    d = S.shape[0]
    # Learning rate: large at the beginning, decays as 1/step^(2/3)
    eta = min(1.0, d / float(step) ** eta_exp)
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return S  # degenerate step, skip
    u_hat = u / norm  # unit direction
    # Scaling coefficient: positive if we accepted more than target
    # (proposal too small, need to grow), negative otherwise
    coeff = eta * (alpha - target)
    # Safety: if coeff ~ -1, the inner matrix I + coeff * u_hat u_hat^T
    # becomes singular or negative-definite. Clamp to avoid that.
    if (1.0 + coeff) <= 1e-8:
        coeff = -1.0 + 1e-6
    # Rank-1 update of S S^T:
    #   S_new S_new^T = S (I + coeff * u_hat u_hat^T) S^T
    M = np.eye(d) + coeff * np.outer(u_hat, u_hat)
    try:
        L = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        warnings.warn("Cannot Cholesky decompose the M matrix, \
                      the Vihola update of the covariance is aborted...")
        return S  # numerical issue, skip this adaptation step
    return S @ L


# ---- module-level helpers -------------------------------

def pi_present_init(prior_present, components):
    if np.isscalar(prior_present):
        return [float(prior_present)] * len(components)
    return [float(x) for x in prior_present]


def log_prior_odds_init(pi_present):
    return [np.log(pi / (1.0 - pi)) if 0 < pi < 1
            else (np.inf if pi >= 1 else -np.inf)
            for pi in pi_present]


def temp_ladder_init(n_chain, T_max):
    return (np.array([1.0]) if n_chain == 1
            else np.logspace(0, np.log10(T_max), n_chain))


def valid_neighbors(p, q, p_max, max_jump=2, max_diag_jump=1):
    """Valid (p', q') neighbors of (p, q) with p >= 1."""
    neighbors = []
    # Move only p or only q
    for delta in range(1, max_jump + 1):
        p_up = p + delta
        if p_up <= p_max and q < p_up:
            neighbors.append((p_up, q))
        p_down = p - delta
        if p_down >= 1 and q < p_down:
            neighbors.append((p_down, q))
        q_up = q + delta
        if q_up < p:
            neighbors.append((p, q_up))
        q_down = q - delta
        if q_down >= 0:
            neighbors.append((p, q_down))

    # Move both p and q
    for dp in range(-max_diag_jump, max_diag_jump + 1):
        if dp == 0:
            continue
        for dq in range(-max_diag_jump, max_diag_jump + 1):
            if dq == 0:
                continue
            p_new, q_new = p + dp, q + dq
            if 1 <= p_new <= p_max and 0 <= q_new < p_new:
                neighbors.append((p_new, q_new))

    return neighbors

_VALID_VIHOLA_MODES = ('global', 'block')

# ---- Sampler --------------------------------------------------------

class Sampler:
    """
    Product-space MCMC sampler with parallel tempering.

    Owns the per-chain state (theta, orders, log-posterior), the proposal
    Cholesky factor(s), and all acceptance counters.

    Parameters
    ----------
    n_chain : int
    d : int
        Parameter-space dimension.
    model : Model
        Provides _active_mask, _theta_to_state,
        _run_filter, _sample_theta0, and .components.
    lo, hi : (d,) arrays
        Prior bounds.
    temps : (n_chain,) array
        Temperature ladder (temps[0] = 1 is the cold chain).
    log_prior_odds : list of float
        Per-component log prior odds for presence toggles.
    R0_cap, R0_floor_val : float
        Stationary-variance guards.
        NOTE: using non-default values requires a careful handling in the sampler 
              MH ratio for the toggle move (not currently supported).
    obs, dt_arr, wk_cache : likelihood inputs forwarded to _run_filter.
    backend : Backend object
    target_accept : float
    max_jump : int
    vihola_mode : {'global', 'block'}, default 'block'
        Which proposal-covariance strategy to use for the within-model
        Metropolis step:

    'global' : a single (d, d) Cholesky factor per chain
        (``self.S[k]``, a plain ndarray), shared across every RJMCMC
        order ever visited. Simple, but the same coordinates get
        adapted under different regimes (different orders active),
        diluting Vihola's learning: a rarely-visited order inherits an
        already-decayed learning rate from orders visited far more
        often, and cross terms between coordinate blocks that are only
        jointly active for some orders mix stale correlation estimates
        from unrelated regimes.

    'block' : one independent Cholesky factor per (component, order)
        pair, of size (p+q+1, p+q+1), plus one 'rest' block covering
        the always-active parameters (mu + white noise). Blocks are
        created lazily and stored in ``self.S[k]`` (a dict keyed by
        ``(k_comp, p, q)`` or the string ``'rest'``), each with its own
        visit counter in ``self.S_visits[k]`` used as the local `step`
        argument to Vihola's decaying learning rate.
    """

    def __init__(self, n_chain, d, model, lo, hi, T_max,
                 prior_present,
                 obs, dt_arr, wk_cache,
                 backend, 
                 R0_cap=np.inf, R0_floor_val=-np.inf,
                 target_accept=0.25, max_jump=2, max_diag_jump=1,
                 vihola_mode='block', swap_cadence=50):
        if vihola_mode not in _VALID_VIHOLA_MODES:
            raise ValueError(
                f"vihola_mode must be one of {_VALID_VIHOLA_MODES}, "
                f"got {vihola_mode!r}.")
        self.vihola_mode = vihola_mode
        self.n_chain = n_chain
        self.d = d
        self.model = model
        self.lo = lo
        self.hi = hi
        self.T_max = T_max
        self.temps = temp_ladder_init(self.n_chain, T_max)
        self.betas = 1.0 / self.temps
        # Define prior odds for each component's presence
        pi_present = pi_present_init(prior_present, model.components)
        self.log_prior_odds = log_prior_odds_init(pi_present)
        # Stationary variance bounds for valid CARMA components
        self.R0_cap         = R0_cap
        self.R0_floor_val   = R0_floor_val
        self.check_stat_var = (R0_cap < np.inf) or (R0_floor_val > -np.inf)

        self.obs = obs
        self.dt_arr = dt_arr
        self.wk_cache = wk_cache
        self.backend = backend
        self.target_accept = target_accept
        self.max_jump = max_jump
        self.max_diag_jump = max_diag_jump
        self.swap_cadence = swap_cadence
        self.n_comp = len(model.components)

        # ---- Per-chain state (set by init_chains) ----
        self.theta = None
        self.orders_chain = None
        self.logp = None
        self.S = None            # ndarray (global) or list of dicts (block)
        self.S_visits = None     # None (global) or list of dicts (block)

        # ---- Acceptance counters ----
        self.acc = np.zeros(n_chain)
        self.att = np.zeros(n_chain)
        self.sw_acc = np.zeros(max(n_chain - 1, 1))
        self.sw_att = np.zeros(max(n_chain - 1, 1))
        self.jump_acc = self.jump_att = 0
        self.toggle_acc = self.toggle_att = 0

        # Pre-cache the valid-neighbors for each component of the model
        self.neighbor_cache = self._build_neighbor_cache(max_jump, max_diag_jump)

    # -----------------------------------------------------------------
    # Posterior
    # -----------------------------------------------------------------

    def log_posterior(self, theta, orders):
        mask = self.model._active_mask(orders)
        if (np.any(theta[mask] < self.lo[mask])
                or np.any(theta[mask] > self.hi[mask])):
            return -np.inf
        carma_objs, mu, wn_pars = self.model._theta_to_state(theta, orders)
        if carma_objs is None:
            # Invalid carma components (e.g. too close roots)
            return -np.inf
        for c in carma_objs:
            if (c is not None) and self.check_stat_var:
                sv = c.stationary_variance()
                if sv > self.R0_cap or sv < self.R0_floor_val:
                    return -np.inf
        ll = self.model._run_filter(
            carma_objs, mu, self.obs, self.wk_cache, wn_pars,
            self.backend)
        return ll if np.isfinite(ll) else -np.inf

    # -----------------------------------------------------------------
    # Block-covariance helpers (only used in vihola_mode='block')
    # -----------------------------------------------------------------

    def _comp_block_idx(self, k_comp, p, q):
        """
        Index array (not a slice: AR/MA/log-sigma2 are not contiguous in
        the padded theta) of the active coordinates of component
        ``k_comp`` at order ``(p, q)``.
        """
        ar_slice, ma_slice, log_s2_idx = self.model._slice_cache[(k_comp, p, q)]
        return np.r_[np.arange(ar_slice.start, ar_slice.stop),
                     np.arange(ma_slice.start, ma_slice.stop),
                     log_s2_idx]

    @property
    def _rest_idx(self):
        """Index array of the always-active coordinates (mu + white noise)."""
        return np.arange(self.model.no_carma_start_idx, self.d)

    def _active_blocks(self, orders):
        """
        List of (block_key, idx) for the blocks active under ``orders``:
        one per active CARMA component, plus the 'rest' block.
        """
        blocks = []
        for k_comp, (p, q) in enumerate(orders):
            if p == 0:
                continue
            blocks.append(((k_comp, p, q), self._comp_block_idx(k_comp, p, q)))
        blocks.append(('rest', self._rest_idx))
        return blocks

    def _get_block_S(self, k, block_key, size):
        """
        Fetch the Cholesky factor for chain ``k`` / ``block_key``,
        creating it (isotropic, matching the global-mode init scale) on
        first visit.
        """
        if block_key not in self.S[k]:
            self.S[k][block_key] = 0.01 * np.eye(size)
            self.S_visits[k][block_key] = 0
        return self.S[k][block_key]

    # -----------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------

    def init_cov(self, var_i=0.01):
        """
        'global' : one (d, d) isotropic matrix per chain (ndarray).
        'block'  : one empty dict per chain, populated lazily as new
                   (component, order) blocks are first visited.
        """
        if self.vihola_mode == 'global':
            return np.stack([var_i * np.eye(self.d)] * self.n_chain)
        return [dict() for _ in range(self.n_chain)]

    def init_chains(self, rng, pi_present=0.5):
        """Draw a valid (finite log-posterior) starting point per chain."""
        theta = np.zeros((self.n_chain, self.d))
        orders_chain = [None] * self.n_chain
        logp = np.full(self.n_chain, -np.inf)

        for k in range(self.n_chain):
            for _ in range(500):
                th, ord_ = self.model._sample_theta0(
                    rng, self.lo, self.hi, 
                    prior_present=pi_present)
                lp = self.log_posterior(th, ord_)
                if np.isfinite(lp):
                    theta[k], orders_chain[k], logp[k] = th, ord_, lp
                    break
            if orders_chain[k] is None:
                # Fallback: minimal (1, 0) model per component
                orders_chain[k] = tuple((1, 0) for _ in self.model.components)
                theta[k] = rng.uniform(self.lo, self.hi)
                logp[k] = self.log_posterior(theta[k], orders_chain[k])

        self.theta = theta
        self.orders_chain = orders_chain
        self.logp = logp
        self.S = self.init_cov()
        if self.vihola_mode == 'global':
            self.S_visits = None
        else:
            self.S_visits = [dict() for _ in range(self.n_chain)]

    def _build_neighbor_cache(self, max_jump, max_diag_jump):
        """Precompute neighbor lists for every valid (component, p, q)."""
        cache = {}
        for k, comp in enumerate(self.model.components):
            p_max = comp.max_order
            for p, q in comp.valid_orders:
                cache[(k, p, q)] = tuple(
                    valid_neighbors(p, q, p_max, max_jump, max_diag_jump)
                )
        return cache

    # -----------------------------------------------------------------
    # Moves (each mutates chain k in-place, updates counters)
    # -----------------------------------------------------------------

    def _resample_phantom(self, k, rng):
        """Refresh inactive (phantom) parameters from the prior."""
        mask = self.model._active_mask(self.orders_chain[k])
        self.theta[k][~mask] = rng.uniform(self.lo[~mask], self.hi[~mask])

    def _toggle_move(self, k, rng):
        """Flip a random component on/off."""
        # Choose a component
        k_comp = int(rng.integers(self.n_comp))
        # Extract its current order
        p_cur, _ = self.orders_chain[k][k_comp]
        # Store the proposed orders (only the k_comp order will be changed)
        new_orders = list(self.orders_chain[k])
        # Extract temperature of the chain
        beta = self.betas[k]

        # Compute the log acceptance ratio
        if p_cur > 0:
            # Turn component off
            new_orders[k_comp] = (0, 0)
            new_orders = tuple(new_orders)
            lp_prop = self.log_posterior(self.theta[k], new_orders)
            la = (beta * (lp_prop - self.logp[k]) - self.log_prior_odds[k_comp]
                if np.isfinite(lp_prop) else -np.inf)
            prop_theta = self.theta[k]
        else:
            # Turn component on with a random order
            orders_list = self.model.components[k_comp].valid_orders
            p_new, q_new = orders_list[int(rng.integers(len(orders_list)))]
            new_orders[k_comp] = (p_new, q_new)
            new_orders = tuple(new_orders)

            prop_theta = self.theta[k]
            lp_prop = self.log_posterior(prop_theta, new_orders)

            la = (beta * (lp_prop - self.logp[k]) + self.log_prior_odds[k_comp]
                if np.isfinite(lp_prop) else -np.inf)

        alpha = min(1.0, np.exp(min(la, 0.0)))
        if rng.random() < alpha:
            self.theta[k] = prop_theta
            self.orders_chain[k] = new_orders
            self.logp[k] = lp_prop
            self.toggle_acc += 1
        self.toggle_att += 1

    def _jump_move(self, k, rng):
        """Change (p, q) of a present component."""

        # Choose a component
        k_comp = int(rng.integers(self.n_comp))
        p_cur, q_cur = self.orders_chain[k][k_comp]
        if p_cur == 0:
            # If inactive, do nothing
            self.jump_att += 1
            return

        neighbors = self.neighbor_cache[(k_comp, p_cur, q_cur)]
        if not neighbors:
            # No valid neighbors
            self.jump_att += 1
            return

        # Choose one with uniform weighting
        p_new, q_new = neighbors[rng.integers(len(neighbors))]
        # Get the prior weight in each direction
        n_cur = len(neighbors)
        n_new = len(self.neighbor_cache[(k_comp, p_new, q_new)])

        new_orders = list(self.orders_chain[k])
        new_orders[k_comp] = (p_new, q_new)
        new_orders = tuple(new_orders)
        lp_prop = self.log_posterior(self.theta[k], new_orders)
        beta = self.betas[k]
        la = (beta * (lp_prop - self.logp[k]) + np.log(n_cur / n_new)
              if np.isfinite(lp_prop) else -np.inf)

        alpha = min(1.0, np.exp(min(la, 0.0)))
        if rng.random() < alpha:
            self.orders_chain[k] = new_orders
            self.logp[k] = lp_prop
            self.jump_acc += 1
        self.jump_att += 1

    def _metropolis_move(self, k, rng, it, n_burn):
        if self.vihola_mode == 'global':
            self._metropolis_move_global(k, rng, it, n_burn)
        else:
            self._metropolis_move_block(k, rng, it, n_burn)

    def _metropolis_move_global(self, k, rng, it, n_burn):
        """Within-model Metropolis step, single covariance shared by
        every active parameter regardless of the current order."""
        mask = self.model._active_mask(self.orders_chain[k])
        u = rng.standard_normal(self.d)
        # Do not move inactive parameters
        u[~mask] = 0.0
        prop = self.theta[k].copy()
        delta = self.S[k] @ u
        prop[mask] += delta[mask]

        lp_prop = self.log_posterior(prop, self.orders_chain[k])
        beta = self.betas[k]
        la = (beta * (lp_prop - self.logp[k])
              if np.isfinite(lp_prop) else -np.inf)
        alpha = min(1.0, np.exp(min(la, 0.0)))
        accepted = rng.random() < alpha
        if accepted:
            self.theta[k] = prop
            self.logp[k] = lp_prop
            self.acc[k] += 1
        self.att[k] += 1

        if it < n_burn:
            self.S[k] = _vihola_update(
                self.S[k], u, alpha, self.target_accept, it + 1)

    def _metropolis_move_block(self, k, rng, it, n_burn):
        """
        Within-model Metropolis step, using an independent
        (block-diagonal) Cholesky factor per active (component, order)
        block plus one for the 'rest' block (mu + white noise), each
        adapted via its own local Vihola recursion.
        """
        orders = self.orders_chain[k]
        blocks = self._active_blocks(orders)

        prop = self.theta[k].copy()
        u_of_block = {}
        for block_key, idx in blocks:
            # Jump per block
            S_block = self._get_block_S(k, block_key, len(idx))
            u = rng.standard_normal(len(idx))
            prop[idx] += S_block @ u
            u_of_block[block_key] = (u, idx)

        lp_prop = self.log_posterior(prop, orders)
        beta = self.betas[k]
        la = (beta * (lp_prop - self.logp[k])
              if np.isfinite(lp_prop) else -np.inf)
        alpha = min(1.0, np.exp(min(la, 0.0)))
        accepted = rng.random() < alpha
        if accepted:
            self.theta[k] = prop
            self.logp[k] = lp_prop
            self.acc[k] += 1
        self.att[k] += 1

        if it < n_burn:
            for block_key, (u, idx) in u_of_block.items():
                self.S_visits[k][block_key] += 1
                self.S[k][block_key] = _vihola_update(
                    self.S[k][block_key], u, alpha, self.target_accept,
                    self.S_visits[k][block_key])

    def _swap_moves(self, rng):
        """Even/odd adjacent-chain replica exchange (swaps theta, logp, orders)."""
        # Randomly choose even (0) or odd (1) phase to maintain detailed balance
        start = rng.integers(2)
        
        # i is the lower index, j is the upper index of the non-overlapping pairs
        i = np.arange(start, self.n_chain - 1, 2)
        j = i + 1

        if len(i) == 0:
            return

        # Vectorized acceptance probability for all proposed pairs
        ls = (self.betas[j] - self.betas[i]) * (self.logp[i] - self.logp[j])
        
        # Evaluate which swaps are accepted
        accept = np.log(rng.random(len(i)) + 1e-300) < ls

        # Update attempt counters
        self.sw_att[i] += 1
        
        # Filter down to the indices that were actually accepted
        acc_i = i[accept]
        acc_j = j[accept]

        # Update acceptance counters
        self.sw_acc[acc_i] += 1

        # Perform the swaps
        for idx_i, idx_j in zip(acc_i, acc_j):
            # Swap theta (using .copy() prevents memory view corruption if they are ndarrays)
            temp_theta = self.theta[idx_i].copy()
            self.theta[idx_i] = self.theta[idx_j]
            self.theta[idx_j] = temp_theta
            
            # Swap logp
            temp_logp = self.logp[idx_i]
            self.logp[idx_i] = self.logp[idx_j]
            self.logp[idx_j] = temp_logp
            
            # Swap orders_chain
            self.orders_chain[idx_i], self.orders_chain[idx_j] = (
                self.orders_chain[idx_j], self.orders_chain[idx_i]
            )

    # -----------------------------------------------------------------
    # One full sweep
    # -----------------------------------------------------------------

    def sweep(self, rng, it, n_burn, p_toggle, p_jump):
        """One MCMC iteration: per-chain moves + swap moves."""
        for k in range(self.n_chain):
            self._resample_phantom(k, rng)
            r = rng.random()
            if r < p_toggle:
                self._toggle_move(k, rng)
            elif r < p_toggle + p_jump:
                self._jump_move(k, rng)
            else:
                self._metropolis_move(k, rng, it, n_burn)

        if it % self.swap_cadence == 0:
            self._swap_moves(rng)

    # -----------------------------------------------------------------
    # Rate reporting
    # -----------------------------------------------------------------

    @property
    def acceptance_rates(self):
        return self.acc / np.maximum(self.att, 1)

    @property
    def swap_rates(self):
        return self.sw_acc / np.maximum(self.sw_att, 1)

    @property
    def jump_rate(self):
        return self.jump_acc / max(self.jump_att, 1)

    @property
    def toggle_rate(self):
        return self.toggle_acc / max(self.toggle_att, 1)