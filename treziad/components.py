import warnings
from functools import cached_property

import astropy.constants as const
import astropy.units as u
import numpy as np

from . import utils
from .priors import config_priors

# =====================================================================
# TimingModel  (and _NullTimingModel null-object)
# =====================================================================

class _NullTimingModel:
    """
    Null-object representing "no timing model marginalisation".

    Satisfies the same interface as TimingModel so the rest of the code
    never needs to branch on isinstance checks.
    """
    n_tm = 0
    marginalizes_mu = False

    @property
    def design_rows(self):
        return None

    def __repr__(self):
        return "_NullTimingModel()"


class TimingModel:
    """
    Timing-model marginalisation via the exact initial (diffuse) Kalman filter.

    The design matrix M (n_toa, n_par) is orthonormalised internally via
    SVD so that the augmented Kalman filter stays well-conditioned. The
    flat prior on the timing parameters is invariant under this
    reparameterisation: the marginal likelihood changes only by an
    additive constant that cancels in posterior ratios.

    The constant column of M absorbs the mean level mu, so mu is dropped
    from the parameter vector when a TimingModel is used.

    Parameters
    ----------
    design_matrix : array_like (n_toa, n_par)
        Timing-model design matrix (e.g. ``psr.Mmat``).
    rcond : float
        Columns whose singular value is below ``rcond * S_max`` are
        discarded (rank-deficiency guard).

    Attributes
    ----------
    n_tm : int
        Number of retained orthonormal columns.
    marginalizes_mu : bool
        True when M contains a constant column (detected automatically);
        mu is then absorbed by M and dropped from the parameter vector.
    """

    def __init__(self, design_matrix, rcond=1e-30, normalize=True):
        M = np.asarray(design_matrix, dtype=float).copy()
        if M.ndim != 2:
            raise ValueError("design_matrix must be 2-D (n_toa, n_par)")
        # Remove mu from the fit if constant column in M
        self.marginalizes_mu = utils.has_constant_column(M)

        if normalize:
            # Normalize the design matrix columns
            M /= np.linalg.norm(M, axis=0)

        # NOTE: SVD/normalization add a constant (determinant) term to the likelihood
        #       that should be added for accurate "absolute" evidence calculation
        self._U = self._orthonormalise(M, rcond)   # (n_toa, n_tm)
        if self._U.shape[1] == 0:
            raise ValueError(
                "design_matrix has rank 0 after SVD truncation.")

    @staticmethod
    def _orthonormalise(M, rcond):
        U, S, _ = np.linalg.svd(M, full_matrices=False)
        keep = S > rcond * S.max()
        if np.sum(keep) < M.shape[1]:
            # NOTE: We find huge factors between singular values (~1e21)
            warnings.warn(f"WARNING: We only keep the orthonormal columns of U: {keep}, after SVD. \
                          The singular values of Mmat are: {S}")
        return U[:, keep]

    @property
    def n_tm(self):
        return self._U.shape[1]

    @property
    def design_rows(self):
        """
        Return the (n_toa, n_tm) orthonormal design matrix.
        """
        return self._U

    def __repr__(self):
        return f"TimingModel(n_toa={self._U.shape[0]}, n_tm={self.n_tm})"
    
# =====================================================================
# MuComponent
# =====================================================================


class MuComponent:
    """
    Class to handle deterministic signals

    Parameters
    ----------
    delay_func : function (n_par)
        Delay function associated with the component
    tm : If provided, defines the mu component according to the presence or not of
    timing model marginalization 

    Attributes
    ----------
    delay_func : function (n_par)
        Delay function associated with the component
    Npar : Number of parameters over which delay_func depends
    """

    def __init__(self, name=None, 
                 delay_func=None, tm: TimingModel = None,
                 bounds=None):
        if delay_func is None and tm is None:
            raise ValueError(
                "You must provide either a delay_func or a tm class.")

        if delay_func is None:
            # Define the MuComponent by default: nothing if TMM, a constant otherwise
            if tm.marginalizes_mu:
                self.name = "null"
                self.delay_func = lambda *_: 0.0
                self.Npar = 0
                self.bounds = None
                self.par_names = []
            else:
                # Constant function
                self.name = "constant"
                self.delay_func = lambda mu: mu
                self.Npar = 1
                self.bounds = [config_priors['mu']] # us
                self.par_names = [self.name + '_mu']
                
        else:
            if name is None:
                raise ValueError(
                    "You must provide a name for any customized MuComponent.")
            self.name = name
            if bounds is None:
                raise ValueError(
                    "You must provide bounds for any customized MuComponent.")
            self.bounds = bounds

            self.delay_func = delay_func
            self.par_names = self.get_par_names()
            self.Npar = len(self.par_names)
            

    def get_par_names(self):
        pars = utils.getParNamesFromSignature(self.delay_func)
        return [f'{self.name}_{par}' for par in pars]

    def delay(self, pars):
        return self.delay_func(*pars)

    @staticmethod
    def constant_mu_prior(obs):
        """ Compute a prior on the mean given observations (NOTE: not very Bayesian) """
        emp_mean = np.mean(obs)
        obs_std = max(np.std(obs), 1e-6)
        return (emp_mean - 10 * obs_std, emp_mean + 10 * obs_std)

    def __repr__(self):
        return f"MuComponent({self.name}, n_par={self.Npar})"


# =====================================================================
# CARMAComponent
# =====================================================================

class CARMAComponent:
    """
    A single CARMA(p, q) latent process with a frequency-dependent weight.

    Parameters
    ----------
    weight    : callable (f -> scalar)
        Weight function applied to this component's contribution at
        frequency f.  For a plain CARMA: ``lambda f: 1.0``.
    max_order : int
        Maximum AR order explored during ``Model.run_mcmc``.
        Valid orders are all (p, q) with 1 ≤ p ≤ max_order and 0 ≤ q < p.

    Attributes set by Model.run_mcmc
    ----------------------------------------
    order : (p, q) or None
        The MAP order after model selection.
    """

    def __init__(self, name, weight, max_order):
        self.name = name
        self.weight = weight
        self.max_order = max_order
        self.order = None

    # ---- order enumeration ------------------------------------------
    @cached_property
    def valid_orders(self):
        """All (p, q) with 1 <= p <= max_order and 0 <= q < p."""
        return [(p, q)
                for p in range(1, self.max_order + 1)
                for q in range(p)]

    def n_params(self, p, q):
        """p AR roots + q MA roots + log sigma^2."""
        return p + q + 1
    
    # ---- measurement-vector contribution ----------------------------

    def b_tilde_weighted(self, carma_obj, wk):
        """
        Return the (n, p) weighted measurement-vector array.

        Row i is  w_k(f_i) * b_tilde_k,  where b_tilde_k is the rotated
        MA vector of ``carma_obj``.

        Parameters
        ----------
        carma_obj : CARMA
        wk        : (n,) array of pre-computed weights w_k(f_i).

        Returns
        -------
        (n, p) complex array.
        """
        return wk[:, None] * carma_obj.b_tilde[None, :]         # (n, p)

    def set_prior_bounds(self, obs, T_span, dt_eff, obs_based=False):
        if obs_based:
            # NOTE: we go a bit lower than 1/Tspan here
            lfl = np.log(1.0 / (2.0 * T_span))
            lfh = np.log(1.0 / (2.0 * dt_eff))
            ln_a_min = lfl + np.log(2 * np.pi)
            ln_a_max = lfh + np.log(2 * np.pi)
            # Extend lower bound by ×5 to allow high-Q peaks (Q = ω/γ)
            ln_g_min = ln_a_min - np.log(10)
            ln_g_max = ln_a_max

            # ln_sigma2 bounds
            ls2c = np.log(max(np.var(obs), 1e-10))
            ln_sig2_min, ln_sig2_max = ls2c - np.log(100), ls2c + np.log(100)
        else:
            ln_g_min, ln_g_max       = config_priors['ln_Re_root']
            ln_a_min, ln_a_max       = config_priors['ln_Im_root']
            ln_sig2_min, ln_sig2_max = config_priors['ln_sigma2']

        bounds = []
        p_max = self.max_order
        for i in range(p_max):
            bounds.append((ln_g_min, ln_g_max) if i % 2 == 0
                            else (ln_a_min, ln_a_max))
        for i in range(p_max - 1):
            # Same prior form for MA roots
            bounds.append((ln_g_min, ln_g_max) if i % 2 == 0
                            else (ln_a_min, ln_a_max))
        bounds.append((ln_sig2_min, ln_sig2_max))
        
        self.bounds = bounds

    def __repr__(self):
        order_str = f"order={self.order}" if self.order else "order=None"
        return f"CARMAComponent(name={self.name}, max_order={self.max_order}, {order_str})"

### For DM component

# Dispersion constant: 2.41e-4 MHz^{-2} . pc . cm^{-3} / s
K_DM = 4 * np.pi * const.eps0 * 2 * np.pi * const.m_e * const.c / const.e.si ** 2

def DM_pref(nu_ref=1400 * u.MHz, unit=u.us):
    """Compute the numerical prefactor that verify:
    y_{DM, i} = DM_pref * (nu_ref / nu)^2 * dDM_i / (1 pc . cm^{-3})
    Can be useful to convert DM timing residuals to DM errors.

    Args:
        nu_ref (float, optional): Reference radio frequency. Defaults to 1400*u.MHz.
        unit (astropy unit, optional): Units to use. Defaults to u.us.
    """
    return (
        1 * const.pc / u.cm ** 3 /
        (K_DM * nu_ref ** 2)
    ).to(unit)