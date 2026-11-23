"""
carma.py - Continuous-time ARMA model.

Stores the parameters of a CARMA(p, q) process and all the quantities
needed by the Kalman filter. Notations follow Kelly et al. 2014.
"""

from functools import cached_property

import numpy as np
from scipy.linalg import expm

from . import utils

# ---- pathology guard ---------------

def _roots_ok(roots, sep_min=1e-3):
        """
        Return False if any root is near-degenerate.

        Near-degenerate: two roots closer than sep_min (Vandermonde blow-up).
        """
        return utils.check_sep(roots, sep_min)

# ---- root / polynomial utilities --------------------------------

def roots_from_theta(root_theta, order):
    """
    Decode root-parameterised sub-vector into an array of roots.

    Pairs (log γ, log ω) → −γ ± iω  (complex-conjugate pair).
    Lone real: log γ              → −γ.
    """
    n_pairs = order // 2
    roots = np.empty(order, dtype=complex)
    
    # Vectorized handling of complex conjugate pairs
    if n_pairs > 0:
        gammas = np.exp(root_theta[0:2*n_pairs:2])
        omegas = np.exp(root_theta[1:2*n_pairs:2])
        roots[0:2*n_pairs:2] = -gammas + 1j * omegas
        roots[1:2*n_pairs:2] = -gammas - 1j * omegas
    
    # Handle odd real root
    if order % 2 == 1:
        roots[-1] = -np.exp(root_theta[-1])
    
    return roots

def poly_from_roots(roots):
    """
    Roots → polynomial coefficients [α_0, …, α_{p}] (ascending).

    NOTE: np.poly returns descending [c_p, c_{p-1}, …, c_0]
    """
    return np.real(np.poly(roots))[::-1]

class CARMA:
    """CARMA(p, q) process with its state-space representation."""

    def __init__(self, sigma_2: float):
        self.sigma_2 = sigma_2

    @classmethod
    def from_coefficients(
        cls,
        alphas: np.ndarray,
        betas: np.ndarray,
        sigma_2: float,
    ):
        obj = cls(sigma_2)

        obj.alphas = np.asarray(alphas, dtype=float)
        obj.betas  = np.asarray(betas, dtype=float)
        obj.p = obj.alphas.shape[0]
        obj.q = obj.betas.shape[0] - 1
        obj.ar_roots = np.linalg.eigvals(obj.A)
        obj.b_tilde  = obj.b @ obj.U
        return obj

    @classmethod
    def from_roots(
        cls,
        ar_roots: np.ndarray,
        ma_roots: np.ndarray,
        sigma_2: float,
    ):
        obj = cls(sigma_2)

        obj.ar_roots = np.asarray(ar_roots, dtype=complex)
        obj.ma_roots = np.asarray(ma_roots, dtype=complex)
        obj.p = obj.ar_roots.shape[0]
        obj.q = obj.ma_roots.shape[0]
        obj.b_tilde = obj._b_tilde_from_roots()
        return obj  

    @classmethod
    def from_theta(cls, theta_comp, p, q):
        """Build from a compact (p+q+1,) vector [AR | MA | log_sigma2]."""
        return cls._from_parts(theta_comp[:p], theta_comp[p:p+q], theta_comp[-1], p, q)

    @classmethod
    def from_padded_theta(cls, theta, ar_slice, ma_slice, log_s2_idx, p, q):
        """Build directly from slices into the padded product-space theta"""
        return cls._from_parts(theta[ar_slice], theta[ma_slice], theta[log_s2_idx], p, q)

    @classmethod
    def _from_parts(cls, ar_theta, ma_theta, log_sigma2, p, q):
        """
        Build a CARMA(p, q) from root-parameterised sub-vectors.

        Pairs (log gamma, log omega) -> -gamma +/- i*omega for the AR and
        MA roots; a trailing real root (odd order) is -exp(log gamma).
        Returns None if the AR roots fail the pathology check (near-degenerate), 
        which signals an invalid proposal to the caller.

        Parameters
        ----------
        ar_theta : (p,) array
            AR roots
        ma_theta : (q,) array
            MA roots
        log_sigma2 : float
            log sigma^2
        p, q : int
            AR and MA orders.

        Returns
        -------
        CARMA or None
        """
        ar_roots = roots_from_theta(ar_theta, p)

        if (not _roots_ok(ar_roots)):
                    # Ensure stationarity
                    return None

        if q == 0:
            ma_roots = np.empty(0)
        else:
            ma_roots = roots_from_theta(ma_theta, q)
            if (not _roots_ok(ma_roots)):
                # Ensure minimum phase of the CARMA
                return None

        return cls.from_roots(ar_roots=ar_roots, ma_roots=ma_roots, 
                              sigma_2=np.exp(log_sigma2))

    @cached_property
    def alphas(self):
        return poly_from_roots(self.ar_roots)[:-1]

    @cached_property
    def betas(self):
        if self.q == 0:
            return np.array([1.0])
        betas_raw = poly_from_roots(self.ma_roots)
        return betas_raw / betas_raw[0]

    @cached_property
    def A(self):
        """Companion matrix of the AR polynomial."""
        A = np.zeros((self.p, self.p))
        A[:-1, 1:] = np.eye(self.p - 1)
        A[-1, :] = -self.alphas
        return A

    @cached_property
    def U(self):
        """Rotation matrix to diagonalize A."""
        return self.ar_roots ** np.arange(self.p)[:, None]

    # @cached_property
    # def U_inv(self):
    #     return np.linalg.inv(self.U)

    @cached_property
    def b(self):
        """Measurement vector."""
        b = np.zeros(self.p)
        b[:self.q + 1] = self.betas
        return b

    @cached_property
    def e(self):
        """Input vector"""
        e = np.zeros((self.p, 1))
        e[-1, 0] = np.sqrt(self.sigma_2)
        return e

    def _b_tilde_from_roots(self):
        """Rotated measurement vector: U^{\dagger}.b"""
        if self.q == 0:
            return np.ones(self.p, dtype=complex)
        return np.prod(
                1 - np.conj(self.ar_roots[:, None]) / self.ma_roots[None, :],
                axis=1
        )
        # num = np.prod(self.ar_roots[:, None] - self.ma_roots[None, :], axis=1)
        # return num / np.prod(-self.ma_roots)

    @cached_property
    def J(self):
        """Rotated input vector U^{-1}.e used in stationary covariance evaluation."""
        diff = self.ar_roots[:, None] - self.ar_roots[None, :]
        np.fill_diagonal(diff, 1.0)
        return np.sqrt(self.sigma_2) / np.prod(diff, axis=1)

    @cached_property
    def stationary_covariance(self):
        denom = self.ar_roots[:, None] + np.conj(self.ar_roots[None, :])
        V = -np.outer(self.J, self.J.conj()) / denom
        return 0.5 * (V + V.conj().T)

    def stationary_variance(self):
        """Scalar variance of the observed latent process Var(b . z)."""
        V = self.stationary_covariance
        return float(np.real(self.b_tilde @ V @ self.b_tilde.conj()))

    def psd(self, freqs):
        """
        Power spectral density P(f) of the CARMA process (Eq. 6 of Kelly
        et al. 2014).

        P(f) = sigma^2 * |sum_j beta_j (2 pi i f)^j|^2
                        / |sum_k alpha_k (2 pi i f)^k|^2

        with alpha_p = 1 (monic AR polynomial).

        Parameters
        ----------
        freqs : ndarray
            Frequencies at which to evaluate the PSD (in the same units as
            the inverse of the observation times, typically 1/day or Hz).

        Returns
        -------
        psd : ndarray, same shape as freqs
        """
        freqs = np.asarray(freqs, dtype=float)
        s = 2j * np.pi * freqs

        # AR polynomial : alpha_0 + alpha_1 s + ... + alpha_{p-1} s^{p-1} + s^p
        ar_coeffs = np.concatenate([self.alphas, [1.0]])  # length p+1
        ar_val = np.polyval(ar_coeffs[::-1], s)

        # MA polynomial : beta_0 + beta_1 s + ... + beta_q s^q
        ma_val = np.polyval(self.betas[::-1], s)

        # NOTE: factor 2 corresponds to the one-sided convention
        return 2 * (self.sigma_2 * np.abs(ma_val)**2 / np.abs(ar_val)**2)
    
    def simulate(self, t_s, rng=None, return_state=False):
        """
        Generate an exact realisation of the CARMA process at given times.

        Uses the exact discrete-time state-space recursion in the real
        companion basis:

            z(t_{i+1}) = Phi_i z(t_i) + eta_i,   eta_i ~ N(0, Q_i)
            y(t_i)     = b . z(t_i)

        where Phi_i = expm(A * dt_i) and Q_i = V - Phi_i V Phi_i^T, with V the
        stationary state covariance. The initial state is drawn from the
        stationary distribution, so the series is stationary from the start
        (no burn-in needed).

        Parameters
        ----------
        t_s : (n,) array
            Times at which to sample the process. Must be sorted ascending.
        rng : np.random.Generator, optional
            Random generator (defaults to np.random.default_rng()).
        return_state : bool
            If True, also return the (n, p) array of full state vectors.

        Returns
        -------
        y : (n,) real array
            Process realisation y(t_i) = b . z(t_i).
        z : (n, p) real array, optional
            Full state vectors (only if return_state=True).
        """

        rng = np.random.default_rng() if rng is None else rng
        t_s = np.asarray(t_s, dtype=float)
        n = len(t_s)

        # Stationary state covariance in the REAL companion basis:
        #   V = U @ V_tilde @ U^H   (rotate the eigenbasis cov back)
        V_tilde = self.stationary_covariance
        V = np.real(self.U @ V_tilde @ self.U.conj().T)
        V = 0.5 * (V + V.T)   # enforce symmetry against round-off

        # Cholesky of the stationary covariance for the initial draw
        L0 = np.linalg.cholesky(V) # + 1e-12 * np.eye(self.p))

        z = np.zeros((n, self.p))
        # Initial state ~ N(0, V)  (stationary start)
        z[0] = L0 @ rng.standard_normal(self.p)

        # dt array
        dt_s = np.diff(t_s)

        for i, dt in enumerate(dt_s):
            # TODO: might be unit dependent!
            if dt > 1e-5:
                Phi = expm(self.A * dt)                 # (p, p) real
                Q = V - Phi @ V @ Phi.T
                Q = 0.5 * (Q + Q.T)
                # Cholesky of the innovation covariance (regularise tiny dt)
                LQ = np.linalg.cholesky(Q) # + 1e-12 * np.eye(self.p))
                eta = LQ @ rng.standard_normal(self.p)
                z[i+1] = Phi @ z[i] + eta
            else:
                # No evolution of the state vector
                z[i+1] = z[i]

        y = z @ self.b                              # (n,) = b . z(t_i)

        return (y, z) if return_state else y
