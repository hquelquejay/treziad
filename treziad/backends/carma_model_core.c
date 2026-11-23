/*
 * carma_model_core.c - Kalman filter for a composite CARMA model.
 *
 * The observation model is :
 *
 *   y(t_i, f_i) = sum_k  w_k(f_i) * b_tilde_k . z_k(t_i)  +  mu  +  eps_i
 *
 * where the z_k are independent CARMA state vectors. The joint state is
 * z = [z_1, ..., z_K] of dimension p = p_1 + ... + p_K. The AR roots and
 * the stationary covariance V_tilde are block-diagonal.
 *
 * The measurement vector b_tilde(f_i) changes at every timestep because it
 * depends on the weight functions w_k(f_i). Python precomputes the full
 * (n, p_total) array of b_tilde vectors and passes it to C.
 *
 * Timing-model marginalisation
 * ----------------------------
 * composite_run_filter_diffuse augments the state with the (time-
 * independent) timing-model error vector eps_TM :
 *
 *   x_tilde = [ z_1, ..., z_K, eps_TM ]
 *
 * The AR block of eps_TM is the identity (roots = 0) and its process noise
 * is zero. The prior on eps_TM is flat (improper), so the initial state
 * covariance has an infinite block. This is handled exactly with the exact
 * initial Kalman filter of Koopman (1997) / Durbin & Koopman (2012, ch. 5).
 */

// Required for sincos function
#define _GNU_SOURCE

#include <math.h>
#include <string.h>

const double LOG2PI = 1.8378770664093453;
const double FINF_TOL = 1e-10;

typedef struct { double re, im; } cmplx;

static inline cmplx cmul(cmplx a, cmplx b) {
    return (cmplx){a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re};
}
static inline cmplx cadd(cmplx a, cmplx b) {
    return (cmplx){a.re + b.re, a.im + b.im};
}
static inline cmplx csub(cmplx a, cmplx b) {
    return (cmplx){a.re - b.re, a.im - b.im};
}
static inline cmplx cconj(cmplx a) {
    return (cmplx){a.re, -a.im};
}
static inline cmplx cscale(cmplx a, double s) {
    return (cmplx){a.re * s, a.im * s};
}
static inline cmplx cexp_c(cmplx z) {
    double s = sin(z.im);
    double c = cos(z.im);
    double e = exp(z.re);
    return (cmplx){e * c, e * s};
}

static inline void hermitianize(int p, cmplx *P) {
    for (int i = 0; i < p; i++) {
        for (int j = i + 1; j < p; j++) {
            cmplx avg = {
                0.5 * (P[i*p+j].re + P[j*p+i].re),
                0.5 * (P[i*p+j].im - P[j*p+i].im)  /* conj: Im(P[j,i]) flips sign */
            };
            P[i*p+j] = avg;
            P[j*p+i] = cconj(avg);
        }
        P[i*p+i].im = 0.0;   /* diagonal must be real for Hermitian P */
    }
}


/* Kalman correction on one scalar observation */
static int update_core(
    int p,
    cmplx *state_mean,
    cmplx *P,
    const cmplx *b_tilde,
    const cmplx *bt_conj,
    double obs, double obs_var,
    double *log_lik
) {
    // state_mean = x_t = E(x_t | Y_{t-1})
    // P = P_t = Cov(x_t | Y_{t-1})
    
    cmplx Pb[p], K[p];
    double obs_cov = obs_var;
    double pred = 0.0;

    // Compute E(y_t | Y_{t-1}) and F_t = Var(y_t | Y_{t-1})
    for (int i = 0; i < p; i++) {
        cmplx s = {0, 0};
        for (int j = 0; j < p; j++)
            s = cadd(s, cmul(P[i*p + j], bt_conj[j]));
        Pb[i] = s;
        
        // bT.x_{t|t-1}
        pred += cmul(b_tilde[i], state_mean[i]).re;
        // bT.P_t.b + sig_t^2
        obs_cov += cmul(b_tilde[i], Pb[i]).re;
    }

    if (obs_cov <= 0.0) return 1;

    // Compute innovation: v_t = y_t - E(y_t | Y_{t-1})
    double innov = obs - pred;

    // Get F_t^{-1}
    double inv_F = 1.0 / obs_cov;

    for (int i = 0; i < p; i++) {
        // T_t.K_t is the Kalman gain
        K[i] = cscale(Pb[i], inv_F);
        
        // Compute x_{t|t} = x_t + P_t.b^T.F_t^{-1}.v_t
        state_mean[i].re += K[i].re * innov;
        state_mean[i].im += K[i].im * innov;
        
        // Compute P_{t|t} = P_t - P_t.b^T.F_t^{-1}.b.P_t
        for (int j = 0; j < p; j++) {
            cmplx kp = cmul(K[i], cconj(Pb[j]));
            P[i*p + j].re -= kp.re;
            P[i*p + j].im -= kp.im;
        }
    }

    *log_lik += -0.5 * (LOG2PI + log(obs_cov) + innov * innov * inv_F);
    return 0;
}


/*
 * composite_run_filter
 *
 * p_total      : total state dimension (sum of all p_k)
 * n            : number of observations
 * state_mean   : complex (p_total,), in/out
 * P            : complex (p_total, p_total), in/out
 * roots        : complex (p_total,), block-diagonal AR roots
 * V_tilde      : complex (p_total, p_total), stationary covariance
 * b_tilde_all  : complex (n, p_total), measurement vector per observation
 * obs_centered : real (n,), observations minus mu
 * dt_arr       : real (n-1,), time intervals
 * obs_var      : real (n,), rescaled measurement variances
 *
 * Returns total log-likelihood or -INFINITY on failure.
 */
double composite_run_filter(
    int p_total, int n,
    double *state_mean_raw,
    double *P_raw,
    const double *roots_raw,
    const double *V_tilde_raw,
    const double *b_tilde_all_raw,
    const double *obs_centered,
    const double *dt_arr,
    const double *obs_var
) {
    int p = p_total;
    cmplx *sm = (cmplx *)state_mean_raw;
    cmplx *P  = (cmplx *)P_raw;
    const cmplx *roots = (const cmplx *)roots_raw;
    const cmplx *V     = (const cmplx *)V_tilde_raw;
    const cmplx *b_all = (const cmplx *)b_tilde_all_raw;

    cmplx bt_conj[p], phi[p];
    double ll = 0.0;

    // First observation
    
    // Initialize measurement vector
    const cmplx *bt = &b_all[0];
    for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);
    // Update the initial state (arbitrary) given the first observation
    if (update_core(p, sm, P, bt, bt_conj, obs_centered[0], obs_var[0], &ll))
        return -INFINITY;

    for (int t = 0; t < n - 1; t++) {
        double dt = dt_arr[t];

        // Predicting mean state vector: x_{t+1} = T_t x_{t|t} 
        // since x_{t|t} is the output of update_core (sm)
        for (int k = 0; k < p; k++) {
            // Compute T_t = Lambda_t, the diagonal transition matrix
            cmplx rdt = {roots[k].re * dt, roots[k].im * dt};
            phi[k] = cexp_c(rdt);
            sm[k] = cmul(phi[k], sm[k]);
        }

        // Predicting state vector covariance: 
        // P_{t+1} = T_t P_{t|t} T_t^T + Cov(eta_t)
        // Using the fact that: Cov(eta_t) = V - T_t V T_t^T
        // with V the stationary covariance matrix
        for (int i = 0; i < p; i++)
            for (int j = 0; j < p; j++) {
                int idx = i*p + j;
                cmplx d = csub(P[idx], V[idx]);
                cmplx tmp = cmul(cmul(phi[i], d), cconj(phi[j]));
                P[idx] = cadd(tmp, V[idx]);
            }

        // Update measurement vector
        bt = &b_all[(t + 1) * p];
        for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);

        // Update Kalman/ll using next observation
        if (update_core(p, sm, P, bt, bt_conj,
                        obs_centered[t+1], obs_var[t+1], &ll))
            return -INFINITY;
    }

    return ll;
}

/* --- STORING VERSION --- */

static int update_core_store(
    int t_idx,
    int p,
    cmplx *Ptt,
    const cmplx *b_tilde,
    const cmplx *bt_conj,
    double obs, double obs_var,
    double *log_lik,
    double *v_hist,
    cmplx *state_hist,
    cmplx *P_hist
) {
    // state_mean = x_t = E(x_t | Y_{t-1})
    // P = P_t = Cov(x_t | Y_{t-1})
    
    cmplx Pb[p], K[p];
    double obs_cov = obs_var;
    double pred = 0.0;

    // Compute E(y_t | Y_{t-1}) and F_t = Var(y_t | Y_{t-1})
    int prev_vec_idx = t_idx * p;
    int prev_mat_idx = t_idx * p * p;
    for (int i = 0; i < p; i++) {
        cmplx s = {0, 0};
        for (int j = 0; j < p; j++)
            s = cadd(s, cmul(P_hist[prev_mat_idx + i*p + j], 
                             bt_conj[j]));
        Pb[i] = s;
        
        // bT.x_{t|t-1}
        pred += cmul(b_tilde[i], state_hist[prev_vec_idx + i]).re;
        // bT.P_t.b + sig_t^2
        obs_cov += cmul(b_tilde[i], Pb[i]).re;
    }

    if (obs_cov <= 0.0) return 1;

    // Compute innovation: v_t = y_t - E(y_t | Y_{t-1})
    double innov = obs - pred;

    // Get F_t^{-1}
    double inv_F = 1.0 / obs_cov;

    v_hist[t_idx] = innov;

    for (int i = 0; i < p; i++) {
        // T_t.K_t is the Kalman gain
        K[i] = cscale(Pb[i], inv_F);
        
        // Compute x_{t|t} = x_t + P_t.b^T.F_t^{-1}.v_t
        state_hist[prev_vec_idx + p + i] = cadd(state_hist[prev_vec_idx + i],
                                                cscale(K[i], innov));
        
        // Update P_{t|t} = P_t - P_t.b^T.F_t^{-1}.b.P_t
        for (int j = 0; j < p; j++) {
            cmplx kp = cmul(K[i], cconj(Pb[j]));
            Ptt[i*p + j] = csub(P_hist[prev_mat_idx + i*p + j], kp);   
        }
    }

    *log_lik += -0.5 * (LOG2PI + log(obs_cov) + innov * innov * inv_F);
    return 0;
}

double composite_run_filter_store(
    int p_total, int n,
    const double *roots_raw,
    const double *V_tilde_raw,
    const double *b_tilde_all_raw,
    const double *obs_centered,
    const double *dt_arr,
    const double *obs_var,
    double *v_hist,
    double *state_hist,
    double *P_hist
) {
    int p = p_total;
    const cmplx *roots = (const cmplx *)roots_raw;
    const cmplx *V     = (const cmplx *)V_tilde_raw;
    const cmplx *b_all = (const cmplx *)b_tilde_all_raw;

    // Storing variables
    cmplx *state_hst = (cmplx *)state_hist;
    cmplx *P_hst = (cmplx *)P_hist;

    cmplx bt_conj[p], phi[p];
    cmplx Ptt[p*p];
    double ll = 0.0;

    // First observation
    
    // Initialize measurement vector
    const cmplx *bt = &b_all[0];
    for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);
    // Update the initial state (arbitrary) given the first observation
    if (update_core_store(0, p, Ptt, bt, bt_conj, 
                          obs_centered[0], obs_var[0], &ll, 
                          v_hist, state_hst, P_hst))
        return -INFINITY;

    for (int t = 0; t < n - 1; t++) {
        double dt = dt_arr[t];

        // Predicting mean state vector: x_{t+1} = T_t x_{t|t} 
        // since x_{t|t} is the output of update_core (in state_hst[next_idx])
        for (int k = 0; k < p; k++) {
            int next_idx = t * p + p + k;
            // Compute T_t = Lambda_t, the diagonal transition matrix
            cmplx rdt = {roots[k].re * dt, roots[k].im * dt};
            phi[k] = cexp_c(rdt);
            state_hst[next_idx] = cmul(phi[k], state_hst[next_idx]);
        }

        // Predicting state vector covariance: 
        // P_{t+1} = T_t P_{t|t} T_t^T + Cov(eta_t)
        // Using the fact that: Cov(eta_t) = V - T_t V T_t^T
        // with V the stationary covariance matrix
        for (int i = 0; i < p; i++)
            for (int j = 0; j < p; j++) {
                int idx = i*p + j;
                cmplx d = csub(Ptt[idx], V[idx]);
                cmplx tmp = cmul(cmul(phi[i], d), cconj(phi[j]));
                P_hst[(t + 1) * p * p + idx] = cadd(tmp, V[idx]);
            }

        // Update measurement vector
        bt = &b_all[(t + 1) * p];
        for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);

        // Update Kalman/ll using next observation
        if (update_core_store(t+1, p, Ptt, bt, bt_conj,
                              obs_centered[t+1], obs_var[t+1], &ll,
                              v_hist, state_hst, P_hst))
            return -INFINITY;
    }

    return ll;
}

/* --- DIFFUSE FILTERS --- */

/*
 * update_diffuse - Kalman correction on one scalar observation, with an
 * exact treatment of the still-diffuse part of the state covariance.
 *
 * The state covariance is carried as P = P_star + kappa * P_inf, with
 * kappa -> infinity. P_inf is non-zero only on the timing-model directions
 * not yet resolved by the data. With (Durbin & Koopman 2012, ch. 5)
 *
 *   M_star = P_star . conj(b_tilde) ,  F_star = b_tilde . M_star + obs_var
 *   M_inf  = P_inf  . conj(b_tilde) ,  F_inf  = b_tilde . M_inf
 *
 * two cases arise :
 *
 *   F_inf > 0  (the observation constrains a diffuse direction)
 *     a      += M_inf * innov / F_inf
 *     P_star += (F_star / F_inf^2) M_inf M_inf^H
 *               - (M_star M_inf^H + M_inf M_star^H) / F_inf
 *     P_inf  -= M_inf M_inf^H / F_inf
 *     log_lik contribution : -0.5 * (log(2*pi) + log(F_inf))
 *   This resolves exactly one diffuse direction (diff_left is decremented).
 *
 *   F_inf = 0  (ordinary update)
 *     standard Kalman correction acting on P_star only, P_inf untouched,
 *     contribution : -0.5 * (log(2*pi) + log(F_star) + innov^2/F_star).
 *
 * diff_left : number of diffuse directions not yet resolved. Once it
 * reaches zero, P_inf is exactly zero and every update is ordinary.
 */
static int update_diffuse(
    int p,
    cmplx *state_mean,
    cmplx *P_star,
    cmplx *P_inf,
    const cmplx *b_tilde,
    const cmplx *bt_conj,
    double obs, double obs_var,
    double *log_lik,
    int *diff_left
) {
    cmplx M_star[p], M_inf[p], K[p];
    
    // P_star is the non-diffuse part of P_t
    /* M_star = P_star . conj(b) ; M_inf = P_inf . conj(b) */
    
    /* Innovation variances F_star, F_inf and observation mean pred */
    // See e.g. Eq. (5.7) Koopman & Durbin
    double F_star = obs_var, F_inf = 0.0, pred = 0.0;
    for (int i = 0; i < p; i++) {
        cmplx ss = {0, 0}, si = {0, 0};
        for (int j = 0; j < p; j++) {
            ss = cadd(ss, cmul(P_star[i*p + j], bt_conj[j]));
            si = cadd(si, cmul(P_inf[i*p + j], bt_conj[j]));
        }
        M_star[i] = ss;
        M_inf[i]  = si;

        F_star += cmul(b_tilde[i], M_star[i]).re;
        F_inf  += cmul(b_tilde[i], M_inf[i]).re;
        pred   += cmul(b_tilde[i], state_mean[i]).re;
    }

    // Compute innovation
    double innov = obs - pred;

    if (*diff_left > 0 && F_inf > FINF_TOL) {
        /* ---- Diffuse-resolving update (Koopman, F_inf > 0 case) ---- */
        double inv_Fi = 1.0 / F_inf;
        double c1 = F_star * inv_Fi * inv_Fi;

        for (int i = 0; i < p; i++) {
            // Update state mean
            state_mean[i].re += M_inf[i].re * innov * inv_Fi;
            state_mean[i].im += M_inf[i].im * innov * inv_Fi;
            // Update covariance
            for (int j = 0; j < p; j++) {
                cmplx mim   = cmul(M_inf[i], cconj(M_inf[j]));
                cmplx cross = cadd(cmul(M_star[i], cconj(M_inf[j])),
                                   cmul(M_inf[i],  cconj(M_star[j])));
                // Update non-diffuse part
                P_star[i*p + j].re += c1 * mim.re - inv_Fi * cross.re;
                P_star[i*p + j].im += c1 * mim.im - inv_Fi * cross.im;
                // Update diffuse part
                P_inf[i*p + j].re  -= inv_Fi * mim.re;
                P_inf[i*p + j].im  -= inv_Fi * mim.im;
            }
        }
        *log_lik += -0.5 * (LOG2PI + log(F_inf));
        (*diff_left)--;
        return 0;
    }

    /* ---- Ordinary Kalman update (acts on P_star, P_inf untouched) ---- */
    if (F_star <= 0.0) return 1;
    double inv_Fs = 1.0 / F_star;

    for (int i = 0; i < p; i++) {
        // Same notation as above
        K[i] = cscale(M_star[i], inv_Fs);
        
        // Update state mean
        state_mean[i].re += K[i].re * innov;
        state_mean[i].im += K[i].im * innov;
        
        // Update state covariance
        for (int j = 0; j < p; j++) {
            cmplx kp = cmul(K[i], cconj(M_star[j]));
            P_star[i*p + j].re -= kp.re;
            P_star[i*p + j].im -= kp.im;
        }
    }

    *log_lik += -0.5 * (LOG2PI + log(F_star) + innov * innov * inv_Fs);
    return 0;
}


/*
 * composite_run_filter_diffuse
 *
 * Augmented Kalman loop with timing-model marginalisation. The augmented
 * state is x_tilde = [ z_CARMA , eps_TM ] ; the eps_TM block has identity
 * transition (roots = 0) and zero process noise (V_tilde block = 0). Its
 * flat prior is carried by P_inf, the diffuse part of the covariance.
 *
 * p_total      : total state dimension = p_CARMA + n_diffuse
 * n            : number of observations
 * n_diffuse    : number of timing-model (diffuse) directions
 * state_mean   : complex (p_total,), in/out
 * P_star       : complex (p_total, p_total), non-diffuse covariance, in/out
 * P_inf        : complex (p_total, p_total), diffuse covariance, in/out
 *                (zero on the CARMA block, identity on the TM block)
 * roots        : complex (p_total,), AR roots ; zero on the TM block
 * V_tilde      : complex (p_total, p_total), stationary covariance
 *                (zero on the TM block)
 * b_tilde_all  : complex (n, p_total), [ weighted CARMA b_tilde | M_i ]
 * obs_centered : real (n,), observations minus mu
 * dt_arr       : real (n-1,), time intervals
 * obs_var      : real (n,), measurement variances (already scaled by nu)
 *
 * Returns the timing-model-marginalised (diffuse) log-likelihood, or
 * -INFINITY on failure.
 */
double composite_run_filter_diffuse(
    int p_total, int n, int n_diffuse,
    double *state_mean_raw,
    double *P_star_raw,
    double *P_inf_raw,
    const double *roots_raw,
    const double *V_tilde_raw,
    const double *b_tilde_all_raw,
    const double *obs_centered,
    const double *dt_arr,
    const double *obs_var
) {
    int p = p_total;
    cmplx *sm = (cmplx *)state_mean_raw;
    cmplx *Ps = (cmplx *)P_star_raw;
    cmplx *Pi = (cmplx *)P_inf_raw;
    const cmplx *roots = (const cmplx *)roots_raw;
    const cmplx *V     = (const cmplx *)V_tilde_raw;
    const cmplx *b_all = (const cmplx *)b_tilde_all_raw;

    cmplx bt_conj[p], phi[p];
    double ll = 0.0;
    int diff_left = n_diffuse;   /* diffuse directions not yet resolved */

    /* First observation */
    const cmplx *bt = &b_all[0];
    for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);
    if (update_diffuse(p, sm, Ps, Pi, bt, bt_conj,
                       obs_centered[0], obs_var[0], &ll, &diff_left))
        return -INFINITY;

    /* Main loop */
    for (int t = 0; t < n - 1; t++) {
        double dt = dt_arr[t];

        // Predicting mean state vector: x_{t+1} = T_t x_{t|t} 
        // since x_{t|t} is the output of update_core (sm)
        for (int k = 0; k < p; k++) {
            // Compute T_t = Lambda_t, the diagonal transition matrix
            cmplx rdt = {roots[k].re * dt, roots[k].im * dt};
            phi[k] = cexp_c(rdt);
            sm[k] = cmul(phi[k], sm[k]);
        }
            
        /* Predict P_star : phi (P_star - V) phi^H + V */
        for (int i = 0; i < p; i++)
            for (int j = 0; j < p; j++) {
                int idx = i*p+j;
                cmplx d = csub(Ps[idx], V[idx]);
                cmplx phi_ij = cmul(phi[i], cconj(phi[j]));
                Ps[idx] = cadd(cmul(phi_ij, d), V[idx]);
                // Update P_inf
                if (diff_left > 0) {
                    // Since in the rotated basis: Pinf_{t+1} = e^{D.dt}.Pinf_{t|t}.e^{D^*.dt}
                    Pi[idx] = cmul(phi_ij, Pi[idx]);
                }
            }

        // Regular re-Hermitianisation of covariance matrices?
        // if ((t+1) % 200 == 0) {
        //     hermitianize(p, Ps);
        //     hermitianize(p, Pi);
        // }
        
        // Update measurement vectors
        bt = &b_all[(t + 1) * p];
        for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);

        if (update_diffuse(p, sm, Ps, Pi, bt, bt_conj,
                           obs_centered[t+1], obs_var[t+1], &ll, &diff_left))
            return -INFINITY;
    }

    return ll;
}

/* --- STORING VERSION --- */

static int update_diffuse_store(
    int t_idx,
    int p,
    cmplx *state_hist,     // (n+1, p): predicted read at t_idx, filtered written at t_idx+1
    cmplx *Pstar_hist,     // (n, p, p): predicted P_star, read here (block t_idx)
    cmplx *Pinf_hist,      // (n, p, p): predicted P_inf,  read here (block t_idx)
    cmplx *Ps_filt,        // (p, p) scratch: filtered P_star -> feeds next predict step
    cmplx *Pi_filt,        // (p, p) scratch: filtered P_inf  -> feeds next predict step
    const cmplx *b_tilde,
    const cmplx *bt_conj,
    double obs, double obs_var,
    double *log_lik,
    int *diff_left,
    int *d_idx,             // set once, at the t_idx where diff_left hits 0
    double *v_hist
) {
    cmplx M_star[p], M_inf[p], K[p];
    double F_star = obs_var, F_inf = 0.0, pred = 0.0;

    int prev_vec_idx = t_idx * p;
    int prev_mat_idx = t_idx * p * p;

    for (int i = 0; i < p; i++) {
        cmplx ss = {0, 0}, si = {0, 0};
        for (int j = 0; j < p; j++) {
            ss = cadd(ss, cmul(Pstar_hist[prev_mat_idx + i*p + j], bt_conj[j]));
            si = cadd(si, cmul(Pinf_hist[prev_mat_idx + i*p + j], bt_conj[j]));
        }
        M_star[i] = ss;
        M_inf[i]  = si;

        F_star += cmul(b_tilde[i], M_star[i]).re;
        F_inf  += cmul(b_tilde[i], M_inf[i]).re;
        pred   += cmul(b_tilde[i], state_hist[prev_vec_idx + i]).re;
    }

    double innov = obs - pred;
    v_hist[t_idx] = innov;

    if (*diff_left > 0 && F_inf > FINF_TOL) {
        /* ---- Diffuse-resolving update ---- */
        double inv_Fi = 1.0 / F_inf;
        double c1 = F_star * inv_Fi * inv_Fi;

        for (int i = 0; i < p; i++) {
            state_hist[prev_vec_idx + p + i].re =
                state_hist[prev_vec_idx + i].re + M_inf[i].re * innov * inv_Fi;
            state_hist[prev_vec_idx + p + i].im =
                state_hist[prev_vec_idx + i].im + M_inf[i].im * innov * inv_Fi;

            for (int j = 0; j < p; j++) {
                cmplx mim   = cmul(M_inf[i], cconj(M_inf[j]));
                cmplx cross = cadd(cmul(M_star[i], cconj(M_inf[j])),
                                   cmul(M_inf[i],  cconj(M_star[j])));

                Ps_filt[i*p+j].re = Pstar_hist[prev_mat_idx+i*p+j].re + c1*mim.re - inv_Fi*cross.re;
                Ps_filt[i*p+j].im = Pstar_hist[prev_mat_idx+i*p+j].im + c1*mim.im - inv_Fi*cross.im;

                Pi_filt[i*p+j].re = Pinf_hist[prev_mat_idx+i*p+j].re - inv_Fi*mim.re;
                Pi_filt[i*p+j].im = Pinf_hist[prev_mat_idx+i*p+j].im - inv_Fi*mim.im;
            }
        }

        *log_lik += -0.5 * (LOG2PI + log(F_inf));
        (*diff_left)--;
        if (*diff_left == 0) *d_idx = t_idx;
        return 0;
    }

    /* ---- Ordinary update (P_inf untouched, just carried through) ---- */
    if (F_star <= 0.0) return 1;
    double inv_Fs = 1.0 / F_star;

    for (int i = 0; i < p; i++) {
        K[i] = cscale(M_star[i], inv_Fs);

        state_hist[prev_vec_idx + p + i].re = state_hist[prev_vec_idx + i].re + K[i].re * innov;
        state_hist[prev_vec_idx + p + i].im = state_hist[prev_vec_idx + i].im + K[i].im * innov;

        for (int j = 0; j < p; j++) {
            cmplx kp = cmul(K[i], cconj(M_star[j]));
            Ps_filt[i*p+j].re = Pstar_hist[prev_mat_idx+i*p+j].re - kp.re;
            Ps_filt[i*p+j].im = Pstar_hist[prev_mat_idx+i*p+j].im - kp.im;
            Pi_filt[i*p+j] = Pinf_hist[prev_mat_idx+i*p+j];  // frozen, like the original
        }
    }

    *log_lik += -0.5 * (LOG2PI + log(F_star) + innov * innov * inv_Fs);
    return 0;
}

double composite_run_filter_diffuse_store(
    int p_total, int n, int n_diffuse,
    double *state_hist_raw,   // (n+1, p) - caller inits block 0 = prior mean
    double *Pstar_hist_raw,   // (n, p, p) - caller inits block 0 = P_star_0
    double *Pinf_hist_raw,    // (n, p, p) - caller inits block 0 = P_inf_0
    const double *roots_raw,
    const double *V_tilde_raw,
    const double *b_tilde_all_raw,
    const double *obs_centered,
    const double *dt_arr,
    const double *obs_var,
    double *v_hist,
    int *d_idx_out            // output: t_idx where diff_left first hits 0, -1 if never resolved
) {
    int p = p_total;
    cmplx *state_hist = (cmplx *)state_hist_raw;
    cmplx *Pstar_hist = (cmplx *)Pstar_hist_raw;
    cmplx *Pinf_hist  = (cmplx *)Pinf_hist_raw;
    const cmplx *roots = (const cmplx *)roots_raw;
    const cmplx *V     = (const cmplx *)V_tilde_raw;
    const cmplx *b_all = (const cmplx *)b_tilde_all_raw;

    cmplx bt_conj[p], phi[p];
    cmplx Ps_filt[p*p], Pi_filt[p*p];
    double ll = 0.0;
    int diff_left = n_diffuse;
    int d_idx = -1;

    const cmplx *bt = &b_all[0];
    for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);

    if (update_diffuse_store(0, p, state_hist, Pstar_hist, Pinf_hist,
                             Ps_filt, Pi_filt, bt, bt_conj,
                             obs_centered[0], obs_var[0], &ll,
                             &diff_left, &d_idx, v_hist))
        return -INFINITY;

    for (int t = 0; t < n - 1; t++) {
        double dt = dt_arr[t];

        for (int k = 0; k < p; k++) {
            int next_idx = t * p + p + k;
            cmplx rdt = {roots[k].re * dt, roots[k].im * dt};
            phi[k] = cexp_c(rdt);
            state_hist[next_idx] = cmul(phi[k], state_hist[next_idx]);
        }

        for (int i = 0; i < p; i++)
            for (int j = 0; j < p; j++) {
                int idx = i*p + j;
                cmplx d  = csub(Ps_filt[idx], V[idx]);
                cmplx phi_ij = cmul(phi[i], cconj(phi[j]));
                Pstar_hist[(t+1)*p*p + idx] = cadd(cmul(phi_ij, d), V[idx]);

                if (diff_left > 0) {
                    Pinf_hist[(t+1)*p*p + idx] = cmul(phi_ij, Pi_filt[idx]);
                } else {
                    // resolved: no transform, just carry the (≈0) block forward
                    Pinf_hist[(t+1)*p*p + idx] = Pi_filt[idx];
                }
            }

        bt = &b_all[(t + 1) * p];
        for (int k = 0; k < p; k++) bt_conj[k] = cconj(bt[k]);

        if (update_diffuse_store(t+1, p, state_hist, Pstar_hist, Pinf_hist,
                                 Ps_filt, Pi_filt, bt, bt_conj,
                                 obs_centered[t+1], obs_var[t+1], &ll,
                                 &diff_left, &d_idx, v_hist))
            return -INFINITY;
    }

    *d_idx_out = d_idx;
    return ll;
}