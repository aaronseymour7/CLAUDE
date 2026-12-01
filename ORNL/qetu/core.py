import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog, minimize

# ---------- Sec IV: convex optimisation, Eq. (11)
def cheb_grid(M):
    j = np.arange(M)
    return -np.cos(j*np.pi/(M-1))

def even_cheb_matrix(x, d):
    return np.stack([C.chebval(x, np.eye(2*k+1)[2*k]) for k in range(d//2+1)], axis=1)

def cheb_grid01(M):
    j = np.arange(M)
    return np.sort(np.cos(j*np.pi/(2*(M-1))))

def minmax_shifted_sign(d, sig_min, sig_m, sig_p, sig_max, c=0.999, M=400, add_endpoints=True):
    x = cheb_grid01(M)
    if add_endpoints:
        x = np.unique(np.r_[x, sig_min, sig_m, sig_p, sig_max])
    A = even_cheb_matrix(x, d)
    up = (x >= sig_p) & (x <= sig_max)
    lo = (x >= sig_min) & (x <= sig_m)
    n = A.shape[1]
    rows, b = [], []
    for Aj in A[up]:
        rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [c, -c]
    for Aj in A[lo]:
        rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [0, 0]
    for Aj in A:
        rows += [np.r_[Aj, 0], np.r_[-Aj, 0]]; b += [c, c]
    obj = np.r_[np.zeros(n), 1.0]
    res = linprog(obj, A_ub=np.array(rows), b_ub=np.array(b), bounds=[(None, None)]*(n+1), method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    assert res.status == 0, res.message
    return res.x[:n], res.x[n]

def even_cheb_eval(coef, x):
    full = np.zeros(2*len(coef)-1); full[::2] = coef
    return C.chebval(x, full)

# ---------- Eq. (12): symmetric QSP phase factors, W-convention, quasi-Newton from Eq. (13)
def full_phases(half, d):
    # half = (phi_0..phi_{d/2}) for even d
    return np.r_[half, half[-2::-1]] if d % 2 == 0 else np.r_[half, half[::-1]]

def _qsp_W(phis, x):
    """<0| e^{i phi0 Z} W(x) e^{i phi1 Z} ... W(x) e^{i phid Z} |0>, plus d/dphi_j (vectorised over x)."""
    d = len(phis) - 1
    K = len(x); s = np.sqrt(1 - x**2)
    Wm = np.empty((K, 2, 2), complex); Wm[:, 0, 0] = Wm[:, 1, 1] = x; Wm[:, 0, 1] = Wm[:, 1, 0] = 1j*s
    ez = lambda p: np.array([np.exp(1j*p), np.exp(-1j*p)])
    L = np.empty((d+1, K, 2), complex); R = np.empty((d+1, K, 2), complex)
    v = np.zeros((K, 2), complex); v[:, 0] = 1
    for j in range(d+1):
        L[j] = v
        v = v * ez(phis[j])
        if j < d: v = np.einsum('ka,kab->kb', v, Wm)
    val = v[:, 0]
    w = np.zeros((K, 2), complex); w[:, 0] = 1
    for j in range(d, -1, -1):
        R[j] = w
        w = w * ez(phis[j])
        if j > 0: w = np.einsum('kab,kb->ka', Wm, w)
    zs = np.array([1, -1])
    grad = np.stack([np.sum(L[j]*(1j*zs*ez(phis[j]))*R[j], axis=1) for j in range(d+1)])
    return val, grad

def qsp_poly(phis, x):
    return _qsp_W(np.asarray(phis), np.atleast_1d(x))[0].real

def find_phases(Ffun, d, tol=1e-14, maxiter=20000):
    """Eq. (12)-(13). Returns symmetric W-convention phases with Re<0|U_W|0> = Ffun on [-1,1]."""
    dt = int(np.ceil((d+1)/2))
    xk = np.cos((2*np.arange(1, dt+1)-1)*np.pi/(4*dt))
    target = Ffun(xk)
    nh = d//2 + 1
    def fg(half):
        ph = full_phases(half, d)
        val, gr = _qsp_W(ph, xk)
        r = val.real - target
        gfull = 2/dt * (gr.real @ r) if False else 2/dt * (gr.real * r).sum(axis=1)
        gh = gfull[:nh].copy()
        gh[:nh-1] += gfull[nh:][::-1] if d % 2 == 0 else 0
        return np.mean(r**2), gh
    x0 = np.zeros(nh); x0[0] = np.pi/4
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-30, gtol=1e-15, maxcor=50))
    return full_phases(res.x, d), res

def W_to_Wz(phis):
    """Theorem 16: varphi_j = phi_j + (2 - delta_j0) pi/4."""
    out = np.asarray(phis) + np.pi/2
    out[0] -= np.pi/4; out[-1] -= np.pi/4
    return out

def U_Wz(varphis, x):
    """Eq. (B4): e^{i vphi0 X} Wz*(x) e^{i vphi1 X} Wz(x) ... Wz(x) e^{i vphi0 X}."""
    d = len(varphis)-1
    ex = lambda p: np.array([[np.cos(p), 1j*np.sin(p)], [1j*np.sin(p), np.cos(p)]])
    th = np.arccos(x)
    Wz = np.diag([np.exp(1j*th), np.exp(-1j*th)])
    M = ex(varphis[0])
    for j in range(1, d+1):
        # positions 1..d alternate Wz*, Wz, ..., ending with Wz before the last phase
        M = M @ (Wz.conj() if (d - j) % 2 == 1 else Wz) @ ex(varphis[j])
    return M
