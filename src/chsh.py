import numpy as np, sys
from numpy.polynomial.legendre import leggauss
from scipy.signal import czt
from scipy.integrate import simpson

def make_H(nq):
    x, w = leggauss(nq)
    u = 0.5*(x+1); w = 0.5*w           # [0,1]
    b = np.exp(-1.0/(1.0-u**2))
    Zhalf = np.sum(w*b)                # Z/2
    def H(K):
        K = np.asarray(K); out = np.empty(K.shape)
        Kf = K.ravel(); of = out.ravel()
        for i in range(0, Kf.size, 20000):
            of[i:i+20000] = np.cos(np.outer(Kf[i:i+20000], u)) @ (w*b)
        return out/Zhalf               # (2/Z) int_0^1 b cos
    return H

def xi(theta, L, H, m=1.0):
    x0 = np.exp(-L); eps = x0/20
    return np.exp(1j*m*x0*np.sinh(theta))*H(eps*m*np.cosh(theta))*H(eps*m*np.sinh(theta))

def h_omega(L, H, dth, extra, w0, w1, dw):
    th0 = -(L+extra); n = int(round(2*(L+extra)/dth))+1
    th = th0 + dth*np.arange(n)
    f = xi(th, L, H)
    # trapezoid weights
    f[0] *= 0.5; f[-1] *= 0.5
    nw = int(round((w1-w0)/dw))+1
    om = w0 + dw*np.arange(nw)
    # sum_k f_k exp(-i om (th0 + k dth)), om = w0 + j dw
    a = np.exp(1j*w0*dth); ww = np.exp(-1j*dw*dth)
    X = czt(f, m=nw, w=ww, a=a)
    h = X*np.exp(-1j*om*th0)*dth/np.sqrt(2*np.pi)
    norm2 = np.sum(np.abs(f)**2)*dth   # approx int |xi|^2 (trap; ends ~0)
    return om, h, norm2

def S_of(om, h, Om):
    sel = (om >= -1e-15) & (om <= Om+1e-12)
    w = om[sel]; p = np.abs(h[sel])**2
    M0 = simpson(p, x=w)
    Mm = simpson(p*(1+np.exp(-2*np.pi*w)), x=w)
    Mp = simpson(p*(1+np.exp(2*np.pi*w)), x=w)
    return 2*np.sqrt(2)*2*M0/np.sqrt(Mm*Mp)

if __name__ == "__main__":
    dth, dw, extra, nq = [float(a) for a in sys.argv[1:5]]
    H = make_H(int(nq))
    Ls = [np.log(100), 20, 80, 100, 120, 140]
    for L in Ls:
        om, h, n2 = h_omega(L, H, dth, extra, 0.0, 0.5, dw)
        row = [S_of(om, h, O) for O in (0.05, 0.1, 0.25, 0.5)]
        print(f"{L:8.4f} " + " ".join(f"{s:.13f}" for s in row), flush=True)
