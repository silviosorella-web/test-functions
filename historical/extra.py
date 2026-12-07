import numpy as np
from chsh import make_H, xi, h_omega
from scipy.integrate import simpson
H=make_H(512)
for L in [np.log(100),20,80,100,120,140]:
    om,h,n2=h_omega(L,H,0.0025,9,-3.0,3.0,0.00025)
    P=np.abs(h)**2
    tot=n2
    sel=np.abs(om)<=0.05+1e-12
    frac=simpson(P[sel],x=om[sel])/tot
    cov=simpson(P,x=om)/tot
    # Tomita: h(-w) = e^{-pi w} conj h(w)
    pos=(om>0)&(om<=1); w=om[pos]
    hneg=np.interp(-w,om,h.real)+1j*np.interp(-w,om,h.imag)
    hp=h[pos]
    err=np.max(np.abs(hneg-np.exp(-np.pi*w)*np.conj(hp)))/np.max(np.abs(hp))
    print(f"L={L:7.3f} frac(|w|<=.05)={frac*100:6.2f}%  P(0)={P[np.argmin(abs(om))]/tot:7.3f}  "
          f"norm={tot:9.4f}  covered[-3,3]={cov:.6f}  max|Im h(w>0)|/max|h|={np.max(abs(hp.imag))/np.max(abs(hp)):.1e}  Tomita err={err:.1e}")
