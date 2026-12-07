import numpy as np, sys
from chsh import make_H, xi, S_of
def h_direct(L,H,dth,extra,dw):
    th=np.arange(-(L+extra),(L+extra)+dth/2,dth); f=xi(th,L,H); f[0]*=.5; f[-1]*=.5
    om=np.arange(0,0.5+dw/2,dw); h=np.empty(om.size,complex)
    for i in range(0,om.size,50):
        h[i:i+50]=np.exp(-1j*np.outer(om[i:i+50],th))@f
    return om,h*dth/np.sqrt(2*np.pi)
H=make_H(768)
for dth in [0.0025,0.000625,0.0003125]:
  for L in [np.log(100),140]:
    om,h=h_direct(L,H,dth,10,0.00025)
    print(dth, round(L,3), " ".join(f"{S_of(om,h,O):.13f}" for O in (0.05,0.1,0.25,0.5)),flush=True)
