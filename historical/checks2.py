import numpy as np
from scipy.special import erfc
from scipy.integrate import quad, simpson
from chsh import make_H
H=make_H(512); dth=0.0025
for al,be in [(0.1,0.0),(0.05,0.2),(0.3,-0.4)]:
    num=quad(lambda w: np.exp(-(w-be)**2/al)*(1+np.exp(2*np.pi*w)),0,40,limit=400,points=[be+np.pi*al])[0]
    cl=np.sqrt(np.pi*al)/2*(erfc(-be/np.sqrt(al))+np.exp(2*np.pi*be+np.pi**2*al)*erfc(-(be+np.pi*al)/np.sqrt(al)))
    print(f"Eq45 alpha={al}, beta={be}: quad={num:.12g}  closed={cl:.12g}")
# Eq31 with half-line representation: vector = (P(nu), N(nu)) meaning v(nu), v(-nu), nu in [0,Om]
Lb=20; x0=np.exp(-Lb); e=x0/20
th=np.arange(-(Lb+9),Lb+9+dth/2,dth); f=np.exp(1j*x0*np.sinh(th))*H(e*np.cosh(th))*H(e*np.sinh(th)); f[0]*=.5;f[-1]*=.5
for Om in [0.05,0.25,0.5]:
    nu=np.arange(0,Om+0.000125/2,0.000125)
    h=((np.exp(-1j*np.outer(nu,th))@f)*dth/np.sqrt(2*np.pi)).real
    E=np.exp(np.pi*nu)
    ip=lambda a,b: simpson(np.conj(a[0])*b[0]+np.conj(a[1])*b[1],x=nu)
    s=lambda v:(E*np.conj(v[1]), np.conj(v[0])/E)      # (sv)(nu)=e^{pi nu} conj v(-nu)
    sd=lambda v:(np.conj(v[1])/E, E*np.conj(v[0]))     # (s^+v)(nu)=e^{-pi nu} conj v(-nu)
    add=lambda a,b,c=1:(a[0]+c*b[0],a[1]+c*b[1]); mul=lambda c,a:(c*a[0],c*a[1])
    phi=(h+0j,0*h+0j)
    F=add(phi,s(phi)); Fp=add(mul(1j,phi),s(mul(1j,phi)))
    gt=mul(1j,add(phi,sd(phi))); gtp=mul(-1j,add(mul(1j,phi),sd(mul(1j,phi))))
    G=mul(1/np.sqrt(2),add(gt,gtp,-1)); Gp=mul(1/np.sqrt(2),add(gt,gtp))
    n=lambda v:np.sqrt(ip(v,v).real)
    C=-1j*(ip(F,G)/(n(F)*n(G))+ip(Fp,G)/(n(Fp)*n(G))+ip(F,Gp)/(n(F)*n(Gp))-ip(Fp,Gp)/(n(Fp)*n(Gp)))
    M0=simpson(h**2,x=nu);Mm=simpson(h**2*(1+1/E**2),x=nu);Mp=simpson(h**2*(1+E**2),x=nu)
    print(f"Om={Om}: Eq31={C.real:.12f} (Im {C.imag:.1e})  Eq32={4*np.sqrt(2)*M0/np.sqrt(Mm*Mp):.12f}  "
          f"|s†g-g|/|g|={n(add(sd(G),G,-1))/n(G):.3f} |s†g+g|/|g|={n(add(sd(G),G))/n(G):.1e} |s†g'+g'|={n(add(sd(Gp),Gp))/n(Gp):.1e} "
          f"|sf-f|={n(add(s(F),F,-1))/n(F):.1e} max|Re<f,g>|={max(abs(ip(a,b).real) for a,b in [(F,G),(Fp,G),(F,Gp),(Fp,Gp)]):.1e}")
