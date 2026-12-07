import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from chsh import make_H,h_omega,xi
import chsh
from scipy.special import roots_legendre
chsh.leggauss=roots_legendre
from scipy.integrate import cumulative_simpson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/'results/audit';out.mkdir(parents=True,exist_ok=True)
Ls=[np.log(100),20,80]
runs=[]
for dth,dw,extra,nq in [(0.0025,0.00025,9,512),(0.00125,0.000125,9,768),(0.000625,0.0000625,10,1024)]:
 H=make_H(nq); rows=[]
 for L in Ls:
  w,h,_=h_omega(L,H,dth,extra,0,1,dw);p=abs(h)**2
  M=[cumulative_simpson(p*a,x=w,initial=0) for a in [np.ones_like(w),1+np.exp(-2*np.pi*w),1+np.exp(2*np.pi*w)]]
  S=np.full_like(w,np.nan);S[1:]=4*np.sqrt(2)*M[0][1:]/np.sqrt(M[1][1:]*M[2][1:]);S[0]=2*np.sqrt(2)
  # derivative of log S, including p factor
  deriv=np.zeros_like(w);deriv[1:]=p[1:]*(1/M[0][1:]-.5*((1+np.exp(-2*np.pi*w[1:]))/M[1][1:]+(1+np.exp(2*np.pi*w[1:]))/M[2][1:]))
  rows.append((w,h,S,deriv))
  print('run',dth,dw,extra,nq,'L',L,'S',np.interp([.05,.1,.25,.5,1],w,S),'positive increments',np.max(np.diff(S)),'max deriv',np.max(deriv[1:]),flush=True)
 runs.append(rows)
for i,L in enumerate(Ls):
 w,h,S,d=runs[-1][i]
 for r in range(2):
  wr,hr,Sr,dr=runs[r][i]
  print('comparison',L,r,'max deltaS',np.max(abs(np.interp(wr,w,S)-Sr)),'max deltah relative peak',np.max(abs(hr-np.interp(wr,w,h.real)-1j*np.interp(wr,w,h.imag)))/max(abs(h)),flush=True)
 # direct Fourier quadrature independent of czt at selected zeros and peaks
 theta=np.arange(-(L+10),L+10+.0003125/2,.0003125);f=xi(theta,L,make_H(1024));f[0]*=.5;f[-1]*=.5
 test=np.array([.05,.1,.25,.5,.7,.9,1.]);hd=np.exp(-1j*np.outer(test,theta))@f*.0003125/np.sqrt(2*np.pi)
 print('direct vs czt',L,'relative peak',max(abs(hd-np.interp(test,w,h.real)-1j*np.interp(test,w,h.imag)))/max(abs(h)),flush=True)
 np.savez(out/f'L{i}.npz',w=w,h=h,S=S,dlogS=d)
fig,(ax,bx)=plt.subplots(2,1,figsize=(8,6.5),constrained_layout=True)
colors=['#235d91','#cc662d','#008c83']
for i,L in enumerate(Ls):
 w,h,S,d=runs[-1][i];lab=r'$L=\ln(100)$' if i==0 else f'$L={int(L)}$'
 ax.plot(w,S,label=lab,color=colors[i],lw=1.6);bx.plot(w,abs(h)**2/max(abs(h)**2),color=colors[i],lw=1.2)
ax.axhline(2*np.sqrt(2),ls='--',color='gray',lw=.8);ax.axhline(2,ls=':',color='gray');ax.set(xlabel=r'Sharp cutoff $\Omega$',ylabel=r'$S(\Omega)$',xlim=(0,1));ax.legend()
bx.set(xlabel=r'Modular frequency $\omega$',ylabel=r'$|h(\omega)|^2/\max |h|^2$',xlim=(0,1),ylim=(0,.05));bx.set_title('Tail detail (vertical scale restricted)',fontsize=10)
fig.savefig(out/'diagnostic.png',dpi=180)
fig,ax=plt.subplots(figsize=(8,4.8),constrained_layout=True)
ins=ax.inset_axes([.52,.16,.45,.45])
for i,L in enumerate(Ls):
 w,h,S,d=runs[-1][i];lab=r'$L=\ln(100)$' if i==0 else f'$L={int(L)}$'
 ax.plot(w,S,label=lab,color=colors[i],lw=1.8);ins.plot(w,S,color=colors[i],lw=1)
ax.axhline(2*np.sqrt(2),ls='--',color='gray',lw=.9,label=r'$2\sqrt{2}$');ax.set(xlim=(0,.1),ylim=(2.76,2.832),xlabel=r'Sharp modular-frequency cutoff $\Omega$',ylabel=r'$S(\Omega)$');ax.legend(loc='lower left',frameon=False)
ins.set(xlim=(0,1),ylim=(1.2,2.87),xticks=[0,.5,1],yticks=[2,2.828]);ins.set_title('Full computed interval',fontsize=9);ins.axhline(2,ls=':',color='gray',lw=.7);ins.tick_params(labelsize=8)
fig.savefig(out/'proposed-focus.png',dpi=200);fig.savefig(out/'proposed-focus.pdf')

fig,ax=plt.subplots(figsize=(7.2,4.0),constrained_layout=True)
for i,L in enumerate(Ls):
 w,h,S,d=runs[-1][i];sel=w<=.05+1e-12; lab=r'$L=\ln(100)$' if i==0 else f'$L={int(L)}$'
 ax.plot(w[sel],S[sel],label=lab,color=colors[i],lw=1.8)
ax.axhline(2*np.sqrt(2),ls='--',color='#555555',lw=1,label=r'Tsirelson bound $2\sqrt{2}$')
ax.set(xlim=(0,.05),ylim=(2.81,2.830),xlabel=r'Upper modular-frequency cutoff $\Omega$',ylabel=r'Bell--CHSH value $S(\Omega)$')
ax.set_xticks([0,.01,.02,.03,.04,.05]);ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.legend(loc='lower left',frameon=False,fontsize=10);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17)
fig.savefig(out/'Wedge_CHSH_Cutoff_Plot_zoom.png',dpi=220);fig.savefig(out/'Wedge_CHSH_Cutoff_Plot_zoom.pdf')
