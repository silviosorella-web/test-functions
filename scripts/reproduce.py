"""Reconstruct numerical table and illustrations from the manuscript definitions.
Figure 1/2 historical generators were unavailable; their reconstructions are
written separately from the preserved published PDFs. Figure 3 uses saved
spectra from the documented convergence audit and no data smoothing.
"""
from pathlib import Path
import sys,argparse,csv,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import scipy,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import roots_legendre
from scipy.integrate import simpson
import chsh
chsh.leggauss=roots_legendre
COLORS=['#235d91','#cc662d','#008c83']

def figure3():
 fig,ax=plt.subplots(figsize=(7.2,4.0),constrained_layout=True)
 for i,label in enumerate([r'$L=\ln(100)$',r'$L=20$',r'$L=80$']):
  a=np.load(ROOT/f'data/spectra/L{i}.npz');w,S=a['w'],a['S'];sel=w<=.05+1e-12
  ax.plot(w[sel],S[sel],label=label,color=COLORS[i],lw=1.8)
 ax.axhline(2*np.sqrt(2),ls='--',color='#555555',lw=1,label=r'Tsirelson bound $2\sqrt{2}$')
 ax.set(xlim=(0,.05),ylim=(2.81,2.830),xlabel=r'Upper modular-frequency cutoff $\Omega$',ylabel=r'Bell--CHSH value $S(\Omega)$')
 ax.set_xticks([0,.01,.02,.03,.04,.05]);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
 ax.legend(loc='lower left',frameon=False,fontsize=10);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17)
 for ext in ['pdf','png']:fig.savefig(ROOT/f'results/Wedge_CHSH_Cutoff_Plot.{ext}',dpi=220)
 plt.close(fig)

def illustrations():
 H=chsh.make_H(1024);fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
 for i,L in enumerate([np.log(100),20,80]):
  w,h,norm=chsh.h_omega(L,H,.000625,10,-1,1,.0000625)
  P=abs(h)**2/norm
  ax.plot(w,P,color=COLORS[i],label=r'$L=\ln(100)$' if i==0 else f'$L={L}$')
  np.savez_compressed(ROOT/f'results/spectral_density_L{i}.npz',omega=w,h=h,P=P,norm=norm)
 ax.set(xlim=(-1,1),xlabel=r'Modular frequency $\omega$',ylabel=r'$P(\omega)$');ax.legend()
 fig.savefig(ROOT/'results/figure2_reconstructed.pdf');fig.savefig(ROOT/'results/figure2_reconstructed.png',dpi=180);plt.close(fig)
 u,weight=roots_legendre(1024);Z=np.sum(weight*np.exp(-1/(1-u*u)))
 x0=.01;eps=.0005;x=np.linspace(x0-eps,x0+eps,160);t=np.linspace(-eps,eps,160);X,T=np.meshgrid(x,t)
 def B(q):
  y=q/eps;result=np.zeros_like(y);inside=abs(y)<1;result[inside]=np.exp(-1/(1-y[inside]**2))/(eps*Z);return result
 F=B(X-x0)*B(T);np.savez_compressed(ROOT/'results/figure1_grid.npz',x=x,t=t,f=F)
 fig=plt.figure(figsize=(7,5),constrained_layout=True);ax=fig.add_subplot(projection='3d');ax.plot_surface(X,T,F,cmap='viridis',linewidth=0);ax.set(xlabel='x',ylabel='t',zlabel=r'$f_\epsilon(x,t)$')
 fig.savefig(ROOT/'results/figure1_reconstructed.pdf');fig.savefig(ROOT/'results/figure1_reconstructed.png',dpi=180);plt.close(fig)

def table(quick=False):
 H=chsh.make_H(512 if quick else 1024);rows=[];Ls=[np.log(100),20,80,100,120,140];cuts=[.05,.1,.25,.5]
 for L in Ls:
  w,h,norm=chsh.h_omega(L,H,.0025 if quick else .000625,9 if quick else 10,0,.5,.00025 if quick else .0000625)
  vals=[chsh.S_of(w,h,O) for O in cuts];rows.append([L,*vals]);print(L,vals,flush=True)
  np.savez_compressed(ROOT/f'results/table_profile_L{L:.5f}.npz',omega=w,h=h,norm=norm)
 name='table_quick.csv' if quick else 'table_fine.csv'
 with (ROOT/'results'/name).open('w') as f:
  writer=csv.writer(f);writer.writerow(['L','S_0.05','S_0.1','S_0.25','S_0.5']);writer.writerows(rows)
 expected=np.array([[2.8136,2.7686,2.4853,1.9433],[2.8146,2.7857,2.7088,2.5076],[2.8247,2.8181,2.7937,2.6948],[2.8246,2.8207,2.7989,2.7199],[2.8252,2.8211,2.8032,2.7376],[2.8260,2.8224,2.8071,2.7492]])
 assert np.array_equal(np.round(np.array(rows)[:,1:],4),expected),'Does not reproduce displayed table'
 print('PASS: all 24 displayed table entries reproduced to four decimal places',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('target',choices=['figure3','illustrations','table','all']);parser.add_argument('--quick',action='store_true');args=parser.parse_args()
 (ROOT/'results').mkdir(exist_ok=True)
 if args.target in ['table','all']:table(args.quick)
 if args.target in ['illustrations','all']:illustrations()
 if args.target in ['figure3','all']:figure3()
 (ROOT/'results/environment.json').write_text(json.dumps({'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__},indent=2)+'\n')
