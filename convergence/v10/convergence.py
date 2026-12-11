"""One-factor convergence tests for the V9 finite-cutoff Bell value.
Run: python convergence.py. Requires numpy/scipy. All outputs stay beside this file.
The adaptive residual transform integrates the plateau analytically and does not use CZT.
"""
from pathlib import Path
import numpy as np,json,csv,time
from scipy.special import roots_legendre
from scipy.signal import czt
from scipy.integrate import simpson,quad_vec
from functools import lru_cache
B=Path(__file__).resolve().parent;Ls=[np.log(100),20,80,100,120,140]
@lru_cache(None)
def nodes(n):
 x,w=roots_legendre(n);u=(x+1)/2;w=w/2;v=w*np.exp(-1/(1-u*u));return u,v/v.sum()
def H(K,n=1024):
 K=np.asarray(K);flat=K.ravel();out=np.empty(flat.shape);small=abs(flat)<1e-4;u,w=nodes(n);out[small]=1-.5*np.dot(w,u*u)*flat[small]**2
 idx=np.flatnonzero(~small)
 for ii in np.array_split(idx,max(1,len(idx)//3000)):
  out[ii]=np.cos(flat[ii,None]*u)@w
 return out.reshape(K.shape)
def xi(th,L,n):
 # Stable products avoid subtracting huge logs or exponentials at large L.
 ep=np.exp(th-L);em=np.exp(-th-L);ss=(ep-em)/2;cc=(ep+em)/2
 return np.exp(1j*ss)*H(cc/20,n)*H(ss/20,n)
def evaluate(L,dt,extra,n,dw):
 T=L+extra;N=int(round(2*T/dt))+1;th=-T+dt*np.arange(N);f=xi(th,L,n);f[[0,-1]]*=.5
 nw=int(round(.05/dw))+1;om=dw*np.arange(nw);h=czt(f,m=nw,w=np.exp(-1j*dw*dt),a=1)*np.exp(1j*om*T)*dt/np.sqrt(2*np.pi)
 return moment(om,h),om,h
def moment(om,h):
 p=abs(h)**2;a=simpson(p,x=om);b=simpson(p*(1+np.exp(-2*np.pi*om)),x=om);c=simpson(p*(1+np.exp(2*np.pi*om)),x=om)
 return float(4*np.sqrt(2)*a/np.sqrt(b*c))
def adaptive(L,tol,dw=.00003125,extra=10):
 om=np.arange(round(.05/dw)+1)*dw;lo=-min(L,35.)
 def residual(s):
  ep=np.exp(s);em=np.exp(-2*L-s);ss=(ep-em)/2;cc=(ep+em)/2
  z=np.exp(1j*ss)*H(cc/20,1024)*H(ss/20,1024);th=L+s
  return (z.real-(s<0))*np.cos(om*th)+z.imag*np.sin(om*th)
 res,err=quad_vec(residual,lo,extra,epsabs=tol,epsrel=tol,points=[0],limit=10000,norm='max')
 plateau=np.sinc(om*L/np.pi)*L;h=2*(plateau+res)/np.sqrt(2*np.pi)
 return moment(om,h),float(err)
def main():
 t=time.time();rows=[];ref=[]
 # Reference deliberately combines the finest settings; one-factor comparisons below keep other inputs fixed.
 for L in Ls:
  val,om,h=evaluate(L,.000625,11,2048,.00003125);ref.append(val);np.savez_compressed(B/f'reference_L{L:.8g}.npz',omega=om,h=h,S=val)
 print('reference',ref,'seconds',time.time()-t,flush=True)
 groups={'rapidity_step':[(.0025,10,1024,.0000625),(.00125,10,1024,.0000625),(.000625,10,1024,.0000625)],'domain':[(.00125,9,2048,.0000625),(.00125,10,2048,.0000625),(.00125,11,2048,.0000625)],'frequency_step':[(.000625,10,1024,.000125),(.000625,10,1024,.0000625),(.000625,10,1024,.00003125)],'bump_nodes':[(.00125,10,512,.0000625),(.00125,10,1024,.0000625),(.00125,10,2048,.0000625)]}
 cache={};details={}
 for name,cfgs in groups.items():
  rr=[]
  for cfg in cfgs:
   vals=[]
   for i,L in enumerate(Ls):
    key=(L,*cfg)
    if key not in cache:cache[key]=evaluate(L,*cfg)[0]
    val=cache[key];vals.append(val);rows.append([name,L,*cfg,0,val,val-ref[i]])
   rr.append(vals)
  details[name]={'configs_dt_extra_nodes_dw':cfgs,'S':rr,'max_spread_per_L':np.ptp(rr,axis=0).tolist()};print(name,details[name]['max_spread_per_L'],'seconds',time.time()-t,flush=True)
 ar=[];ae=[]
 for tol in [1e-8,1e-10,1e-12]:
  vals=[];errs=[]
  for i,L in enumerate(Ls):
   val,err=adaptive(L,tol);vals.append(val);errs.append(err);rows.append(['adaptive_tolerance',L,0,10,1024,.00003125,tol,val,val-ref[i]])
  ar.append(vals);ae.append(errs);print('tol',tol,vals,'seconds',time.time()-t,flush=True)
 details['adaptive']={'tolerances':[1e-8,1e-10,1e-12],'S':ar,'quad_vec_abs_error_estimates_for_residual':ae,'max_spread_per_L':np.ptp(ar,axis=0).tolist(),'max_abs_discrepancy_from_reference':float(np.max(abs(np.array(ar)-ref)))}
 report={'Ls':Ls,'cutoff':.05,'reference_config':{'dt':.000625,'extra':11,'nodes':2048,'dw':.00003125},'reference_S':ref,'one_factor_tests':details,'difference_L100_minus_L80':float(ref[3]-ref[2]),'elapsed_seconds':time.time()-t,'criterion':'absolute delta S < 1e-7 for four-decimal reporting; assess each refinement separately; empirical, not certified bounds'}
 (B/'convergence.json').write_text(json.dumps(report,indent=2));
 with (B/'convergence.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['test','L','dtheta','theta_extra','bump_nodes','domega','adaptive_tolerance','S_0.05','difference_from_reference']);w.writerows(rows)
 print('DONE',report['difference_L100_minus_L80'],flush=True)
if __name__=='__main__':main()
