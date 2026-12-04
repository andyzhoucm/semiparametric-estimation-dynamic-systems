"""K=2 trajectory-held-out LDML; no simulation or iterative-DML refitting."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,hashlib,time,traceback,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar,brentq
from sklearn.preprocessing import SplineTransformer
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'experiments/scalar_y_z2'))
from simulator import observations
from legacy_core import targets,features,fit_regressor,f_phys,grad_phys
SOURCE=Path(os.environ.get('LDML_DATA_ROOT','/root/dynamic_dml_scalar_y_z2_h001_R20/results'))
OUT=Path(os.environ.get('LDML_OUTPUT_ROOT', str(REPO/'results/scalar_y_z2_LDML_R50'))).resolve()
OUT.mkdir(parents=True,exist_ok=True)
BOUNDS=(.1,8.)

def write(path,obj):
 path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def pilot(w,x,ix,h):
 basis=SplineTransformer(n_knots=6,degree=3,include_bias=False).fit_transform(x[ix])
 basis=np.column_stack([np.ones(len(ix)),basis])
 u,s,_=np.linalg.svd(basis,full_matrices=False)
 q=u[:,s>max(basis.shape)*np.finfo(float).eps*s[0]]
 y=w['dy'][ix,0]/h
 def loss(theta):
  f=f_phys(w['Y'][ix,0],w['D'][ix,0],w['Z'][ix,0],[theta])[:,0]
  r=y-f
  return float(np.mean((r-q@(q.T@r))**2))
 grid=np.linspace(*BOUNDS,101);vals=np.array([loss(t) for t in grid]);j=int(vals.argmin())
 lo=grid[max(j-1,0)];hi=grid[min(j+1,100)]
 result=minimize_scalar(loss,bounds=(lo,hi),method='bounded',options={'xatol':1e-9})
 candidates=[(float(result.x),float(result.fun)),(BOUNDS[0],loss(BOUNDS[0])),(BOUNDS[1],loss(BOUNDS[1]))]
 theta,value=min(candidates,key=lambda t:t[1])
 return theta,dict(theta=theta,profile_MSE=value,basis_rank=q.shape[1],rows=len(ix),at_boundary=bool(min(abs(theta-BOUNDS[0]),abs(theta-BOUNDS[1]))<1e-5))

def one(task):
 import torch
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 n,rep=task;out=OUT/f'cells/N{n}/rep_{rep:02d}';out.mkdir(parents=True,exist_ok=True)
 saved=out/'result.json'
 if saved.exists():return json.loads(saved.read_text())
 started=time.monotonic();src=SOURCE/f'N{n}/rep_{rep:02d}'
 try:
  cfg=json.loads((src/'config.json').read_text());h=cfg['h'];cfg['device']='cuda';assert cfg['integration_f']==cfg['integration_gradient']=='left'
  raw=(src/'trajectories.npz').read_bytes();digest=hashlib.sha256(raw).hexdigest()
  with np.load(src/'trajectories.npz') as z:states=z['states'];assert states.shape==(2,n//2+1,4)
  w=observations(states);x=features(w,'start');m=n//2;eps=np.full(n,np.nan);gg=np.full(n,np.nan);folds=[];pilots=[]
  for k in range(2):
   train=np.arange((1-k)*m,(2-k)*m);held=np.arange(k*m,(k+1)*m)
   gap=int(np.ceil(1./h));cut=m//2
   pi=train[:cut-gap];pool=train[cut:];vcut=int(.8*len(pool));tr=pool[:vcut-gap];va=pool[vcut:]
   if min(len(pi),len(tr),len(va))<20:raise ValueError('Insufficient blocked training data')
   pt,pdiag=pilot(w,x,pi,h);pilots.append(pt)
   et,gt,_=targets(w,np.array([pt]),h,cfg)
   split=dict(train=tr,validation=va,test=held)
   fits=[]
   for target,offset in [(et,3),(gt,4)]:
    predict,curve=fit_regressor(x,target,split,cfg,cfg['seed']+offset+100*k)
    pred=predict(x[held])[:,0];fits.append(pred)
    selected=[r for r in curve if r['epoch']==-1 and r['split']=='validation']
    pdiag.setdefault('nuisance',[]).append(dict(target='epsilon' if offset==3 else 'G',validation=selected,epochs=max(r['epoch'] for r in curve)))
   eps[held],gg[held]=fits
   folds.append(dict(fold=k,pilot=pdiag,pilot_rows=len(pi),nuisance_train_rows=len(tr),nuisance_valid_rows=len(va),evaluation_rows=len(held),gap_rows=gap,source_trajectory=1-k))
  assert np.isfinite(eps).all() and np.isfinite(gg).all()
  y=w['dy'][:,0]/h;Y=w['Y'][:,0];D=w['D'][:,0];Z=w['Z'][:,0]
  def score(t):
   f=f_phys(Y,D,Z,[t])[:,0];grad=grad_phys(Y,D,Z,[t])[:,0,0]
   return float(np.mean((y-f-eps)*(-grad+gg)))
  # Frozen nuisance predictions throughout all score evaluations.
  grid=np.linspace(*BOUNDS,1601);values=np.array([score(t) for t in grid]);roots=[]
  for i in range(len(grid)-1):
   if values[i]==0:roots.append(float(grid[i]))
   elif values[i]*values[i+1]<0:roots.append(float(brentq(score,grid[i],grid[i+1],xtol=1e-12)))
  if values[-1]==0:roots.append(float(grid[-1]))
  if roots:
   theta=min(roots,key=lambda t:abs(t-np.mean(pilots)));status='root';success=True
  else:
   candidates=[(float(grid[i]),float(values[i]**2)) for i in [0,len(grid)-1]]
   for i in range(1,len(grid)-1):
    if values[i]**2<=min(values[i-1]**2,values[i+1]**2):
     sol=minimize_scalar(lambda t:score(t)**2,bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-12})
     candidates.append((float(sol.x),float(sol.fun)))
   theta,_=min(candidates,key=lambda v:v[1]);status='bounded_score_minimum_no_root';success=True
  result=dict(N=n,replication=rep,true_parameter=2.,LDML_estimate=theta,convergence_status=status,success=success,root_count=len(roots),roots=roots,normalized_score=score(theta),integral_score=h*h*score(theta),pilot_mean=float(np.mean(pilots)),folds=folds,source_sha256=digest,elapsed_seconds=time.monotonic()-started)
 except Exception as e:
  result=dict(N=n,replication=rep,true_parameter=2.,LDML_estimate=None,convergence_status='failure',success=False,error=repr(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-started)
 write(saved,result)
 print(n,rep,result['convergence_status'],result.get('LDML_estimate'),flush=True)
 return result

def summarize():
 records=[json.loads(p.read_text()) for p in (OUT/'cells').glob('N*/rep_*/result.json')]
 compact=[{k:r.get(k) for k in ['N','replication','true_parameter','LDML_estimate','convergence_status','success','root_count','normalized_score','pilot_mean','source_sha256','elapsed_seconds']} for r in records]
 df=pd.DataFrame(compact).sort_values(['N','replication']);df.to_csv(OUT/'estimates.csv',index=False)
 base=pd.read_csv(REPO/'results/scalar_y_z2_R50/individual_estimates.csv');rows=[]
 for n in [2000,5000,7000,10000]:
  a=df[df.N.eq(n)];truth=base[base.N.eq(n)]
  rows.append(dict(N=n,completed=len(a),failures=int((~a.success).sum()),Iterative_DML_Relative_RMSE_percent=100*np.sqrt(np.mean((truth.theta-2)**2))/2,LDML_Relative_RMSE_percent=100*np.sqrt(np.mean((a.LDML_estimate-2)**2))/2 if len(a)==50 and a.success.all() else None,root_solutions=int(a.convergence_status.eq('root').sum()),no_root_minima=int(a.convergence_status.eq('bounded_score_minimum_no_root').sum())))
 summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
 for key,label in [('Iterative_DML_Relative_RMSE_percent','Iterative DML'),('LDML_Relative_RMSE_percent','LDML (K=2 blocked adaptation)')]:ax.plot(summary.N,summary[key],'o-',label=label)
 ax.set(xlabel='Sample size',ylabel='Relative RMSE (%)',xticks=summary.N);ax.grid(alpha=.2);ax.legend();fig.savefig(OUT/'comparison.png',dpi=220)
 print(summary.to_string(index=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--summarize',action='store_true');args=p.parse_args()
 if not args.summarize:
  with ProcessPoolExecutor(args.workers) as pool:
   for f in as_completed([pool.submit(one,(n,r)) for n in [2000,5000,7000,10000] for r in range(50)]):f.result()
 summarize()
