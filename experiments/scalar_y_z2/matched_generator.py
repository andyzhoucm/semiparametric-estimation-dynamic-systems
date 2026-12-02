"""Scalar Y; slots 1,2 are zero padding only. Same six Z and three D exogenous paths and RNG draws as the three-Y model."""
import numpy as np
from numba import njit
from legacy_core import d_mean

OMEGA_Z=.4
GAMMA_Z=.4
SIGMA_VZ=np.sqrt(4*GAMMA_Z*OMEGA_Z**2)  # stationary marginal Var(Z_j)=1
OMEGA_D=np.sqrt(.7)
GAMMA_D=.7
SIGMA_VD=np.sqrt(4*GAMMA_D*OMEGA_D**2*.49)  # static-target Var(D_j)=.49

@njit(cache=True)
def _step(s,v,noise,dt,sigma_y,sigma_vd,sigma_vz):
    y=s[0];d=s[3:6];z=s[6:]
    rt=.008314*(300.+20.*np.tanh(z[0]));mu=4.*np.exp(-2./rt)
    dy=-mu*(.6*y+.15*y**3-d[0])+.35*np.sin(z[0])+.20*np.tanh(z[3])
    dm=np.empty(3)
    for j in range(3):dm[j]=.8*np.tanh(z[j]+.5*z[j+3])
    # v[0:3] is D velocity; v[3:9] is Z velocity.
    for j in range(3):
        v[j]+=dt*(-OMEGA_D**2*(d[j]-dm[j])-2*GAMMA_D*v[j])+np.sqrt(dt)*sigma_vd*noise[j]
        s[3+j]+=dt*v[j]
    for j in range(6):
        v[3+j]+=dt*(-OMEGA_Z**2*z[j]-2*GAMMA_Z*v[3+j])+np.sqrt(dt)*sigma_vz*noise[3+j]
        s[6+j]+=dt*v[3+j]
    s[0]+=dt*dy+np.sqrt(dt)*sigma_y*noise[9]
    s[1]=0.
    s[2]=0.

@njit(cache=True)
def _run(state,velocity,noise,dt,obs_steps,n_obs,sigma_y,sigma_vd,sigma_vz):
    out=np.empty((n_obs+1,12));out[0]=state
    for i in range(n_obs*obs_steps):
        _step(state,velocity,noise[i],dt,sigma_y,sigma_vd,sigma_vz)
        if (i+1)%obs_steps==0:out[(i+1)//obs_steps]=state
    return out,state,velocity

@njit(cache=True)
def _burn(state,velocity,noise,dt,sigma_y,sigma_vd,sigma_vz):
    for i in range(noise.shape[0]):
        _step(state,velocity,noise[i],dt,sigma_y,sigma_vd,sigma_vz)
    return state,velocity

def simulate(cfg):
    n=cfg['N']//2;h=cfg['h'];dt=h/10;per=10;burn_time=20.
    n_burn=int(np.ceil(burn_time/dt));sigma_y=cfg['sigma_y']
    out=[];streams=[];initial=[];burn_states=[]
    for tr in range(2):
        ss=np.random.SeedSequence([cfg['seed'],tr]);rng=np.random.default_rng(ss)
        z=rng.normal(size=6);vz=rng.normal(scale=OMEGA_Z,size=6)
        d=.8*np.tanh(z[:3]+.5*z[3:])+rng.normal(scale=.7,size=3)
        vd=rng.normal(scale=.35,size=3)
        y=rng.uniform(-1,1,size=3);y[1:]=0.
        state=np.r_[y,d,z].astype(float);velocity=np.r_[vd,vz].astype(float)
        noise=rng.normal(size=(n_burn,12))
        state,velocity=_burn(state,velocity,noise,dt,sigma_y,SIGMA_VD,SIGMA_VZ)
        burn_states.append(state.tolist());initial.append(state.tolist())
        noise=rng.normal(size=(n*per,12))
        path,_,_=_run(state.copy(),velocity.copy(),noise,dt,per,n,sigma_y,SIGMA_VD,SIGMA_VZ)
        if not np.isfinite(path).all():raise FloatingPointError('Nonfinite smooth-DZ SDE path')
        out.append(path);streams.append(dict(trajectory=tr,seed_entropy=ss.entropy))
    return np.asarray(out),dict(streams=streams,initial_states=initial,post_burnin_states=burn_states,
        steps_per_observation_interval=per,internal_dt=dt,burnin_time=burn_time,
        exogenous_processes={'Z':'dZ=VZ dt; dVZ=-0.16 Z dt-0.8 VZ dt+sqrt(0.256)dWZ; stationary Var(Z)=1',
        'D':'dD=VD dt; dVD=-0.7(D-m(Z))dt-1.4VD dt+0.98dWD; static-target Var(D-m)=0.49'},
        regularity='D,Z have continuously differentiable sample paths in continuous time; velocities are continuous OU-type diffusions. Independent driving Brownian motions across folds and from Y.',
        total_horizon_per_trajectory=n*h,sampler='Euler-Maruyama at dt=h/10 for Y and exogenous velocities; positions updated by new velocity.')
