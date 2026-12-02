"""A nonlinear HVAC interaction, explicit thermal feedback, and an open-loop background."""
import numpy as np
import torch
from torch import nn

from data import DT, HORIZON

NAMES = ['kappa', 'fan_exponent', 'lambda']
INITIAL = np.array([.18, 1.2, .12])
LOW = np.array([.03, .4, .005])
HIGH = np.array([.6, 2.5, .8])
OFFSETS = np.r_[np.arange(-360.,-10.,5.),np.arange(-10.,0.,DT)]
FEATURES = 14


def tokens(trace, starts, delta=0, temperature_history=True):
    offsets=np.r_[OFFSETS,np.arange(0,delta+DT/2,DT)] if delta else OFFSETS
    index=starts[:,None]+np.rint(offsets/DT).astype(int)[None]
    signal=trace['signals'][index]
    history=np.broadcast_to(offsets[None]<0,index.shape)
    ci=np.clip(index,0,len(trace['controls'])-1)
    controls=trace['controls'][ci]
    phase=((182*1440+index*DT)%1440)*2*np.pi/1440
    # Keep the architecture and initialization identical when omitting this input.
    temperature=np.where(history,(trace['y'][index]-24)/5,0) if temperature_history else np.zeros_like(index,dtype=float)
    columns=[temperature,
             (signal[...,8]-15)/15,signal[...,9]/800,signal[...,10]/800,signal[...,11]/800,
             signal[...,6]/200,signal[...,7]/200,
             np.where(history,controls[...,0],0),np.where(history,(controls[...,1]-24)/6,0),
             np.where(history,signal[...,1]/.55,0),np.sin(phase),np.cos(phase),
             np.broadcast_to(offsets[None]/360,index.shape),history.astype(float)]
    return np.stack(columns,-1).astype(np.float32)


def starts(trace, split, dml=False):
    low,high={'train':(1,15),'validation':(15,17),'test':(17,20)}[split]
    lower=int(low*1440/DT);upper=int((high*1440-HORIZON)/DT)
    if dml:
        points=np.flatnonzero(np.any(np.diff(trace['controls'],axis=0)!=0,axis=1))+1
        return points[(points>=lower)&(points<=upper)]
    stride=10 if split=='train' else 30
    return np.arange(lower,upper+1,int(stride/DT))


def arrays(trace, origins):
    future=origins[:,None]+np.arange(int(HORIZON/DT))[None]
    sig=trace['signals'][origins]
    z=np.column_stack([(sig[:,8]-15)/15,sig[:,9]/800,sig[:,10]/800,sig[:,11]/800,
                       sig[:,6]/200,sig[:,7]/200]).astype(np.float32)
    return dict(tokens=tokens(trace,origins),flow=trace['flow_mid'][future],supply=trace['controls'][future,1],
                outside=sig[:,8],z=z,initial=trace['y'][origins],minute=(182*1440+origins*DT).astype(np.float32),
                target=trace['y'][future+1],true=trace['signals'][future+1,0],
                controls=trace['controls'][future],x1=trace['x1'][origins],x2=trace['x2'][origins])


def labels(trace, origins, theta, delta):
    a,p,lam=theta
    index=origins[:,None]+np.arange(int(delta/DT))[None]
    y=(trace['y'][index]+trace['y'][index+1])/2
    outside=(trace['signals'][index,8]+trace['signals'][index+1,8])/2
    flow=np.maximum(trace['flow_mid'][index],1e-6)
    hvac=a*flow**p*(trace['controls'][index,1]-y)
    envelope=lam*(outside-y)
    integral=DT*(hvac+envelope).sum(1)
    gradient=DT*np.stack([hvac,hvac*p*np.log(flow),envelope],-1).sum(1)
    residual=trace['y'][origins+int(delta/DT)]-trace['y'][origins]-integral
    return np.column_stack([residual,gradient]).astype(np.float32)


class Encoder(nn.Module):
    def __init__(self,features=FEATURES):
        super().__init__()
        self.input=nn.Linear(features,128)
        layer=nn.TransformerEncoderLayer(128,8,512,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.layers=nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
        self.query=nn.Parameter(torch.randn(128)*.02)
        self.norm=nn.LayerNorm(128)

    def forward(self,x):
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            h=self.layers(self.input(x))
            weights=torch.softmax((h*self.query).sum(-1)/128**.5,1)
            return self.norm((h*weights[...,None]).sum(1)).float()


class Nuisance(nn.Module):
    def __init__(self,features=FEATURES):
        super().__init__()
        self.encoder=Encoder(features)
        self.head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,4))

    def forward(self,x):return self.head(self.encoder(x))


class Structure(nn.Module):
    def __init__(self,theta=INITIAL):
        super().__init__()
        self.log_theta=nn.Parameter(torch.tensor(np.log(theta),dtype=torch.float32))

    def theta(self):return self.log_theta.exp()

    @torch.no_grad()
    def project(self):
        self.log_theta.clamp_(torch.tensor(np.log(LOW),device=self.log_theta.device),
                              torch.tensor(np.log(HIGH),device=self.log_theta.device))


class Background(nn.Module):
    def __init__(self,features=FEATURES):
        super().__init__()
        self.encoder=Encoder(features)
        self.initial=nn.Linear(128,1)
        nn.init.zeros_(self.initial.weight);nn.init.zeros_(self.initial.bias)
        self.rate=nn.Sequential(nn.Linear(137,128),nn.GELU(),nn.Linear(128,1))

    def forward(self,batch):
        h=self.encoder(batch['tokens'])
        t=(torch.arange(int(HORIZON/DT),device=h.device)+.5)*DT
        phase=(batch['minute'][:,None]+t[None])*2*torch.pi/1440
        relative=(t/HORIZON)[None].expand(len(h),-1)
        future=torch.cat([h[:,None].expand(-1,len(t),-1),batch['z'][:,None].expand(-1,len(t),-1),
                          torch.stack([relative,phase.sin(),phase.cos()],-1)],-1)
        drift=2*torch.tanh(self.rate(future).squeeze(-1))
        y0=batch['initial']+.15*torch.tanh(self.initial(h).squeeze(-1))
        return y0,drift


def rollout(structure,background,batch,f_only=False):
    a,p,lam=structure.theta()
    initial,drift=background(batch)
    if f_only:drift=torch.zeros_like(drift)
    conductance=a*batch['flow'].clamp_min(1e-6)**p
    rate=conductance+lam
    forcing=conductance*batch['supply']+lam*batch['outside'][:,None]+drift
    decay_log=-DT*rate
    increment=-torch.expm1(decay_log)*forcing/rate
    cumulative=decay_log.cumsum(1)
    difference=cumulative[:,:,None]-cumulative[:,None,:]
    mask=torch.ones(difference.shape[-2:],device=difference.device,dtype=torch.bool).tril()
    weights=torch.exp(difference.masked_fill(~mask,-torch.inf))
    return cumulative.exp()*initial[:,None]+torch.bmm(weights,increment[...,None]).squeeze(-1)


def intervention(base,kind,arm,k):
    changed={key:value.clone() for key,value in base.items()}
    u,s=([.3 if arm==0 else .8,20.] if kind==0 else [.6,20. if arm==0 else 24.])
    changed['controls'][...,0]=u;changed['controls'][...,1]=s;changed['supply'].fill_(s)
    x1,x2=base['x1'].clone(),base['x2'].clone();flow=[]
    e=np.exp(-k*DT);eh=np.exp(-k*DT/2)
    for j in range(base['flow'].shape[1]):
        flow.append(eh*(x2+k*DT/2*x1)+u*(1-eh*(1+k*DT/2)))
        x1,x2=e*x1+(1-e)*u,e*(x2+k*DT*x1)+u*(1-e*(1+k*DT))
    changed['flow']=torch.stack(flow,1)
    return changed
