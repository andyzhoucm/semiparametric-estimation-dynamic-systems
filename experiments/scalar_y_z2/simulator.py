import numpy as np

def observations(endpoints):
    banks=np.zeros((endpoints.shape[0],endpoints.shape[1]-1,5,4))
    banks[:,:,0]=endpoints[:,:-1];banks[:,:,-1]=endpoints[:,1:]
    a=banks.reshape(-1,5,4)
    return dict(Y=a[...,:1],D=a[...,1:2],Z=a[...,2:4],dy=a[:,-1,:1]-a[:,0,:1])
