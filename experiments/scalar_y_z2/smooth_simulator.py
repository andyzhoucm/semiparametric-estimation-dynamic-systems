"""Project independent decoupled coordinates, preserving previous scalar data exactly."""
from matched_generator import simulate as full_simulate
import numpy as np

def simulate(cfg):
    full,meta=full_simulate(cfg)
    ix=[0,3,6,9]
    states=full[:,:,ix].copy()
    for key in ['initial_states','post_burnin_states']:
        meta[key]=np.asarray(meta[key])[:,ix].tolist()
    meta['state_layout']=['Y','D','Z1','Z2']
    meta['matched_coordinates']='Y0,D0,Z0,Z3 from prior scalar generator; remaining decoupled coordinates discarded, never passed to nuisance'
    return states,meta
