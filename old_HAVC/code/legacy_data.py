"""Native bestest_air generation. Run with the installed BOPTEST Python."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

BASE = Path('/home/andyzhoucm/code/HVAC/simulators/boptest')
FMU = BASE / 'upstream/testcases/bestest_air/models/wrapped.fmu'
DT = .5  # minutes
HORIZON = 120
FIELDS = ['zon_reaTRooAir_y', 'fcu_reaFloSup_y', 'fcu_oveTSup_y',
          'fcu_reaPFan_y', 'fcu_reaPHea_y', 'fcu_reaPCoo_y',
          'zon_reaPPlu_y', 'zon_reaPLig_y',
          'zon_weaSta_reaWeaTDryBul_y', 'zon_weaSta_reaWeaHGloHor_y',
          'zon_weaSta_reaWeaHDirNor_y', 'zon_weaSta_reaWeaHDifHor_y']
INPUTS = ['fcu_oveFan_activate', 'fcu_oveFan_u', 'fcu_oveTSup_activate', 'fcu_oveTSup_u']
START = 180 * 86400.
WARMUP = 2 * 86400.


def read(model):
    values = np.asarray(model.get(FIELDS)).reshape(-1)
    values[[0, 2, 8]] -= 273.15
    return values


def command(model, control):
    model.set(INPUTS, [True, float(control[0]), True, float(control[1]) + 273.15])


def reset(model):
    model.reset()
    model.setup_experiment(start_time=START)
    model.initialize()
    command(model, [.55, 22.])
    for t in np.arange(START, START + WARMUP, 300):
        model.do_step(current_t=t, step_size=300, new_step=True)


def plan(days, seed):
    n = int(days * 1440 / DT)
    controls = np.zeros((n, 2))
    # Independent streams and staggered holds; occasional 2h holds support the evaluation duration.
    for channel in range(2):
        rng = np.random.default_rng(seed + 37 * channel)
        t = 0
        while t < n:
            minute = (t * DT) % 1440
            occupied = 480 <= minute < 1080
            if rng.random() < .5:
                value = rng.uniform(.2, .95) if channel == 0 else rng.uniform(18., 30.)
            else:
                value = (np.clip(rng.normal(.7 if occupied else .4, .15), .2, .95) if channel == 0
                         else np.clip(rng.normal(22. if occupied else 26., 2.5), 18., 30.))
            hold = int(rng.choice([5, 10, 20, 60, 120], p=[.45, .25, .15, .1, .05]) / DT)
            controls[t:min(t + hold, n), channel] = value
            t += hold
    return controls


def flow_states(controls, k):
    x1 = np.zeros(len(controls) + 1)
    x2 = x1.copy()
    mid = np.zeros(len(controls))
    x1[0] = x2[0] = .55
    e = np.exp(-k * DT)
    eh = np.exp(-k * DT / 2)
    for j, control in enumerate(controls[:, 0]):
        mid[j] = eh * (x2[j] + k * DT / 2 * x1[j]) + control * (1 - eh * (1 + k * DT / 2))
        x1[j+1] = e * x1[j] + (1-e) * control
        x2[j+1] = e * (x2[j] + k * DT * x1[j]) + control * (1 - e * (1 + k * DT))
    return x1, x2, mid


def replay_context(model, controls, origin):
    paths=np.zeros((2,2,int(HORIZON/DT)))
    initial=[]
    for kind in range(2):
        for arm in range(2):
            reset(model)
            t0=START+WARMUP
            changes=np.r_[0,np.flatnonzero(np.any(np.diff(controls[:origin],axis=0)!=0,axis=1))+1,origin]
            for begin,end in zip(changes[:-1],changes[1:]):
                command(model,controls[begin])
                model.do_step(current_t=t0+begin*DT*60,step_size=(end-begin)*DT*60,new_step=True)
            initial.append(read(model)[0])
            for j in range(int(HORIZON/DT)):
                u=([.3 if arm==0 else .8,20.] if kind==0 else [.6,20. if arm==0 else 24.])
                command(model,u)
                model.do_step(current_t=t0+(origin+j)*DT*60,step_size=DT*60,new_step=True)
                paths[kind,arm,j]=read(model)[0]
    return paths,initial


def replay_worker_init(root):
    import os
    from pyfmi import load_fmu
    global REPLAY_MODEL, REPLAY_CONTROLS
    REPLAY_MODEL=load_fmu(str(FMU),log_file_name=str(Path(root)/f'work/replay_{os.getpid()}.log'),log_level=2)
    saved=np.load(Path(root)/'data.npz')
    REPLAY_CONTROLS=[saved[f'controls{i}'] for i in range(2)]


def replay_worker(item):
    index,trajectory,origin=item
    paths,initial=replay_context(REPLAY_MODEL,REPLAY_CONTROLS[trajectory],origin)
    return index,paths,initial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--days', type=int, default=20)
    parser.add_argument('--counterfactual-only', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    root = args.output.resolve()
    (root/'work').mkdir(exist_ok=True)
    from pyfmi import load_fmu
    model = load_fmu(str(FMU), log_file_name=str(root/'work/simulation.log'), log_level=2)
    reset(model)
    t = START + WARMUP
    flow = [.55]
    command(model, [.85, 22.])
    for j in range(24):
        model.do_step(current_t=t+j*5, step_size=5, new_step=True)
        flow.append(float(np.asarray(model.get('fcu_reaFloSup_y')).ravel()[0])/.55)
    times = np.arange(25)*5/60
    def flow_response(logk):
        k = np.exp(logk[0])
        return .85 + (.55-.85)*(1+k*times)*np.exp(-k*times)
    fit = least_squares(lambda x:flow_response(x)-flow, np.log([10.]), bounds=(np.log([.5]),np.log([100.])))
    k = float(np.exp(fit.x[0]))
    flow_rmse = float(np.sqrt(np.mean((flow_response(fit.x)-flow)**2)))
    print(f'Actuator calibration k={k:.5f}/min, normalized flow RMSE={flow_rmse:.6g}',flush=True)
    traces = []
    summaries = []
    if args.counterfactual_only:
        saved = np.load(root/'data.npz')
        traces = [{key:saved[f'{key}{i}'] for key in ('signals','controls','y','x1','x2','flow_mid')} for i in range(2)]
        for i,trace in enumerate(traces):
            signal,control=trace['signals'],trace['controls']
            summaries.append(dict(trajectory=i,temperature_range_C=[float(signal[:,0].min()),float(signal[:,0].max())],
                control_correlation=float(np.corrcoef(control.T)[0,1]),
                flow_prediction_rmse=float(np.sqrt(np.mean((signal[:,1]/.55-trace['x2'])**2))),
                fan_range=[float(control[:,0].min()),float(control[:,0].max())],
                supply_range_C=[float(control[:,1].min()),float(control[:,1].max())]))
    for trajectory in range(0 if args.counterfactual_only else 2):
        controls = plan(args.days, 20261104 + trajectory*1009)
        reset(model)
        signals = [read(model)]
        t0 = START + WARMUP
        for j, u in enumerate(controls):
            command(model, u)
            status = model.do_step(current_t=t0+j*DT*60, step_size=DT*60, new_step=True)
            if status != 0:
                raise RuntimeError(f'FMU step failed: {status}')
            signals.append(read(model))
            if (j+1) % int(1440/DT) == 0:
                print(f'Trajectory {trajectory}: day {(j+1)*DT/1440:.0f}/{args.days}',flush=True)
        signals = np.asarray(signals)
        noise = np.random.default_rng(20261104 + 101 + trajectory*1009).normal(0,.03,len(signals))
        x1,x2,mid = flow_states(controls,k)
        trace = dict(signals=signals.astype(np.float32), controls=controls.astype(np.float32),
                     y=(signals[:,0]+noise).astype(np.float32), x1=x1.astype(np.float32),
                     x2=x2.astype(np.float32), flow_mid=mid.astype(np.float32))
        traces.append(trace)
        stats = dict(trajectory=trajectory, temperature_range_C=[float(signals[:,0].min()),float(signals[:,0].max())],
                     control_correlation=float(np.corrcoef(controls.T)[0,1]),
                     flow_prediction_rmse=float(np.sqrt(np.mean((signals[:,1]/.55-x2)**2))),
                     fan_range=controls[:,0][[np.argmin(controls[:,0]),np.argmax(controls[:,0])]].tolist(),
                     supply_range_C=[float(controls[:,1].min()),float(controls[:,1].max())])
        summaries.append(stats)
        print(json.dumps(stats),flush=True)
    if not args.counterfactual_only:
        np.savez_compressed(root/'data.npz', **{f'{key}{i}':value for i,tr in enumerate(traces) for key,value in tr.items()})
    # Independently replay identical recorded histories because this FMU cannot snapshot its state.
    rng = np.random.default_rng(7823)
    candidates = np.arange(int(17*1440/DT), int((args.days*1440-HORIZON)/DT)+1, int(180/DT))
    contexts = [(i,int(t)) for i in range(2) for t in sorted(rng.choice(candidates,16,replace=False))]
    true_paths = np.zeros((2,2,len(contexts),int(HORIZON/DT)))
    starts = []
    progress=root/'work/counterfactual_progress.npz'
    if progress.exists():
        saved=np.load(progress)
        true_paths=saved['paths'];starts=saved['starts'].tolist()
    pending=[(i,tr,origin) for i,(tr,origin) in enumerate(contexts) if i>=len(starts)]
    pool=None
    if args.workers>1:
        import multiprocessing
        model.terminate();model.free_instance();model=None
        pool=multiprocessing.get_context('spawn').Pool(args.workers,initializer=replay_worker_init,initargs=(str(root),))
        results=pool.imap(replay_worker,pending)
    else:
        results=((i,*replay_context(model,traces[tr]['controls'],origin)) for i,tr,origin in pending)
    for index,paths,initial in results:
        true_paths[:,:,index]=paths
        starts.append(initial)
        np.savez_compressed(progress,paths=true_paths,starts=np.array(starts))
        print(f'Counterfactual context {index+1}/{len(contexts)} replayed; arm initial spread={np.ptp(initial):.3g} C',flush=True)
    if pool is not None:pool.close();pool.join()
    truth = true_paths[:,1]-true_paths[:,0]
    config=dict(case='bestest_air',dt_minutes=DT,days=args.days,trajectories=2,
                warmup_days=2,seed=20261104,measurement_noise_sd_C=.03,
                fields=FIELDS,actuator_k_per_minute=k,actuator_calibration_rmse=flow_rmse,
                pilot='Separate calibration and capacity check; no test-label fitting',
                contexts=contexts,paired_initial_max_difference=float(np.ptp(starts,axis=1).max()),
                replay_factual_initial_max_difference=float(np.max(np.abs(np.array(starts)[:,0]-np.array([traces[i]['signals'][origin,0] for i,origin in contexts])))),
                intervention='2h constant fan .3 vs .8 at supply20C; supply20 vs24C at fan .6; identical prior history',
                summaries=summaries)
    (root/'data_config.json').write_text(json.dumps(config,indent=2))
    np.savez_compressed(root/'interventions.npz',paths=true_paths,true_effect=truth,contexts=np.array(contexts))
    if model is not None:model.terminate();model.free_instance()
    print('DATA_AND_COUNTERFACTUALS_COMPLETE',flush=True)


if __name__=='__main__':main()
