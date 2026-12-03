"""Record untouched BESTEST Air thermostat operation in disjoint weather blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from pyfmi import load_fmu

from src.features.distributed_lag import LagFeatures, WINDOWS_S
from src.features.thermal_input import port_temperature, thermal_input
from src.simulator.boptest import COMMANDS, ENV, SIGNALS, advance, inspect, prepare

ROOT = Path(__file__).resolve().parents[2]
# Only exterior weather, clock and internal-load schedule can enter the nuisance.
Z = ["outdoor_K", "ghi_W_m2", "direct_W_m2", "diffuse_W_m2", "outdoor_RH", "occupancy_people", "lighting_W", "plug_W"]
D = ["Q_J", *(f"X{i}_J" for i in range(1, 7))]


def collect(config, trace, folder):
    start_clock = perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    start = (trace["start_day_of_year"] - 1) * 86400
    stop = start + trace["days"] * 86400
    step, interval = config["step_s"], config["fit_interval_s"]
    warmup = config["warmup_days"] * 86400
    ts = np.arange(start, stop + 1, step)
    fmu = (ROOT / config["fmu"]).resolve()
    model = load_fmu(str(fmu), log_file_name=str(folder / "fmi.log"), log_level=3)
    signals = {key: spec for key, spec in SIGNALS.items() if not key.startswith("wall_")}
    try:
        prepare(model, start - warmup, config)
        for t in range(start - warmup, start, config["warmup_step_s"]):
            advance(model, t, config["warmup_step_s"])
        refs = np.array([model.get_variable_valueref(name) for name, unit in signals.values()], dtype=np.uint32)
        bool_refs = np.array([model.get_variable_valueref(names[1]) for names in COMMANDS.values()], dtype=np.uint32)
        if model.get_boolean(bool_refs).any():
            raise RuntimeError("Natural HVAC override active before recording")
        occupancy_density = float(model.get('mod.zon.occ.occ_density')[0])
        names = [n for n in inspect(fmu)['boolean_inputs'] if n.endswith('_activate')]
        if not names:
            raise RuntimeError('No thermostat override activation inputs found in FMU metadata')
        activations = np.array([model.get_variable_valueref(n) for n in names], dtype=np.uint32)
        if model.get_boolean(activations).any():
            raise RuntimeError('A thermostat input is overridden')
        rows = np.empty((len(ts), len(refs)))
        for i, t in enumerate(ts):
            rows[i] = model.get_real(refs)
            if i < len(ts) - 1:
                advance(model, t, step)
        if model.get_boolean(activations).any():
            raise RuntimeError('Natural thermostat override active after recording')
        model.terminate()
    finally:
        model.free_instance()
    frame = pd.DataFrame(rows, columns=signals).assign(time_s=ts)
    frame['occupancy_people'] = frame.occupied_fraction * 48 * occupancy_density
    frame['supply_K'] = port_temperature(frame.sup_h_J_kg, frame.sup_water_kg_kg, config['medium'])
    frame['Q_W'] = thermal_input(frame.flow_kg_s, frame.supply_K, frame.room_K, config['cp_J_kgK'])
    gap = np.max(np.abs(frame.supply_K - frame.supply_setpoint_K))
    if not np.isfinite(frame.to_numpy()).all() or gap > config['validation']['supply_K']:
        raise RuntimeError('Natural trajectory port temperature verification failed')
    lag = LagFeatures(ts, frame.Q_W.to_numpy()[:-1], frame.Q_W.to_numpy()[1:])
    frame[[f'X{i}_W' for i in range(1, 7)]] = lag.means(ts)
    frame.to_csv(folder / 'observations.csv.gz', index=False)
    history = max(WINDOWS_S.max(), -min(config['history_offsets_s']))
    starts = np.arange(start+history, stop, interval)
    ends = starts + interval
    a, b = (starts-start)//step, (ends-start)//step
    data = pd.DataFrame(lag.integrated(starts, ends), columns=D[1:])
    data[D[0]] = lag.first[b] - lag.first[a]
    data['delta_Y_K'] = frame.room_K.to_numpy()[b] - frame.room_K.to_numpy()[a]
    data['start_s'], data['end_s'] = starts, ends
    cooling = (frame.cooling_W.to_numpy() > config['validation']['cooling_W']) | (frame.Q_W.to_numpy() < -config['validation']['cooling_W'])
    cooling_prefix = np.r_[0, np.cumsum(cooling)]
    data['no_cooling_with_history'] = cooling_prefix[b+1] == cooling_prefix[a-WINDOWS_S.max()//step]
    data['active_heating'] = data.no_cooling_with_history & (data.Q_J / interval >= config['heating_floor_W'])
    for i, offset in enumerate([*config['history_offsets_s'], interval]):
        at = a + offset // step
        for name in Z:
            data[f'z{i}_{name}'] = frame[name].to_numpy()[at]
    data.to_csv(folder / 'intervals.csv.gz', index=False)
    audit = trace | dict(warmup_start_s=start-warmup, record_start_s=start, record_end_s=stop, override_inputs_disabled=int(len(activations)),
                         disabled_activation_names=names, raw_points=len(frame), interval_rows=len(data), active_heating_rows=int(data.active_heating.sum()),
                         no_cooling_history_rows=int(data.no_cooling_with_history.sum()), cooling_points=int(cooling.sum()),
                         temperature_range_K=[frame.room_K.min(),frame.room_K.max()], max_supply_tracking_error_K=float(gap),
                         elapsed_s=perf_counter()-start_clock)
    (folder/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(trace['id'], audit['raw_points'], audit['active_heating_rows'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='natural7')
    parser.add_argument('--config', type=Path, default=ROOT/'config/natural7.yaml')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--trace')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.run):
        parser.error('Invalid run id')
    run = ROOT/'runs'/args.run
    cfg=json.loads(args.config.read_text())
    if not np.array_equal(np.asarray(cfg['windows_min'])*60, WINDOWS_S):
        raise ValueError('Lag definitions must match the frozen design')
    if args.trace:
        trace = next(x for x in cfg['trajectories'] if x['id']==args.trace)
        collect(cfg,trace,run/'raw'/args.trace)
        return
    run.mkdir(parents=True,exist_ok=True)
    (run/'logs').mkdir(exist_ok=True)
    copied=run/'config.yaml'
    if copied.exists() and copied.read_bytes()!=args.config.read_bytes():
        raise ValueError('Use a new ID to change the dataset configuration')
    copied.write_bytes(args.config.read_bytes())
    intervals=sorted(((t['start_day_of_year']-1)*86400,(t['start_day_of_year']+t['days']-1)*86400) for t in cfg['trajectories'])
    if any(end>begin for (_,end),(begin,_) in zip(intervals,intervals[1:])):
        raise ValueError('Natural record blocks overlap')
    def launch(t):
        key=t['id']; folder=run/'raw'/key
        if not (folder/'audit.json').exists():
            with (run/'logs'/f'{key}.log').open('a') as out:
                subprocess.run([sys.executable,'-B','-u','-m','src.stage2.generate','--run',args.run,'--config',str(copied),'--trace',key],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        return json.loads((folder/'audit.json').read_text())
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        audits=list(pool.map(launch,cfg['trajectories']))
    pd.DataFrame(audits).to_csv(run/'trajectories.csv',index=False)
    manifest={'source':'BESTEST Air natural operation; default thermostat only','dataset':'stage2','model':'instantaneous_plus_six_lags',
              'fmu':inspect((ROOT/cfg['fmu']).resolve()),'trajectories':len(audits),'raw_points':sum(x['raw_points'] for x in audits),
              'heating_intervals':sum(x['active_heating_rows'] for x in audits),'nuisance_signals':Z}
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); print(manifest['trajectories'],manifest['heating_intervals'],flush=True)

if __name__=='__main__':
    main()
