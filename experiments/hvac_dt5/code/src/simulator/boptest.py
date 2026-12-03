"""Read and replay the installed BESTEST Air FMI 2.0 co-simulation artifact."""
from hashlib import sha256
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyfmi import load_fmu

from src.features.thermal_input import port_temperature, thermal_input

COMMANDS = {
    "fan": ("fcu_oveFan_u", "fcu_oveFan_activate", "1"),
    "supply_K": ("fcu_oveTSup_u", "fcu_oveTSup_activate", "K"),
}
SIGNALS = {
    "room_K": ("zon_reaTRooAir_y", "K"),
    "flow_kg_s": ("fcu_reaFloSup_y", "kg/s"),
    "sup_h_J_kg": ("mod.fcu.supplyAir.h_outflow", "J/kg"),
    "sup_water_kg_kg": ("mod.fcu.supplyAir.Xi_outflow[1]", "kg/kg"),
    "ret_h_J_kg": ("mod.zon.returnAir.h_outflow", "J/kg"),
    "ret_water_kg_kg": ("mod.zon.returnAir.Xi_outflow[1]", "kg/kg"),
    "supply_setpoint_K": ("fcu_oveTSup_y", "K"),
    "fan_signal": ("fcu_oveFan_y", "1"),
    "heating_W": ("fcu_reaPHea_y", "W"),
    "cooling_W": ("fcu_reaPCoo_y", "W"),
    "fan_power_W": ("fcu_reaPFan_y", "W"),
    "occupied_fraction": ("mod.zon.occ.sch.y[1]", None),
    "lighting_W": ("zon_reaPLig_y", "W"),
    "plug_W": ("zon_reaPPlu_y", "W"),
    "outdoor_K": ("zon_weaSta_reaWeaTDryBul_y", "K"),
    "ghi_W_m2": ("zon_weaSta_reaWeaHGloHor_y", "W/m2"),
    "direct_W_m2": ("zon_weaSta_reaWeaHDirNor_y", "W/m2"),
    "diffuse_W_m2": ("zon_weaSta_reaWeaHDifHor_y", "W/m2"),
    "outdoor_RH": ("zon_weaSta_reaWeaRelHum_y", "1"),
    "outdoor_pressure_Pa": ("zon_weaSta_reaWeaPAtm_y", "Pa"),
    "wall_air_to_ext_W": ("mod.zon.roo.air.theConConExt.port_b.Q_flow", "W"),
    "wall_air_to_bound_W": ("mod.zon.roo.air.theConConBou.port_b.Q_flow", "W"),
    "wall_air_to_window_W": ("mod.zon.roo.air.theConConExtWin.port_b.Q_flow", "W"),
}
ENV = ["outdoor_K", "ghi_W_m2", "direct_W_m2", "diffuse_W_m2", "outdoor_RH",
       "outdoor_pressure_Pa", "occupied_fraction", "occupancy_people", "lighting_W", "plug_W"]
PARAMETERS = ["mod.fcu.eff", "mod.fcu.COP", "mod.zon.occ.occ_density", "mod.zon.roo.air.vol.V",
              "mod.zon.roo.air.vol.dynBal.m", "mod.zon.roo.air.vol.dynBal.mSenFac"]


def inspect(fmu):
    with ZipFile(fmu) as z:
        xml = ET.fromstring(z.read("modelDescription.xml"))
        resources = {n: sha256(z.read(n)).hexdigest() for n in (
            "resources/0/DRYCOLD.mos", "resources/weather.csv", "resources/internal_setpoints_occupancy.csv")}
    variables = {v.get("name"): (v.attrib | list(v)[0].attrib | {"type": list(v)[0].tag})
                 for v in xml.find("ModelVariables")}
    needed = {}
    for key, (name, unit) in SIGNALS.items():
        meta = variables[name]
        if meta.get("unit") != unit or meta["type"] != "Real":
            raise ValueError(f"Unexpected FMI signal metadata: {key}, {meta}")
        needed[key] = meta
    for key, (value, activate, unit) in COMMANDS.items():
        for name, kind in [(value, "Real"), (activate, "Boolean")]:
            meta = variables[name]
            if meta.get("causality") != "input" or meta["type"] != kind or (kind == "Real" and meta.get("unit") != unit):
                raise ValueError(f"Unexpected FMI command metadata: {name}, {meta}")
            needed[name] = meta
    boolean_inputs = [n for n, var in variables.items() if var.get("causality") == "input" and var["type"] == "Boolean"]
    return {"fmu_sha256": sha256(fmu.read_bytes()).hexdigest(), "fmi": xml.attrib, "boolean_inputs": boolean_inputs,
            "capabilities": xml.find("CoSimulation").attrib, "signals": needed, "resource_sha256": resources}


def command_values(dose, metadata):
    values = {"fan": float(dose["fan"]), "supply_K": float(dose["supply_C"]) + 273.15}
    for key, value in values.items():
        meta = metadata["signals"][COMMANDS[key][0]]
        if not float(meta["min"]) <= value <= float(meta["max"]):
            raise ValueError(f"{key} command {value} outside actual FMI limit")
    return values


def zone_air_properties(model):
    return {name: float(model.get(name)[0]) for name in PARAMETERS}


def override(model, command):
    for key, (value, activate, _) in COMMANDS.items():
        if command is not None:
            model.set(value, command[key])
        model.set(activate, command is not None)


def advance(model, t, dt):
    status = model.do_step(current_t=float(t), step_size=float(dt), new_step=True)
    if status != 0:
        raise RuntimeError(f"FMI do_step status {status} at {t}s, step {dt}s")


def prepare(model, t_start, cfg):
    model.setup_experiment(start_time=float(t_start), tolerance=cfg["tolerance"])
    override(model, None)
    model.initialize()


def simulate(fmu, env, step, cfg, commands, pulse, log):
    """Each arm loads its own FMU and replays identical default-control history."""
    elapsed = perf_counter()
    model = load_fmu(str(fmu), log_file_name=str(log), log_level=3)
    t0 = (env["day_of_year"] - 1) * 86400 + env["t0_hour"] * 3600
    first = t0 - cfg["pre_t0_min"] * 60
    last = t0 + cfg["post_t0_min"] * 60
    warmup = cfg["warmup_days"] * 86400
    try:
        prepare(model, first - warmup, cfg)
        for t in range(first - warmup, first, cfg["warmup_step_s"]):
            advance(model, t, cfg["warmup_step_s"])
        names = list(model.get_states_list())
        ref = np.array([model.get_variable_valueref(n) for n in names], dtype=np.uint32)
        signal_ref = np.array([model.get_variable_valueref(n) for n, _ in SIGNALS.values()], dtype=np.uint32)
        params = zone_air_properties(model)
        state_rows = []
        rows = []
        for t in range(first, last + 1, step):
            rel = t - t0
            # Sample the pre-switch state before setting controls and the post-switch algebraic outputs after.
            sample = model.get_real(signal_ref)
            state_rows.append(model.get_real(ref))
            rows.append([t, rel, "left", *sample])
            if t == last:
                break
            if pulse is not None:
                if rel == pulse[0]:
                    override(model, commands)
                if rel == pulse[1]:
                    override(model, None)
                if rel in pulse:
                    sample = model.get_real(signal_ref)
            rows.append([t, rel, "right", *sample])
            advance(model, t, step)
        model.terminate()
    finally:
        model.free_instance()
    frame = pd.DataFrame(rows, columns=["time_s", "relative_s", "side", *SIGNALS])
    frame["override"] = False
    if pulse is not None:
        time = frame.relative_s
        frame["override"] = ((time > pulse[0]) & (time < pulse[1])) | ((time == pulse[0]) & frame.side.eq("right")) | ((time == pulse[1]) & frame.side.eq("left"))
    frame["occupancy_people"] = frame.occupied_fraction * 48.0 * params["mod.zon.occ.occ_density"]
    for key in ("sup", "ret"):
        frame[f"{key}_K"] = port_temperature(frame[f"{key}_h_J_kg"], frame[f"{key}_water_kg_kg"], cfg["medium"])
    frame["Q_W"] = thermal_input(frame.flow_kg_s, frame.sup_K, frame.room_K, cfg["cp_J_kgK"])
    frame["wall_air_loss_W"] = frame.wall_air_to_ext_W + frame.wall_air_to_bound_W + frame.wall_air_to_window_W
    hbalance = frame.flow_kg_s * (frame.sup_h_J_kg - frame.ret_h_J_kg)
    coil = params["mod.fcu.eff"] * frame.heating_W - params["mod.fcu.COP"] * frame.cooling_W
    audit = {
        "elapsed_s": perf_counter() - elapsed, "record_start_s": first, "t0_s": t0, "record_end_s": last,
        "warmup_start_s": first - warmup, "state_count": len(names), "fmuprobe": params,
        "max_supply_vs_setpoint_K": abs(frame.sup_K - frame.supply_setpoint_K).max(),
        "max_return_vs_room_K": abs(frame.ret_K - frame.room_K).max(),
        "max_port_vs_coil_W": abs(hbalance - coil).max(),
        "max_cooling_W": frame.cooling_W.max(), "min_Q_W": frame.Q_W.min(),
        "peak_Q_W": frame.Q_W.max(), "peak_heating_W": frame.heating_W.max(),
        "min_flow_kg_s": frame.flow_kg_s.min(), "max_flow_kg_s": frame.flow_kg_s.max(),
    }
    if commands is not None:
        active = frame[frame.override]
        audit["max_active_command_error"] = float(max(abs(active.fan_signal - commands["fan"]).max(),
                                                     abs(active.supply_setpoint_K - commands["supply_K"]).max()))
        audit["min_active_Q_W"] = active.Q_W.min()
        audit["mean_active_Q_W"] = active.Q_W.mean()
        audit["max_active_Q_W"] = active.Q_W.max()
    return frame, pd.DataFrame(state_rows, columns=names).assign(time_s=frame.loc[frame.side.eq("left"), "time_s"].to_numpy()), audit
