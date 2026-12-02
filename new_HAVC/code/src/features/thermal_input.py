"""Sensible air-side heat input. The port temperature never uses a command field."""
import numpy as np


def port_temperature(enthalpy, water_fraction, medium):
    """Invert Buildings.Media.Air.temperature_phX on the FMU port stream."""
    h = np.asarray(enthalpy, dtype=float)
    x = np.asarray(water_fraction, dtype=float)
    if not np.isfinite(h).all() or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Invalid air port thermodynamic data")
    cp = (1 - x) * medium["cp_air_J_kgK"] + x * medium["cp_steam_J_kgK"]
    return medium["T_ref_K"] + (h - x * medium["h_fg_J_kg"]) / cp


def thermal_input(flow_kg_s, supply_K, room_K, cp_J_kgK):
    return np.asarray(flow_kg_s) * cp_J_kgK * (np.asarray(supply_K) - np.asarray(room_K))
