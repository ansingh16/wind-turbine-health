"""Blank or repair sensor readings that are physically impossible."""

import numpy as np


def clean_sensors(scada, max_temp=150.0, max_rotor_rpm=20.0, pitch_wrap=180.0):
    """Return a copy with temperatures above max_temp and rotor speeds above max_rotor_rpm set to
    NaN, and pitch angles above pitch_wrap unwrapped by subtracting 360 degrees."""
    scada = scada.copy()
    temps = [c for c in scada if c.endswith("_temp")]
    scada[temps] = scada[temps].mask(scada[temps] > max_temp)
    scada.loc[scada["rotor_rpm"] > max_rotor_rpm, "rotor_rpm"] = np.nan
    scada.loc[scada["pitch"] > pitch_wrap, "pitch"] -= 360
    return scada
