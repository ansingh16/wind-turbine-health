import numpy as np
import pandas as pd

from turbine_health.cleaning import clean_sensors


def test_clean_sensors():
    raw = pd.DataFrame({
        "gear_oil_temp": [60.0, 151.0, 150.0],
        "ambient_temp": [10.0, 3000.0, 5.0],
        "rotor_rpm": [14.0, 25.0, 20.0],
        "pitch": [2.0, 358.0, 180.0],
        "power": [500.0, 9999.0, 0.0],
    })
    out = clean_sensors(raw)
    assert out["gear_oil_temp"].tolist()[0] == 60.0 and np.isnan(out["gear_oil_temp"][1])
    assert out["gear_oil_temp"][2] == 150.0
    assert np.isnan(out["ambient_temp"][1])
    assert np.isnan(out["rotor_rpm"][1]) and out["rotor_rpm"][2] == 20.0
    assert out["pitch"].tolist() == [2.0, -2.0, 180.0]
    assert out["power"][1] == 9999.0  # only temperatures, rotor speed and pitch are touched
    assert raw["pitch"][1] == 358.0  # input left unchanged
