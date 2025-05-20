import astropy.units as u
import numpy as np
from dark_from_light import calculate_velocity_difference


def asa_velocity_difference(z1, z2):
    speed_of_light = 2.998e5  # km/s

    vel_diff = np.abs(speed_of_light * (z1 - z2) / (1 + (z1 + z2) / 2))  # |km/s|

    return vel_diff


def test_velocity_difference_calculation():
    z1 = 0.1
    z2 = np.linspace(0.9, 1.1, 10)

    vel_diff_asa = asa_velocity_difference(z1, z2)
    vel_diff_dfl = calculate_velocity_difference(z1, z2)

    assert np.allclose(vel_diff_dfl.value, vel_diff_asa, rtol=1e-3), (
        "Angular separation calculations do not match"
    )
