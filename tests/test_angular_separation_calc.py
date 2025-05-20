import astropy.units as u
import numpy as np
from dark_from_light import calculate_angular_separation, get_cosmology


def asa_haversine_formula(ra1, dec1, ra2, dec2, angular_diameter_distance):
    ang_sep = 2 * np.arcsin(
        np.sqrt(
            (np.sin(np.deg2rad((dec1 - dec2) / 2))) ** 2
            + np.cos(np.deg2rad(dec1))
            * np.cos(np.deg2rad(dec2))
            * (np.sin(np.deg2rad((ra1 - ra2) / 2))) ** 2
        )
    )
    return np.rad2deg(ang_sep) * angular_diameter_distance


def test_angular_separation_calculations():
    cosmo = get_cosmology(h0=70, om0=0.3)
    ra1 = 30 * u.deg
    dec1 = 60 * u.deg

    ra2 = np.linspace(0, 60, 10) * u.deg
    dec2 = np.linspace(20, 80, 10) * u.deg

    da_dfl = cosmo.angular_diameter_distance(0.1).to("Mpc") / u.rad
    sep_dfl = calculate_angular_separation(ra1, dec1, ra2, dec2, da_dfl)
    sep_asa = asa_haversine_formula(
        ra1.value, dec1.value, ra2.value, dec2.value, da_dfl.to("kpc/deg").value
    )

    assert np.allclose(sep_dfl.to("kpc").value, sep_asa, rtol=1e-3), (
        "Angular separation calculations do not match"
    )
