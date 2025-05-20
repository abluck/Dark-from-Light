import pathlib

import astropy.constants as c
import astropy.units as u
import numpy as np
from dark_from_light import (
    get_cosmology,
    get_virial_radius,
    get_virial_temperature,
    get_virial_velocity,
)


def asa_virial_quantities(log_mhalo, redshift, h0=70, omegam0=0.3):
    """Implementation of the virial qunatity calculations as per Asa's
    original implementation.
    """
    bigG = 6.6743e-11  # log Nm^2/Kg^2
    mass_of_sun = 1.99e30  # kg
    mu_g = 0.6  # unitless
    mp = 1.673e-27  # kg
    KB = 1.380649e-23  # J/K

    omegal0 = 1 - omegam0

    H_z = h0 * np.sqrt(omegam0 * (1 + redshift) ** 3 + omegal0)  # km/s/Mpc

    # Convert Hubble parameter to s^(-1)
    H_z = H_z / 3.086e19  # s^(-1)

    # Convert mass to kg
    my_Hz = np.log10(H_z)  # log(s^-1)
    Mh_kg = log_mhalo + np.log10(mass_of_sun)  # log(Kg)

    # cursed radius in log space calculation
    R_group_m = (1 / 3) * (np.log10(bigG) + Mh_kg - np.log10(100) - 2 * my_Hz)  # log(m)
    # unit conversion to kpc
    R_group = 10 ** (R_group_m - 19 - np.log10(3.086))  # kpc

    V_vir = 10 ** (0.5 * (np.log10(bigG) + Mh_kg - R_group_m)) / 1000  # km/s

    T_vir = (
        np.log10(mu_g)
        + np.log10(mp)
        + 2 * np.log10(V_vir * 1000)
        - np.log10(2)
        - np.log10(KB)
    )  # log(K)

    return R_group, V_vir, T_vir


def test_virial_calculations(h0=70, omegam0=0.3):
    # test_masses = np.arange(10, 15, 0.1)
    # test_redshift = np.linspace(0, 2, test_masses.size)
    test_masses = np.array([12.0])
    test_redshift = np.array([0.0])

    # Get the virial quantities from Asa's implementation
    R_group_asa, V_vir_asa, T_vir_asa = asa_virial_quantities(
        test_masses, test_redshift
    )

    # Get the virial quantities from the dark_from_light implementation
    cosmo = get_cosmology(h0, omegam0)
    test_masses_lin = 10**test_masses * u.Msun

    assert (np.log10(test_masses_lin.value) == test_masses).all(), (
        "Log10 test not passed"
    )

    R_group_dfl = get_virial_radius(test_masses_lin, test_redshift, cosmo)
    V_vir_dfl = get_virial_velocity(test_masses_lin, R_group_dfl)
    T_vir_dfl = get_virial_temperature(V_vir_dfl)

    assert np.allclose(R_group_asa, R_group_dfl.to(u.kpc).value, rtol=1e-3), (
        f"Virial radius calculation is incorrect\n"
        f"Asa: {R_group_asa}\n"
        f"DfL: {R_group_dfl.to(u.kpc).value}\n"
        f"Ratio: {R_group_asa / R_group_dfl.to(u.kpc).value}"
    )

    assert np.allclose(V_vir_asa, V_vir_dfl.to(u.km / u.s).value, rtol=1e-3), (
        "Virial velocity calculation is incorrect"
    )

    assert np.allclose(T_vir_asa, np.log10(T_vir_dfl.to(u.K).value), rtol=1e-3), (
        "Virial temperature calculation is incorrect"
    )

    print("All virial quantity tests passed!")
