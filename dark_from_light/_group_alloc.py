import astropy
import astropy.constants as const
import astropy.cosmology as cosmology
import astropy.units as u
import numpy as np
from astropy.units.quantity import Quantity
from jaxtyping import Float, Int
from tqdm import tqdm

from .__init__ import _logger
from ._halo_params import calculate_virial_quantities
from ._regression import (
    HybridRegressionModel,
    SingleRegressionModel,
    _estimate_group_halo_mass,
    _get_group_regression_input,
)


def _calculate_angular_separation(
    ra_central: Quantity,
    dec_central: Quantity,
    ra: Float[Quantity, " dim"],
    dec: Float[Quantity, " dim"],
    angular_diameter_distance: Quantity,
) -> Float[Quantity, " dim"]:
    """Calculates physical separation between a central galaxy and all other galaxies
    using the Vincenty formula and angular diameter distance for the central galaxy.

    Parameters
    ----------
    ra_central : Quantity
        Right Ascension of the central galaxy
    dec_central : Quantity
        Declination of the central galaxy
    ra : Float[Quantity, " dim"]
        Right Ascension of the sample to calculate distances for
    dec : Float[Quantity, " dim"]
        Declination of the sample to calculate distances for
    angular_diameter_distance : Quantity
        Angular diameter distance at the redshift of the central galaxy

    Returns
    -------
    Float[Quantity, " dim"]
        Physical separation in kpc
    """
    angular_separation = astropy.coordinates.angular_separation(
        ra_central, dec_central, ra, dec
    )

    return (angular_separation * angular_diameter_distance).to("kpc")


def _calculate_velocity_difference(
    redshift_central: float, redshift: Float[np.ndarray, " dim"]
) -> Float[np.ndarray, " dim"]:
    """Calculates the absolute radial velocity difference between a central galaxy and all other galaxies.

    Parameters
    ----------
    redshift_central : float
        Redshift of the central galaxy
    redshift : Float[np.ndarray, " dim"]
        Redshift of the other galaxies

    Returns
    -------
    Float[np.ndarray, " dim"]
        Absolute radial velocity difference in km/s
    """
    return np.abs(
        (redshift_central - redshift) / (1 + (redshift_central + redshift) / 2)
    ) * const.c.to("km/s")


def _get_galaxy_group(
    mhalo_log: float,
    mmg_data: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    distance_on_sky: Float[Quantity, " dim"],
) -> tuple[
    Int[np.ndarray, " k"],
    dict[str, Float[np.ndarray, " k"]],
    int,
    float,
    float,
    float,
    float,
]:
    mhalo_linear = 10**mhalo_log * u.Msun
    group_radius, group_velocity, group_temperature = calculate_virial_quantities(
        mhalo_linear, mmg_data["Z_SPEC"], cosmology
    )

    # Absolute radial velocity difference between galaxies and MMG
    velocity_difference = _calculate_velocity_difference(
        mmg_data["Z_SPEC"], data["Z_SPEC"]
    )

    # Define group members as those within 1R_200 and 1V_200
    [group_idx] = np.where(
        (distance_on_sky <= group_radius) & (velocity_difference <= group_velocity)
    )
    group_data = {key: value[group_idx] for key, value in data.items()}

    ## JMP: what about galaxies at the edge?
    ## JMP: shouldn't they be bound to the nearer of the two haloes?
    ## JMP: maybe this condition doesn't apply if velocity cut exists (?)

    # Define Group Inputs for RF Regressor:
    group_count_estimate = group_idx.size
    group_total_mass_estimate = np.log10(np.power(10, group_data["STELLAR_MASS"].sum()))

    return (
        group_data,
        group_count_estimate,
        group_total_mass_estimate,
        group_idx,
        group_radius,
        group_velocity,
        group_temperature,
    )


def _verbose_looper(
    mhalo_current_estimate: float,
    mmg_data: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    model: SingleRegressionModel | HybridRegressionModel,
    distance_on_sky: Float[Quantity, " dim"],
    iteration_limit: int,
    convergence_tol: float,
    include_error: bool,
    num_montecarlo: int,
    rng: np.random.Generator,
) -> tuple[float, int]:
    """Verbose looper for group regression

    Returns
    -------
    mhalo_current_estimate: float
        Converged halo mass estimate in log10(Msun)
    total_iterations: int
        Total number of iterations performed
    """

    delta_mhalo = 1
    iteration_num = 0
    _pbar = tqdm(desc="Iteration number", total=iteration_limit)

    while (delta_mhalo > convergence_tol) & (iteration_num < iteration_limit):
        # Get estimated properties of a group for a given halo mass
        group_data, group_count_estimate, group_total_mass_estimate, _ = (
            _get_galaxy_group(
                mhalo_current_estimate,
                mmg_data,
                data,
                distance_on_sky,
            )
        )

        # Get input for group halo mass regression model
        group_regression_input = _get_group_regression_input(
            mmg_data,
            group_data,
            group_count_estimate,
            group_total_mass_estimate,
            include_error,
            num_montecarlo,
            rng,
        )

        # Predict New Halo Mass from Group Parameters:
        mhalo_estimate_new, _ = _estimate_group_halo_mass(group_regression_input, model)

        delta_mhalo = np.abs(mhalo_estimate_new - mhalo_current_estimate)
        mhalo_current_estimate = mhalo_estimate_new.copy()
        iteration_num += 1
        _pbar.update(1)

    total_iterations = iteration_num + 1
    _pbar.close()

    return mhalo_current_estimate, total_iterations


def _silent_looper(
    mhalo_current_estimate: float,
    mmg_data: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    model: SingleRegressionModel | HybridRegressionModel,
    distance_on_sky: Float[Quantity, " dim"],
    iteration_limit: int,
    convergence_tol: float,
    include_error: bool,
    num_montecarlo: int,
    rng: np.random.Generator,
) -> tuple[float, int]:
    """Like _verbose_looper, but without progress bar
    This is used when the logger is not set to INFO level.
    """
    delta_mhalo = 1
    iteration_num = 0

    while (delta_mhalo > convergence_tol) & (iteration_num < iteration_limit):
        # Get estimated properties of a group for a given halo mass
        group_data, group_count_estimate, group_total_mass_estimate, _ = (
            _get_galaxy_group(
                mhalo_current_estimate,
                mmg_data,
                data,
                distance_on_sky,
            )
        )

        # Get input for group halo mass regression model
        group_regression_input = _get_group_regression_input(
            mmg_data,
            group_data,
            group_count_estimate,
            group_total_mass_estimate,
            include_error,
            num_montecarlo,
            rng,
        )

        # Predict New Halo Mass from Group Parameters:
        mhalo_estimate_new, _ = _estimate_group_halo_mass(group_regression_input, model)

        delta_mhalo = np.abs(mhalo_estimate_new - mhalo_current_estimate)
        mhalo_current_estimate = mhalo_estimate_new.copy()
        iteration_num += 1

    total_iterations = iteration_num + 1

    # get halo mass distribution from trees using the final group_regression input state
    mhalo_current_estimate, tree_predictions = _estimate_group_halo_mass(
        group_regression_input, model
    )

    return mhalo_current_estimate, total_iterations, tree_predictions


def _perform_group_regression(
    data: dict[str, np.ndarray],
    mmg_data: dict[str, np.ndarray],
    mhalo_estimate_central: float,
    model: SingleRegressionModel | HybridRegressionModel,
    include_error: bool,
    num_montecarlo: int,
    convergence_tol: float,
    iteration_limit: int,
    rng: np.random.Generator,
):
    """Performs iterative group regression to estimate halo mass

    Parameters
    ----------
    data: dict[str, np.ndarray]
        data object containing the subset of galaxies left to fit
    mmg_data: dict[str, np.ndarray]
        data object containing the most massive galaxy
    mhalo_estimate_central: float
        initial estimate of halo mass from central galaxy stellar mass
        In units of log10(Msun)
    model: SingleRegressionModel | HybridRegressionModel
        regression model to use for group mass estimation
    include_error: bool
        whether to include error on stellar mass in the group regression
    num_montecarlo: int
        number of Monte Carlo samples to generate for group regression
    convergence_tol: float
        convergence tolerance for log10(Halo Mass / Msun)
    iteration_limit: int
        maximum number of iterations to perform


    """
    # Initialize parameters for the while loop:
    mhalo_current_estimate = mhalo_estimate_central.copy()

    # Calculate physical separation from angular coordinates
    distance_on_sky = _calculate_angular_separation(
        mmg_data["RA"] * u.deg,
        mmg_data["DEC"] * u.deg,
        data["RA"] * u.deg,
        data["DEC"] * u.deg,
        mmg_data["angular_diameter_distance"],
    )

    # check logger verbosity for iteration progress printout
    if _logger.isEnabledFor(_logger.INFO):
        _logger.info(
            "Starting group regression with initial halo mass estimate: %.2f Msun",
            mhalo_current_estimate,
        )
        converged_mhalo, total_iterations, tree_predictions = _verbose_looper(
            mhalo_current_estimate=mhalo_current_estimate,
            mmg_data=mmg_data,
            data=data,
            model=model,
            distance_on_sky=distance_on_sky,
            iteration_limit=iteration_limit,
            convergence_tol=convergence_tol,
            include_error=include_error,
            num_montecarlo=num_montecarlo,
            rng=rng,
        )
    else:
        converged_mhalo, total_iterations, tree_predictions = _silent_looper(
            mhalo_current_estimate=mhalo_current_estimate,
            mmg_data=mmg_data,
            data=data,
            model=model,
            distance_on_sky=distance_on_sky,
            iteration_limit=iteration_limit,
            convergence_tol=convergence_tol,
            include_error=include_error,
            num_montecarlo=num_montecarlo,
            rng=rng,
        )

    # Get final halo virial quantities and galaxy membership
    (
        _,
        group_count,
        group_stellar_mass,
        group_idx,
        halo_radius,
        halo_velocity,
        halo_temperature,
    ) = _get_galaxy_group(
        mhalo_current_estimate=converged_mhalo,
        mmg_data=mmg_data,
        data=data,
        distance_on_sky=distance_on_sky,
    )

    return (
        group_idx,
        group_count,
        group_stellar_mass,
        converged_mhalo,
        tree_predictions,
        halo_radius,
        halo_velocity,
        halo_temperature,
        total_iterations,
    )
