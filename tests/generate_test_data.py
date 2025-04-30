import warnings

import numpy as np
from astropy.io import fits

from DfL_ML import run_DfL_ML


def generate_test_input(size: int = 100, seed: int = 42):
    # Subsample EAGLE data for random 100 galaxies
    # at z=1.5
    print(f"Generating test input with size {size} and seed {seed}")
    rng = np.random.default_rng(seed)

    # Separately for point and PDF
    for suff in ["POINT", "PDF"]:
        # Read in the data
        with fits.open(f"DATA/halo_EAGLE_zall_obslike_{suff}.fits") as hdu:
            idx = rng.choice(
                np.where((hdu[1].data["Z_SPEC"] > 1.4) & (hdu[1].data["Z_SPEC"] < 1.6))[
                    0
                ],
                size=size,
                replace=False,
            )

            test_hdu = fits.BinTableHDU.from_columns(
                fits.ColDefs(
                    [
                        fits.Column(
                            name=col.name, format=col.format, array=col.array[idx]
                        )
                        for col in hdu[1].columns
                    ]
                )
            )

            assert test_hdu.data["Z_SPEC"].shape == (size,), (
                "Generated input data is not the right size"
            )

            test_hdu.writeto(f"tests/test_in_{suff}.fits", overwrite=True)
            print(f"tests/test_in_{suff}.fits written")


def generate_test_output(seed: int = 42):
    # Generate test output for different combinations
    # of dfl_ML parameters

    print(f"Generating test output with seed {seed}")

    for model in ["HYBRID", "EAGLE", "TNG"]:
        for err_type in [None, "Point", "PDF"]:
            outname = f"tests/test_out_{model}_{err_type}.fits"

            if err_type == "PDF":
                with warnings.catch_warnings(record=True) as captured:
                    run_DfL_ML(
                        "tests/test_in_PDF.fits",
                        outname,
                        seed=seed,
                        model=model,
                        err_type=err_type,
                        verbose=False,
                    )
                    print(f"Warnings: {len(captured)} ", [c.message for c in captured])
            else:
                with warnings.catch_warnings(record=True) as captured:
                    run_DfL_ML(
                        "tests/test_in_POINT.fits",
                        outname,
                        seed=seed,
                        model=model,
                        err_type=err_type,
                        verbose=False,
                    )
                    print(f"Warnings: {len(captured)} ", [c.message for c in captured])

            print(f"{outname} written")

    print("All test outputs generated")


if __name__ == "__main__":
    # Generate test input
    generate_test_input(size=100, seed=42)

    # Generate test output
    generate_test_output(seed=42)
