import pathlib

import pytest

from DfL_ML import run_DfL_ML

_here = pathlib.Path(__file__).resolve().parent


# @pytest.mark.parametrize("arg1", (False, True))
# @pytest.mark.parametrize("arg2", (0, 1, 5))
# def test_foo(arg1: bool, arg2: int):


@pytest.mark.parametrize("model", ("HYBRID", "EAGLE", "TNG"))
@pytest.mark.parametrize("err_type", (None, "Point", "PDF"))
def test_all(model: str, err_type: str, tmp_path: pathlib.Path):
    output_file = tmp_path / "test_output"
    output_file_str = str(output_file)

    benchmark_file = _here / f"test_out_{model}_{err_type}.fits"
    input_file_str = str(_here / f"test_in_{err_type}.fits")

    run_DfL_ML(
        input_file_str,
        output_file_str,
        seed=42,
        model=model,
        err_type=err_type,
        verbose=False,
    )

    assert output_file.read_bytes() == benchmark_file.read_bytes()
