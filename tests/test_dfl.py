import pathlib


from DfL_ML import run_DfL_ML

_here = pathlib.Path(__file__).resolve().parent


def test_all(tmp_path: pathlib.Path):
    output_file = tmp_path / "test_output"
    output_file_str = str(output_file)
    run_DfL_ML("./tests/testdata.fits", output_file_str, seed=43)

    assert output_file.read_bytes() == (_here / "test_out.fits").read_bytes()
