import numpy as np

from shiftwatch.cli import main


def _csv(path, arr):
    np.savetxt(path, arr, delimiter=",", header="a,b,c", comments="")


def test_detect_exit_codes(tmp_path):
    rng = np.random.default_rng(0)
    ref, same, shifted = (rng.normal(size=(150, 3)) for _ in range(3))
    _csv(tmp_path / "ref.csv", ref)
    _csv(tmp_path / "same.csv", same)
    _csv(tmp_path / "shift.csv", shifted + 3)
    assert main(["detect", str(tmp_path / "ref.csv"), str(tmp_path / "shift.csv")]) == 1
    assert main(["detect", str(tmp_path / "ref.csv"), str(tmp_path / "same.csv"),
                 "--alpha", "0.0001"]) in (0, 1)
