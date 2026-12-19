"""Read back exported matrices, spectra, summaries and profile records."""

import csv
from inspect import signature

import numpy as np
import pytest
from scipy.io import mmread

from petls_pytorch import Alpha, Complex


@pytest.fixture
def square():
    # The perimeter appears at 0.25 and the two triangles fill it at 0.5.
    return Alpha(points=[[0, 0], [1, 0], [1, 1], [0, 1]])


def test_store_L(square, tmp_path):
    square.store_L(1, 0.3, 0.3, str(tmp_path / "square"))
    # Older SciPy releases only return sparse matrices.
    options = {"spmatrix": False} if "spmatrix" in signature(mmread).parameters else {}
    saved = mmread(tmp_path / "square.mtx", **options).toarray()
    np.testing.assert_allclose(saved, square.get_L(1, 0.3, 0.3).cpu().numpy())
    np.testing.assert_allclose(np.linalg.eigvalsh(saved), [0, 2, 2, 4], atol=1e-10)


def test_store_spectra(square, tmp_path):
    spectra = square.spectra()
    square.store_spectra(spectra, str(tmp_path / "square"))
    for dim in range(3):
        lines = (tmp_path / f"square_spectra_{dim}.txt").read_text().splitlines()
        expected = [values for d, a, b, values in spectra if d == dim]
        for line, values in zip(lines, expected, strict=True):
            assert "\t" not in line
            np.testing.assert_allclose([float(x) for x in line.split()], values)


def test_store_spectra_summary(square, tmp_path):
    pairs = [(0.3, 0.3), (0.3, 0.6), (0.6, 0.6)]
    requests = [(d, a, b) for a, b in pairs for d in range(3)]
    spectra = square.spectra(request_list=requests)
    square.store_spectra_summary(iter(spectra), str(tmp_path / "square"))
    with (tmp_path / "square_spectra_summary.txt").open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        assert next(reader) == [
            "a",
            "b",
            "betti_0",
            "betti_1",
            "betti_2",
            "lambda_0",
            "lambda_1",
            "lambda_2",
        ]
        rows = [[float(value) for value in row] for row in reader]
    np.testing.assert_allclose(
        rows,
        [
            [0.3, 0.3, 1, 1, 0, 2, 2, 0],
            [0.3, 0.6, 1, 0, 0, 2, 2, 0],
            [0.6, 0.6, 1, 0, 0, 2, 2, 2],
        ],
        atol=1e-10,
    )


def test_time_to_csv(square, tmp_path):
    requests = [(0, 0.3, 0.3), (1, 0.3, 0.3), (1, 0.3, 0.6)]
    square.spectra(request_list=requests)
    path = tmp_path / "profile.csv"
    square.time_to_csv(str(path))
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [
        (int(r["dim"]), float(r["filtration_a"]), float(r["filtration_b"])) for r in rows
    ] == requests
    assert [int(r["betti"]) for r in rows] == [1, 1, 0]
    for row in rows:
        assert float(row["lambda"]) == pytest.approx(2)
        for key in ("duration_all", "duration_L", "duration_eigs"):
            assert float(row[key]) >= 0


def test_time_to_csv_vertex_only_complex(tmp_path):
    pl = Complex(boundaries=[], filtrations=[[0.0, 1.0, 2.0]])
    assert pl.spectra(0, 2.0, 2.0) == [0.0, 0.0, 0.0]
    assert len(pl.profile.durations_all) == 1
    assert len(pl.profile.durations_L) == 1
    assert len(pl.profile.durations_eigs) == 1
    filename = tmp_path / "vertex_only_profile.csv"
    pl.time_to_csv(str(filename))
    with filename.open() as stream:
        (row,) = csv.DictReader(stream)
    assert int(row["betti"]) == int(row["L_rows"]) == 3
    assert float(row["lambda"]) == 0
