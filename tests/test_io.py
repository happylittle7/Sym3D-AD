import numpy as np
import pytest
from sym3dad.io import read_pcd


@pytest.mark.parametrize("mode", ["ascii", "binary"])
def test_pcd_with_extra_fields_and_distinct_axis_order(tmp_path, mode):
    f = tmp_path / "test.pcd"
    header = ("VERSION .7\nFIELDS intensity z x y\nSIZE 4 4 4 4\nTYPE F F F F\n"
              "COUNT 1 1 1 1\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA " + mode + "\n").encode()
    data = np.array([[9, 3, 1, 2], [8, 6, 4, 5], [7, 9, 7, 8]], dtype="<f4")
    if mode == "binary":
        f.write_bytes(header + data.tobytes())
    else:
        with f.open("wb") as stream:
            stream.write(header)
            np.savetxt(stream, data)
    np.testing.assert_array_equal(read_pcd(f), np.arange(1, 10).reshape(3, 3))
