"""Independent BTKF encoder for synthetic count and Gaussian fits. Python standard library."""
from pathlib import Path
from struct import pack


def text(s):
    raw = s.encode()
    return pack("<B", len(raw)) + raw


def law(shape, rate):
    return text("count:shape-rate") + pack("<dd", shape, rate)


events, exposure = 8, 4.0
record = b"".join([
    b"BTKF\x01", text("pulse"), text("hour"), pack("<I", 0),
    law(2 + events, 3 + exposure), b"\x01",
    text("prior-A"), law(2, 3),
    pack("<I", 1), text("constant intensity in window A"),
    pack("<I", 1), text("window-A"), pack("<d", 1.0),
    text("events"), pack("<Qd", events, exposure),
])
Path(__file__).with_name("pulse.btkf").write_bytes(record)


def gaussian(mean, diagonal):
    return text("gaussian:covariance") + pack(
        "<6d", *mean, diagonal[0], 0, 0, diagonal[1]
    )


# Identity prior, y = 4 beta_i + e, Var(e) = 9. Each independent fit
# changes just one coordinate. The innovation standard deviation is 5.
for i, name in enumerate(["a", "b"]):
    y = 5 if i == 0 else -5
    mean, variance, x = [0, 0], [1, 1], [0, 0]
    x[i] = 4
    mean[i] = 4 * y / 25
    variance[i] = 9 / 25
    record = b"".join([
        b"BTKF\x01", text("response"), text("unit"), pack("<I", 2),
        text("x"), text("y"), gaussian(mean, variance), b"\x01",
        text("identity"), gaussian([0, 0], [1, 1]),
        pack("<I", 1), text("fixed design and independent noise"),
        pack("<I", 1), text("run-" + name), pack("<d", 1),
        text("linear:variance"), pack("<4d", *x, y, 9),
    ])
    Path(__file__).with_name("linear-" + name + ".btkf").write_bytes(record)
