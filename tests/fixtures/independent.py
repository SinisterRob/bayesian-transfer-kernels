"""Independent BTKF encoder for one synthetic count fit. Python standard library."""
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
