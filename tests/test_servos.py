"""PanTilt with a fake servo bus: pan + tilt, pan-only (tilt_id null), and a silent tilt servo.

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.0.0  2026-11-29  First version (pan-only heads).
"""
import sys
import types

import pytest

COMM_SUCCESS, COMM_FAIL = 0, -1


class FakeBus:
    def __init__(self, present):
        self.present = set(present)       # servo IDs that answer
        self.pos = {i: 2048 for i in present}
        self.writes = []                  # (id, address)


def install_fake_sdk(monkeypatch, bus):
    sdk = types.ModuleType("scservo_sdk")
    sdk.COMM_SUCCESS = COMM_SUCCESS

    class PortHandler:
        def __init__(self, name): self.name = name
        def openPort(self): return True
        def setBaudRate(self, baud): return True
        def closePort(self): pass

    class PacketHandler:
        def __init__(self, proto): pass
        def ping(self, port, sid): return (0, COMM_SUCCESS if sid in bus.present else COMM_FAIL, 0)
        def read2ByteTxRx(self, port, sid, addr):
            return (bus.pos.get(sid, 0), COMM_SUCCESS if sid in bus.present else COMM_FAIL, 0)
        def write1ByteTxRx(self, port, sid, addr, val): bus.writes.append((sid, addr))
        def writeTxRx(self, port, sid, addr, n, data): bus.writes.append((sid, addr))

    sdk.PortHandler, sdk.PacketHandler = PortHandler, PacketHandler
    monkeypatch.setitem(sys.modules, "scservo_sdk", sdk)


def cfg(tilt_id=2):
    return {"port": "/dev/fake", "baud": 1000000, "pan_id": 1, "tilt_id": tilt_id, "pan_dir": -1, "tilt_dir": -1,
            "speed": 1500, "acc": 40}


def test_pan_and_tilt(monkeypatch):
    from piper_head.servos import PanTilt
    bus = FakeBus({1, 2}); install_fake_sdk(monkeypatch, bus)
    pt = PanTilt(cfg())
    assert pt.ok and pt.has_tilt
    pt.move(10, 5)
    assert {sid for sid, _ in bus.writes} == {1, 2}


def test_pan_only_config(monkeypatch):
    from piper_head.servos import PanTilt
    bus = FakeBus({1}); install_fake_sdk(monkeypatch, bus)
    pt = PanTilt(cfg(tilt_id=None))
    assert pt.ok and not pt.has_tilt
    assert pt.position() == (0.0, 0.0)
    pt.move(10, 5); pt.torque(True)
    assert {sid for sid, _ in bus.writes} == {1}


def test_silent_tilt_falls_back_to_pan_only(monkeypatch, capsys):
    from piper_head.servos import PanTilt
    bus = FakeBus({1}); install_fake_sdk(monkeypatch, bus)
    pt = PanTilt(cfg(tilt_id=2))
    assert pt.ok and not pt.has_tilt
    assert "pan only" in capsys.readouterr().out
    pt.move(-20, 30)
    assert {sid for sid, _ in bus.writes} == {1}


def test_no_pan_is_not_ok(monkeypatch):
    from piper_head.servos import PanTilt
    bus = FakeBus({2}); install_fake_sdk(monkeypatch, bus)
    pt = PanTilt(cfg())
    assert not pt.ok
    assert pt.position() is None
