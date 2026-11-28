"""Regression tests for receiver timing and empty/foreign payload handling."""
from __future__ import annotations

import socket

import numpy as np
import pytest

from ot128 import protocol as P
from ot128 import receiver
from ot128.processing import boxes_from_labels, euclidean_clusters


class FakeClock:
    def __init__(self) -> None:
        self.ns = 0

    def monotonic_ns(self) -> int:
        return self.ns

    def time_ns(self) -> int:
        return 1_700_000_000_000_000_000 + self.ns


class FakeSocket:
    def __init__(self, clock: FakeClock, events: list[bytes | None]) -> None:
        self.clock = clock
        self.events = iter(events)
        self.timeout = 0.0
        self.timeouts: list[float] = []
        self.closed = False

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout
        self.timeouts.append(timeout)

    def recvfrom_into(self, buf: bytearray) -> tuple[int, tuple[str, int]]:
        try:
            event = next(self.events)
        except StopIteration:
            event = None
        if event is None:
            self.clock.ns += round(self.timeout * 1e9)
            raise socket.timeout
        buf[:len(event)] = event
        return len(event), ("192.0.2.128", P.DEFAULT_UDP_PORT)

    def close(self) -> None:
        self.closed = True


def _install_fake_receiver(monkeypatch: pytest.MonkeyPatch, events: list[bytes | None]):
    clock = FakeClock()
    sock = FakeSocket(clock, events)
    monkeypatch.setattr(receiver, "open_socket", lambda _port: sock)
    monkeypatch.setattr(receiver.time, "monotonic_ns", clock.monotonic_ns)
    monkeypatch.setattr(receiver.time, "time_ns", clock.time_ns)
    return clock, sock


def test_receive_keeps_waiting_after_post_start_timeout(monkeypatch: pytest.MonkeyPatch):
    clock, sock = _install_fake_receiver(monkeypatch, [b"first", None, b"second"])

    stats = receiver.receive(2.5, first_packet_timeout_s=3.25)

    assert stats.packets == 2
    assert stats.non_ot128 == 2
    assert clock.ns == 2_500_000_000
    assert sock.timeouts[0] == pytest.approx(3.25)
    assert sock.timeouts[-1] == pytest.approx(0.5)
    assert all(timeout <= 1.0 for timeout in sock.timeouts[1:])
    assert sock.closed


def test_receive_honors_first_packet_timeout(monkeypatch: pytest.MonkeyPatch):
    clock, sock = _install_fake_receiver(monkeypatch, [])

    stats = receiver.receive(9.0, first_packet_timeout_s=2.25)

    assert stats.packets == 0
    assert clock.ns == 2_250_000_000
    assert sock.timeouts == [2.25]
    assert sock.closed


def _payload(model_byte: int, flags: int = 0x07) -> bytes:
    payload = bytearray(P.layout_for_flags(flags).size)
    payload[:2] = P.SOP
    payload[2] = P.PROTOCOL_MAJOR
    payload[3] = P.PROTOCOL_MINOR
    payload[4] = model_byte
    payload[6] = P.LASER_NUM
    payload[7] = P.BLOCK_NUM
    payload[11] = flags
    return bytes(payload)


def test_payload_validation_accepts_only_ot128_model_range():
    assert P.is_ot128_payload(_payload(128))
    assert P.is_ot128_payload(_payload(136))
    assert not P.is_ot128_payload(_payload(127))  # Pandar128
    assert not P.is_ot128_payload(_payload(137))  # JT128


def test_payload_model_check_keeps_other_validation_rules():
    valid = bytearray(_payload(128))
    for index, value in ((0, 0), (2, 2), (6, 127), (7, 1)):
        invalid = valid.copy()
        invalid[index] = value
        assert not P.is_ot128_payload(bytes(invalid))
    assert not P.is_ot128_payload(bytes(valid[:-1]))


def test_receiver_counts_foreign_128_channel_packet_as_non_ot128(monkeypatch: pytest.MonkeyPatch):
    _clock, _sock = _install_fake_receiver(monkeypatch, [_payload(127)])

    stats = receiver.receive(0.0)

    assert stats.packets == 1
    assert stats.non_ot128 == 1
    assert not stats.return_modes


def test_empty_clustering_and_boxes_have_coherent_empty_results():
    xyz = np.empty((0, 3), dtype=np.float64)

    labels = euclidean_clusters(xyz)

    assert labels.shape == (0,)
    assert labels.dtype == np.int64
    assert boxes_from_labels(xyz, labels) == []
