"""Leitura de pacotes do LiDAR gravados em rosbag2 (sqlite3/mcap) sem precisar do ROS.

Tipos suportados (registrados a partir das definições .msg):
  - pandar_msgs/msg/PandarScan          (Nebula antigo; usado nos dados de teste do OT128)
  - nebula_msgs/msg/NebulaPackets       (Nebula atual)
  - hesai_ros_driver/msg/UdpFrame       (HesaiLidar_ROS_2.0)

Bags antigos com `storage_identifier: ""` no metadata.yaml são lidos direto do sqlite3.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterator

from rosbags.rosbag2 import Reader
from rosbags.rosbag2.errors import ReaderError
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

_MSG_DEFS = {
    "pandar_msgs/msg/PandarPacket": "builtin_interfaces/Time stamp\nuint8[1500] data\nuint32 size\n",
    "pandar_msgs/msg/PandarScan": "std_msgs/Header header\npandar_msgs/PandarPacket[] packets\n",
    "nebula_msgs/msg/NebulaPacket": "builtin_interfaces/Time stamp\nuint8[] data\n",
    "nebula_msgs/msg/NebulaPackets": "std_msgs/Header header\nnebula_msgs/NebulaPacket[] packets\n",
    "hesai_ros_driver/msg/UdpPacket": "builtin_interfaces/Time stamp\nuint8[] data\nuint32 size\n",
    "hesai_ros_driver/msg/UdpFrame": "std_msgs/Header header\nhesai_ros_driver/UdpPacket[] packets\n",
}
PACKET_TYPES = {"pandar_msgs/msg/PandarScan", "nebula_msgs/msg/NebulaPackets", "hesai_ros_driver/msg/UdpFrame"}


def _typestore():
    ts = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for name, text in _MSG_DEFS.items():
        types.update(get_types_from_msg(text, name))
    ts.register(types)
    return ts


def _iter_raw(bag_dir: Path, topic: str | None):
    """Itera (msgtype, t_bag_ns, cdr_bytes); usa rosbags e cai para sqlite3 puro se preciso."""
    try:
        with Reader(bag_dir) as reader:
            conns = [c for c in reader.connections
                     if c.msgtype in PACKET_TYPES and (topic is None or c.topic == topic)]
            if not conns:
                found = sorted({(c.topic, c.msgtype) for c in reader.connections})
                raise ValueError(f"nenhum tópico de pacotes em {bag_dir}: {found}")
            for conn, t_bag, raw in reader.messages(connections=conns):
                yield conn.msgtype, t_bag, raw
        return
    except ReaderError:
        pass
    dbs = sorted(bag_dir.glob("*.db3")) if bag_dir.is_dir() else [bag_dir]
    for db in dbs:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            topics = {tid: (name, mtype) for tid, name, mtype in con.execute("SELECT id, name, type FROM topics")}
            wanted = {tid: mtype for tid, (name, mtype) in topics.items()
                      if mtype in PACKET_TYPES and (topic is None or name == topic)}
            if not wanted:
                raise ValueError(f"nenhum tópico de pacotes em {db}: {sorted(topics.values())}")
            q = f"SELECT topic_id, timestamp, data FROM messages WHERE topic_id IN ({','.join('?' * len(wanted))}) ORDER BY timestamp"
            for tid, t_bag, data in con.execute(q, list(wanted)):
                yield wanted[tid], t_bag, data
        finally:
            con.close()


def iter_packets(bag_dir: str | Path, topic: str | None = None) -> Iterator[tuple[int, int, bytes]]:
    """Itera (timestamp_ns_da_mensagem_no_bag, timestamp_ns_do_pacote, payload) em ordem."""
    ts = _typestore()
    for msgtype, t_bag, raw in _iter_raw(Path(bag_dir), topic):
        msg = ts.deserialize_cdr(raw, msgtype)
        for pkt in msg.packets:
            stamp = pkt.stamp.sec * 1_000_000_000 + pkt.stamp.nanosec
            size = int(getattr(pkt, "size", 0)) or len(pkt.data)
            yield t_bag, stamp, bytes(pkt.data[:size])


def bag_summary(bag_dir: str | Path) -> dict:
    counts: dict[int, int] = {}
    for _msgtype, t_bag, _raw in _iter_raw(Path(bag_dir), None):
        counts[t_bag] = counts.get(t_bag, 0) + 1
    stamps = sorted(counts)
    return {"messages": len(stamps), "first_ns": stamps[0] if stamps else None,
            "duration_s": (stamps[-1] - stamps[0]) / 1e9 if stamps else 0.0}
