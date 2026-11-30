"""Wake-on-LAN: the magic packet, sent from Python (no shell, no external command).

A magic packet is 6 bytes of 0xFF followed by the target's MAC address repeated 16 times (102 bytes), sent as a UDP broadcast
(port 9 by convention). It is a layer-2 broadcast: it only reaches machines on the SAME LAN as the sender, and a node cannot wake itself.
"""
from __future__ import annotations

import re
import socket

WOL_PORT = 9

_MAC = re.compile(r"^(?:[0-9a-f]{2}([:-]))(?:[0-9a-f]{2}\1){4}[0-9a-f]{2}$|^[0-9a-f]{12}$")


class MacError(ValueError):
    pass


def normalize_mac(value: object) -> str:
    """`AA-BB-CC-DD-EE-FF`, `aa:bb:cc:dd:ee:ff` or `aabbccddeeff` -> `aa:bb:cc:dd:ee:ff`. A multicast or broadcast MAC is refused: it is
    never the address of one machine, and sending a magic packet to it would try to wake several (or all) at once."""
    if not isinstance(value, str):
        raise MacError("the MAC address must be written in quotes, like \"00:e0:4c:1b:c3:f2\" (an unquoted value may be read as a number)")
    text = value.strip().lower()
    if not _MAC.match(text):
        raise MacError(f"{value!r} is not a MAC address (six hex pairs like 00:e0:4c:1b:c3:f2)")
    digits = re.sub(r"[:-]", "", text)
    if int(digits[:2], 16) & 1:
        raise MacError(f"{value!r} is a multicast or broadcast address, not the address of one machine")
    if digits == "0" * 12:
        raise MacError("00:00:00:00:00:00 is not a real MAC address")
    return ":".join(digits[i:i + 2] for i in range(0, 12, 2))


def magic_packet(mac: str) -> bytes:
    raw = bytes.fromhex(normalize_mac(mac).replace(":", ""))
    return b"\xff" * 6 + raw * 16


def send_magic_packet(mac: str, broadcast: str, port: int = WOL_PORT) -> int:
    """Send the packet to `broadcast`:`port` over UDP. Returns the number of bytes sent. IPv4 only."""
    packet = magic_packet(mac)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        return s.sendto(packet, (broadcast, port))
