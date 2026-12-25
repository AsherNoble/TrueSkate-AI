"""Manual Linux-side LAN check and single Mac wake. Standalone Python 3.6+.

No listener, task scheduler, sudo, credentials or arbitrary destination. Configure
one DHCP reservation on the home network as described in docs/RIG_RECOVERY.md.
"""

import ipaddress
import json
import os
import re
import socket
import stat
import subprocess
import sys


CONFIG = "/etc/trueskate/rig-lan.json"
# High bits of the three private IPv4 ranges (RFC 1918).
PRIVATE = ((10, 8), (0xAC1, 12), (0xC0A8, 16))


def require(condition):
    if not condition:
        raise ValueError("unsafe configuration or ambiguous link")


def read_config():
    # The dedicated helper account may read but must not be able to retarget it.
    fd = os.open(CONFIG, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and
                stat.S_IMODE(info.st_mode) == 0o640 and info.st_size <= 1024)
        return json.load(stream)


def parse(config):
    require(set(config) == {"interface", "helper_cidr", "rig_ipv4", "rig_mac"})
    dev = config["interface"]
    require(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]{0,14}", dev) and dev != "lo")
    source = ipaddress.IPv4Interface(config["helper_cidr"])
    target = ipaddress.IPv4Address(config["rig_ipv4"])
    net = source.network
    require(str(source) == config["helper_cidr"] and str(target) == config["rig_ipv4"])
    require(16 <= net.prefixlen <= 30 and any(
        int(net.network_address) >> (32 - bits) == prefix for prefix, bits in PRIVATE))
    require(target in net and target != source.ip)
    require(all(address not in (net.network_address, net.broadcast_address)
                for address in (source.ip, target)))
    mac = config["rig_mac"]
    require(re.fullmatch(r"([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", mac))
    raw = bytes.fromhex(mac.replace(":", ""))
    require(not raw[0] & 1 and any(raw))
    return dev, source, str(target), mac.lower()


def execute(command):
    return subprocess.run(command, timeout=5, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, universal_newlines=True,
                          env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"})


def ip(*args):
    result = execute(["ip", "-o", "-4"] + list(args))
    require(result.returncode == 0)
    return [line.split() for line in result.stdout.splitlines() if line.strip()]


def field(row, key):
    require(row.count(key) == 1 and row[-1] != key)
    return row[row.index(key) + 1]


def check_link(dev, source, target):
    addresses = ip("address", "show", "dev", dev, "up", "scope", "global")
    require(len(addresses) == 1 and field(addresses[0], "inet") == str(source))
    require(field(addresses[0], "brd") == str(source.network.broadcast_address))
    routes = ip("route", "get", target)
    require(len(routes) == 1 and routes[0][0] == target and "via" not in routes[0])
    require(field(routes[0], "dev") == dev and field(routes[0], "src") == str(source.ip))
    defaults = ip("route", "show", "default")
    require(any("dev" in row and field(row, "dev") == dev for row in defaults))
    require(all(target not in row for row in defaults))


def check_neighbor(dev, target, mac):
    rows = ip("neigh", "show", "to", target, "dev", dev)
    require(len(rows) <= 1)
    if not rows:
        return False
    row, = rows
    require(row[0] == target)
    if "lladdr" not in row:
        require(row[-1] in ("INCOMPLETE", "FAILED"))
        return False
    require(field(row, "lladdr").lower() == mac)
    return row[-1] == "REACHABLE"


def send_wake(source, mac):
    packet = b"\xff" * 6 + bytes.fromhex(mac.replace(":", "")) * 16
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(2)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_DONTROUTE, 1)
        sock.bind((str(source.ip), 0))
        require(sock.sendto(packet, (str(source.network.broadcast_address), 9)) == len(packet))


def run(action, config):
    require(action in ("check-config", "lan-status", "wake"))
    dev, source, target, mac = parse(config)
    check_link(dev, source, target)
    check_neighbor(dev, target, mac)
    if action == "check-config":
        return "link_checked_target_unproven"
    result = execute(["ping", "-n", "-I", dev, "-c", "1", "-W", "2", target])
    require(result.returncode in (0, 1))
    reachable = check_neighbor(dev, target, mac)
    if result.returncode == 0:
        return "reply_and_matching_neighbor" if reachable else "reply_identity_unconfirmed"
    if reachable:
        return "recent_matching_neighbor_no_ping_reply"
    if action == "lan-status":
        return "no_reply_power_unknown"
    check_link(dev, source, target)
    if check_neighbor(dev, target, mac):
        return "recent_matching_neighbor_no_ping_reply"
    send_wake(source, mac)
    return "sent_once_wake_unconfirmed"


def main(args):
    if args == ["forced"]:
        args = [os.environ.get("SSH_ORIGINAL_COMMAND", "")]
    if len(args) != 1 or args[0] not in ("check-config", "lan-status", "wake"):
        print("Expected check-config, lan-status or wake")
        return 2
    try:
        require(sys.platform == "linux" and os.geteuid() != 0)
        print(run(args[0], read_config()))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        print("Refused. Check the local configuration, link, reservation and neighbor identity.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
