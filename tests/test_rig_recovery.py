"""No live network, desktop, rig service or wake packet during tests."""
import ast
from ipaddress import IPv4Address
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import rig_lan as lan
import rig_recovery as diag


def receipt(nonce="abc"):
    return ("BEGIN-" + nonce + "\nboot_epoch=1780000000\ngui_owner=yes\n"
            "board=readable\nbusy_marker=present\npower=ac\nEND-" + nonce + "\n")


def peers(online=False):
    return {"BackendState": "Running", "Self": {"Online": True}, "Peer": {"one": {
        "Online": online, "DNSName": "training-server.private.", "HostName": "private-host",
        "LastSeen": "2026-12-12T08:10:00.1Z", "UserID": "private-user"}}}


def test_cached_offline_can_still_return_fresh_ssh_receipt(monkeypatch):
    runner = Mock(side_effect=[json.dumps(peers()), receipt()])
    monkeypatch.setattr(diag, "bounded", runner)
    monkeypatch.setattr(diag.secrets, "token_hex", lambda n: "abc")
    result = diag.status(["cli", "socket"])
    assert result["peer"] == "offline" and result["ssh"] == "verified"
    assert result["mac"]["power"] == "ac" and result["mac"]["prevent_sleep"] == "unknown"
    assert result["last_seen_utc"].endswith("Z") and "private" not in json.dumps(result)
    cmd, timeout = runner.call_args.args
    assert cmd[:4] == ["cli", "socket", "ssh", "training-server@training-server"]
    assert "BEGIN-abc" in cmd[-1] and "END-abc" in cmd[-1] and timeout <= 15


@pytest.mark.parametrize("raw", [None, "", "exit 0", receipt("stale"), receipt().split("END")[0],
                                 receipt().replace("power=ac", "power=ac\npower=battery"),
                                 receipt().replace("board=readable", "board=private"),
                                 receipt().replace("boot_epoch=1780000000\n", ""),
                                 receipt().replace("power=ac", "raw=private")])
def test_neither_online_nor_cli_success_proves_access(monkeypatch, raw):
    monkeypatch.setattr(diag, "bounded", Mock(side_effect=[json.dumps(peers(True)), raw]))
    monkeypatch.setattr(diag.secrets, "token_hex", lambda n: "abc")
    result = diag.status(["cli"])
    assert result["peer"] == "online" and result["ssh"] == "unconfirmed"
    assert "mac" not in result and "private" not in str(result)


@pytest.mark.parametrize("state", ["ambiguous", "missing", "client_down"])
def test_no_ssh_on_uncertain_target(monkeypatch, state):
    data = peers()
    if state == "ambiguous":
        data["Peer"]["two"] = dict(data["Peer"]["one"])
    elif state == "missing":
        data["Peer"]["one"]["DNSName"] = "training-server-copy.private."
    else:
        data["Self"]["Online"] = False
    stub = Mock(return_value=json.dumps(data))
    monkeypatch.setattr(diag, "bounded", stub)
    assert "ssh" not in diag.status(["cli"])
    stub.assert_called_once()


def test_timeout_cleans_up_only_the_diagnostic_process_group(monkeypatch):
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.pid = 123
    proc.communicate.side_effect = subprocess.TimeoutExpired("cli", 5)
    start, kill = Mock(return_value=proc), Mock()
    monkeypatch.setattr(diag.subprocess, "Popen", start)
    monkeypatch.setattr(diag.os, "killpg", kill)
    assert diag.bounded(["cli"], 5) is None
    assert start.call_args.kwargs["start_new_session"]
    kill.assert_called_once_with(proc.pid, diag.signal.SIGKILL)
    proc.wait.assert_called_once()


def config(base=0x0A000000):
    return dict(interface="eth0", helper_cidr=str(IPv4Address(base + 3)) + "/24",
                rig_ipv4=str(IPv4Address(base + 5)), rig_mac="02:00:00:00:00:05")


@pytest.mark.parametrize("base", [0x0A000000, 0xAC100000, 0xAC1F0000, 0xC0A80000])
def test_local_private_only(base):
    cfg = config(base)
    assert lan.parse(cfg)[2] == cfg["rig_ipv4"]


@pytest.mark.parametrize("change", [
    {"interface": "--help"}, {"interface": "dev;echo"}, {"interface": "lo"},
    {"rig_ipv4": config(0xAC100000)["rig_ipv4"]},
    {"rig_ipv4": str(IPv4Address(0x0A000003))}, {"rig_ipv4": str(IPv4Address(0x0A0000FF))},
    {"rig_ipv4": str(IPv4Address(0x0A000000))}, {"helper_cidr": config()["helper_cidr"][:-3]},
    {"rig_mac": "00:00:00:00:00:00"}, {"rig_mac": "01:11:11:11:11:11"},
    {"rig_mac": "ff:ff:ff:ff:ff:ff"}, {"rig_mac": "malformed"}, {"port": 123},
    config(0xAC200000), config(0x08000000), config(0x64000000)])
def test_refuse_bad_targets_before_any_probe(monkeypatch, change):
    stub = Mock()
    monkeypatch.setattr(lan, "execute", stub)
    with pytest.raises(ValueError):
        lan.run("wake", {**config(), **change})
    stub.assert_not_called()


@pytest.fixture
def link(monkeypatch):
    cfg = config()
    dev, src, target, mac = lan.parse(cfg)
    net = src.network
    route = f"{target} dev {dev} src {src.ip} uid 1000 \\    cache"
    state = SimpleNamespace(
        addr=f"2: {dev} inet {src} brd {net.broadcast_address} scope global {dev}",
        route=route, default=f"default via {net[1]} dev {dev}", neighbor=f"{target} FAILED",
        code=1, target=target, mac=mac, src=src, probes=[], packets=MagicMock())
    sock = MagicMock()
    sock.return_value.__enter__.return_value = state.packets
    state.packets.sendto.return_value = 102
    monkeypatch.setattr(lan.socket, "socket", sock)

    def execute(cmd):
        if cmd[0] == "ping":
            assert cmd == ["ping", "-n", "-I", dev, "-c", "1", "-W", "2", target]
            state.probes.append(target)
            return SimpleNamespace(returncode=state.code)
        assert cmd[:3] == ["ip", "-o", "-4"]
        answer = {"address": state.addr, "route": state.route if cmd[4] == "get" else state.default,
                  "neigh": state.neighbor}[cmd[3]]
        return SimpleNamespace(returncode=0, stdout=answer + "\n")

    monkeypatch.setattr(lan, "execute", execute)
    return state


def test_dry_run_then_single_target_and_fixed_packet(link):
    assert lan.run("check-config", config()) == "link_checked_target_unproven"
    assert not link.probes
    assert lan.run("lan-status", config()) == "no_reply_power_unknown"
    link.packets.sendto.assert_not_called()
    assert lan.run("wake", config()) == "sent_once_wake_unconfirmed"
    assert link.probes == [link.target] * 2
    link.packets.bind.assert_called_once_with((str(link.src.ip), 0))
    packet = b"\xff" * 6 + bytes.fromhex(link.mac.replace(":", "")) * 16
    link.packets.sendto.assert_called_once_with(packet, (str(link.src.network.broadcast_address), 9))


@pytest.mark.parametrize("code, match, message", [
    (0, True, "reply_and_matching_neighbor"), (0, False, "reply_identity_unconfirmed"),
    (1, True, "recent_matching_neighbor_no_ping_reply")])
def test_no_wake_on_reply_or_recent_neighbor(link, code, match, message):
    link.code = code
    if match:
        link.neighbor = f"{link.target} lladdr {link.mac} REACHABLE"
    assert lan.run("wake", config()) == message
    link.packets.sendto.assert_not_called()


@pytest.mark.parametrize("fault", ["via", "gateway", "device", "cidr", "multi", "mismatch", "ping"])
def test_no_packet_on_link_ambiguity_or_helper_error(link, fault):
    if fault == "via":
        link.route += " via gateway"
    if fault == "gateway":
        link.default = f"default via {link.target} dev eth0"
    if fault == "device":
        link.route = link.route.replace("eth0", "other")
    if fault == "cidr":
        link.addr = link.addr.replace("/24", "/20")
    if fault == "multi":
        link.addr += "\n" + link.addr
    if fault == "mismatch":
        link.neighbor = f"{link.target} lladdr 02:01:01:01:01:01 STALE"
    if fault == "ping":
        link.code = 2
    with pytest.raises(ValueError):
        lan.run("wake", config())
    link.packets.sendto.assert_not_called()


def test_forced_command_is_a_literal_not_a_shell(monkeypatch):
    run = Mock()
    monkeypatch.setattr(lan, "run", run)
    monkeypatch.setenv("SSH_ORIGINAL_COMMAND", "wake; echo extra")
    assert lan.main(["forced"]) == 2
    run.assert_not_called()
    monkeypatch.setenv("SSH_ORIGINAL_COMMAND", "lan-status")
    monkeypatch.setattr(lan.sys, "platform", "linux")
    monkeypatch.setattr(lan.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(lan, "read_config", config)
    assert lan.main(["forced"]) == 0
    run.assert_called_once_with("lan-status", config())


def test_refuse_untrusted_config(tmp_path, monkeypatch):
    path = tmp_path / "config"
    path.write_text(json.dumps(config()))
    path.chmod(0o640)
    monkeypatch.setattr(lan, "CONFIG", str(path))
    attrs = SimpleNamespace(st_mode=path.stat().st_mode, st_uid=0, st_size=path.stat().st_size)
    with monkeypatch.context() as m:
        m.setattr(lan.os, "fstat", lambda _: attrs)
        assert lan.read_config() == config()
        attrs.st_uid = 501
        with pytest.raises(ValueError):
            lan.read_config()
        attrs.st_uid = 0
        attrs.st_mode |= 0o004
        with pytest.raises(ValueError):
            lan.read_config()
    symlink = tmp_path / "link"
    symlink.symlink_to(path)
    monkeypatch.setattr(lan, "CONFIG", str(symlink))
    with pytest.raises(OSError):
        lan.read_config()


def test_recheck_target_after_no_reply(link, monkeypatch):
    check = Mock(side_effect=[False, False, ValueError("neighbor changed")])
    monkeypatch.setattr(lan, "check_neighbor", check)
    with pytest.raises(ValueError):
        lan.run("wake", config())
    link.packets.sendto.assert_not_called()


def test_refuse_live_commands_on_laptop_or_as_root(monkeypatch):
    run = Mock()
    monkeypatch.setattr(lan, "run", run)
    monkeypatch.setattr(lan.sys, "platform", "darwin")
    assert lan.main(["wake"]) == 1
    monkeypatch.setattr(lan.sys, "platform", "linux")
    monkeypatch.setattr(lan.os, "geteuid", lambda: 0)
    assert lan.main(["wake"]) == 1
    run.assert_not_called()


def test_standalone_helper_syntax():
    ast.parse(Path(lan.__file__).read_text(), feature_version=(3, 6))
