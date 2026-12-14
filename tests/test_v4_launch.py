"""Exercise the exact delivery bootstrap against a temporary local home."""

import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
from v4_launch import BOOT, packet, acknowledge


def fixture(root):
    main = "scripts/ops/v4_runner.py"
    (root / "release/scripts/ops").mkdir(parents=True)
    (root / "inputs").mkdir()
    digest = rt.write(
        root / "release" / main,
        b"import sys\nassert sys.flags.isolated\nprint(sys.argv[-1])\n",
    )
    row = rt.write(root / "inputs/test.json", {})
    identity = rt.write(root / "release.tar.gz", b"test")
    spec = dict(
        files={main: digest}, indexes={"test.json": row}, archive_sha256=identity
    )
    key = rt.write(root / "campaign.json", spec)
    return spec, key


def test_bootstrap_transfers_pinned_files_and_refuses_overwrite(tmp_path):
    root = tmp_path.resolve()
    spec, key = fixture(root)
    rt.write(root / "watch.json", b"no-secret-transfer")
    data = packet(root, spec, key)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert all("watch" not in p for p in archive.getnames())
    base = root / "trueskate-ai-releases"
    base.mkdir()

    def invoke(action, payload):
        return subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                BOOT,
                "campaign",
                action,
                key,
                hashlib.sha256(data).hexdigest(),
                "watch",
            ],
            env=dict(os.environ, HOME=str(root)),
            timeout=15,
            input=payload,
            capture_output=True,
        )

    assert invoke("install", data[:-1]).returncode != 0
    assert not (base / "campaign").exists()
    result = invoke("install", data)
    assert result.returncode == 0 and result.stdout.strip() == b"check", result.stderr
    assert invoke("install", data).returncode != 0
    assert invoke("status", b"").stdout.strip() == b"status"
    (base / "campaign/release/scripts/ops/unknown.py").touch()
    assert invoke("run", b"").returncode != 0
    assert not list((base / "campaign").glob("runner-*.log"))


def test_zero_ssh_exit_is_not_a_receipt():
    for action in (
        "check",
        "install",
        "status",
        "resume",
        "run",
        "verify-services",
        "install-services",
    ):
        for output in (b"", b"{}", b'{"run":"other","detached":12}'):
            with pytest.raises(rt.Blocked):
                acknowledge(action, "current", output)
    assert acknowledge("check", "current", b'{"ready":false}') == dict(ready=False)
    assert (
        acknowledge(
            "resume", "current", b'{"ready":true}\n{"detached":12,"run":"current"}'
        )["detached"]
        == 12
    )


def test_integrity_checked_again_at_transfer(tmp_path):
    root = tmp_path.resolve()
    spec, key = fixture(root)
    rt.replace(root / "inputs/test.json", {"changed": True})
    with pytest.raises(rt.Blocked):
        packet(root, spec, key)
