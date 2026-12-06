"""One parent rig lease, separate device resources, and ownership-checked cleanup."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import uuid


@contextmanager
def lease(path, *, owner):
    path = Path(path)
    token = uuid.uuid4().hex
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(dict(owner=owner, token=token, pid=os.getpid()), stream)
    try:
        yield token
    finally:
        try:
            if json.loads(path.read_text()).get("token") == token:
                path.unlink()
        except (OSError, ValueError):
            pass


@contextmanager
def device_resource(parent, token, device):
    if device not in ("iPhone_XR", "iPhone_XR2"):
        raise ValueError("unknown device")
    parent = Path(parent)
    if json.loads(parent.read_text()).get("token") != token:
        raise ValueError("parent rig lease is not owned")
    with lease(parent.with_name(parent.name+"-"+device), owner=token):
        yield
