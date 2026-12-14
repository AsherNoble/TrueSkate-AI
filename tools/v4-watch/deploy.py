"""Deploy only the dedicated rig monitor, without logging or committing the ntfy topic."""

import argparse
import json
import os
import re
import secrets
import subprocess
import tempfile
from pathlib import Path

from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent


def deploy(directory, env_file, *, update):
    os.umask(0o077)
    if not re.fullmatch("[0-9a-f]{32}", os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")):
        raise ValueError("set CLOUDFLARE_ACCOUNT_ID for this command only")
    if directory.resolve() != directory or directory.is_relative_to(HERE.parents[1]):
        raise ValueError("use an absolute private directory outside Git")
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError("private monitor directory required")
    config = directory / "watch.json"
    env = dotenv_values(env_file, interpolate=False)
    topic = env["NTFY_TOPIC"]
    if (
        not re.fullmatch("[A-Za-z0-9_-]{1,64}", topic)
        or env.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/") != "https://ntfy.sh"
    ):
        raise ValueError("require the existing ntfy.sh incident channel")
    reserve = directory / "phone.json"
    if os.path.lexists(reserve) and (
        reserve.is_symlink()
        or not reserve.is_file()
        or reserve.stat().st_mode & 0o077
        or reserve.stat().st_uid != os.getuid()
        or json.loads(reserve.read_bytes()) != {"topic": topic}
    ):
        raise ValueError("the existing phone configuration differs")
    os.environ.update(WRANGLER_SEND_METRICS="false", NO_COLOR="1")

    def wrangler(*args):
        return subprocess.run(
            ["wrangler", *args],
            cwd=HERE,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            check=False,
        )

    status = wrangler("deployments", "status")
    if update:
        if status.returncode or not config.is_file():
            raise RuntimeError("no existing installation to update")
    elif "code: 10007" not in status.stdout or not status.returncode or config.exists():
        raise RuntimeError("new installation requires confirmed absent worker")
    key_file = directory / "watch-key"
    if not key_file.exists() and not update:
        with key_file.open("x") as out:
            out.write(secrets.token_hex(32))
            out.flush()
            os.fsync(out.fileno())
    key = key_file.read_text()
    if (
        not re.fullmatch("[0-9a-f]{64}", key)
        or key_file.is_symlink()
        or key_file.stat().st_mode & 0o077
    ):
        raise ValueError("invalid local monitoring key")
    if update and json.loads(config.read_text())["key"] != key:
        raise ValueError("update would change key")
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        path = Path(folder) / "bindings.json"
        path.write_text(json.dumps({"WATCH_KEY": key, "NTFY_TOPIC": topic}))
        completed = wrangler("deploy", "--secrets-file", str(path))
    endpoint = re.search(
        r"https://trueskate-v4-watch\.[a-zA-Z0-9-]+\.workers\.dev", completed.stdout
    )
    if completed.returncode or not endpoint:
        codes = re.findall(r"code: (\d+)", completed.stdout)
        print(
            re.sub(
                r"[A-Za-z0-9_./-]{21,}|[\w.-]+@[\w.-]+",
                "[redacted]",
                completed.stdout.replace(key, "***").replace(topic, "***"),
            )[-1200:]
        )
        raise RuntimeError(f"monitor deployment incomplete {codes}")
    value = {"endpoint": endpoint.group(), "key": key}
    if update:
        if json.loads(config.read_text()) != value:
            raise RuntimeError("endpoint changed")
    else:
        with config.open("x") as out:
            json.dump(value, out)
            out.flush()
            os.fsync(out.fileno())
    if not reserve.exists():
        with reserve.open("x") as file:
            json.dump({"topic": topic}, file)
            file.flush()
            os.fsync(file.fileno())
    print("Dedicated monitor deployed. Run the silent probe before use.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    deploy(args.private, args.env_file, update=args.update)
