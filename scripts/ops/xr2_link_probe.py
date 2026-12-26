#!/usr/bin/env python3
"""Time one small file copy to XR2 and back over its open Wi-Fi tunnel.

Run with the Python that has pymobiledevice3. Writes random bytes to the media
area's Downloads folder, reads them back, checks they match and deletes the
file. Prints one JSON line: bytes, up_s, down_s.
"""
import argparse
import asyncio
import inspect
import json
import os
import time

from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService
from pymobiledevice3.services.afc import AfcService

PATH = "/Downloads/trueskate-link-check.bin"


async def done(value):
    return (await value) if inspect.isawaitable(value) else value


async def probe(address, port, size):
    data = os.urandom(size)
    async with RemoteServiceDiscoveryService((address, port)) as rsd:
        afc = AfcService(rsd)
        try:
            began = time.monotonic()
            await done(afc.set_file_contents(PATH, data))
            up = time.monotonic() - began
            began = time.monotonic()
            got = await done(afc.get_file_contents(PATH))
            down = time.monotonic() - began
        finally:
            await done(afc.rm(PATH))
    if got != data:
        raise RuntimeError("link check copy came back different")
    return {"bytes": size, "up_s": round(up, 4), "down_s": round(down, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("port", type=int)
    parser.add_argument("bytes", type=int)
    a = parser.parse_args()
    print(json.dumps(asyncio.run(probe(a.address, a.port, a.bytes))), flush=True)


if __name__ == "__main__":
    main()
