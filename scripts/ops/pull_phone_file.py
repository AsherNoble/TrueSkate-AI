#!/usr/bin/env python3
"""Pull one file from an app data container on an iOS 18 phone through an RSD tunnel.

Run with the Python that has pymobiledevice3. iOS 18.7's file daemon crashes when a second
request arrives on the connection that created the session ("non-reply msg on the reply
channel"), so the transfer request goes on a fresh control connection.
"""
import argparse
import asyncio
import json
import struct
import time

from xctest_attachment_paths import candidate_paths

from pymobiledevice3.remote.core_device.core_device_service import CoreDeviceService
from pymobiledevice3.remote.core_device.file_service import Domain, FileServiceService
from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService

DATA_SERVICE = 'com.apple.coredevice.fileservice.data'


async def pull(address, port, identifier, path, output):
    rsd = RemoteServiceDiscoveryService((address, port))
    await rsd.connect()
    session = FileServiceService(rsd, Domain.APP_DATA_CONTAINER, identifier)
    await session.connect()
    failures = []
    for candidate in candidate_paths(identifier, path):
        # The supported XCTest layouts changed; use a fresh control connection
        # per request, including when the legacy directory is explicitly refused.
        control = CoreDeviceService(rsd, FileServiceService.CTRL_SERVICE_NAME)
        await control.connect()
        reply = await asyncio.wait_for(control.service.send_receive_request(
            {'Cmd': 'RetrieveFile', 'Path': candidate, 'SessionID': session.session}), 20)
        if 'NewFileID' in reply:
            break
        failures.append({'path': candidate, 'reply': reply})
        await control.close()
    else:
        raise RuntimeError(f'phone refused the file in supported locations: {failures}')
    reader, writer = await asyncio.open_connection(control.service.address[0], rsd.get_service_port(DATA_SERVICE))
    writer.write(b'rwb!FILE' + struct.pack('>QQQQ', reply['Response'], 0, reply['NewFileID'], 0))
    await writer.drain()
    size = struct.unpack('>Q', (await asyncio.wait_for(reader.readexactly(0x28), 20))[-8:])[0]
    got = 0
    with open(output, 'wb') as handle:
        while got < size:
            chunk = await asyncio.wait_for(reader.read(min(1 << 20, size - got)), 30)
            if not chunk:
                raise RuntimeError(f'transfer ended at {got} of {size} bytes')
            handle.write(chunk)
            got += len(chunk)
    writer.close()
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rsd', nargs=2, required=True, metavar=('ADDRESS', 'PORT'))
    parser.add_argument('--identifier', default='com.apple.testmanagerd')
    parser.add_argument('--path', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    start = time.time()
    size = asyncio.run(asyncio.wait_for(
        pull(args.rsd[0], int(args.rsd[1]), args.identifier, args.path, args.output), 300))
    print(json.dumps({'bytes': size, 'seconds': round(time.time() - start, 2)}))


if __name__ == '__main__':
    main()
