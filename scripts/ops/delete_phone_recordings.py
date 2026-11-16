#!/usr/bin/env python3
"""Delete XCTest screen recordings from the phone by UUID, or list what is there.

Run with the Python that has pymobiledevice3. Uses testmanagerd's
`_IDE_deleteAttachmentsWithUUIDs:`, as Appium does, through an RSD tunnel.
"""
import argparse
import asyncio
import json
import uuid

from pymobiledevice3.dtx import NSUUID
from pymobiledevice3.dtx.service import dtx_method
from pymobiledevice3.dtx_proxy_service import DtxProxyService
from pymobiledevice3.dtx_service_provider import DtxServiceProvider
from pymobiledevice3.remote.core_device.file_service import Domain, FileServiceService
from pymobiledevice3.remote.core_device.core_device_service import CoreDeviceService
from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService
from pymobiledevice3.services.dvt.testmanaged.dtx_services import (
    XCTestManager_DaemonConnectionInterface, XCTestManager_IDEInterface)
from pymobiledevice3.services.dvt.testmanaged.xctest_types import XCTCapabilities
from xctest_attachment_paths import DIRECTORIES, recording_names

CAPABILITIES = {name: 1 for name in (
    'XCTIssue capability', 'daemon container sandbox extension', 'delayed attachment transfer',
    'expected failure test capability', 'request diagnostics for specific devices',
    'skipped test capability', 'test case run configurations', 'test iterations',
    'test timeout capability', 'ubiquitous test identifiers')}


class Daemon(XCTestManager_DaemonConnectionInterface):
    @dtx_method('_IDE_deleteAttachmentsWithUUIDs:')
    async def delete_attachments(self, uuids: set): ...


class Provider(DtxServiceProvider):
    SERVICE_NAME = 'com.apple.testmanagerd.lockdown.secure'
    RSD_SERVICE_NAME = 'com.apple.dt.testmanagerd.remote'
    OLD_SERVICE_NAME = 'com.apple.testmanagerd.lockdown'
    REGISTER_SERVICES = (XCTestManager_IDEInterface, Daemon)


class Proxy(DtxProxyService[XCTestManager_IDEInterface, Daemon]):
    pass


async def listing(rsd):
    """Recording UUIDs on the phone. One request per connection: see pull_phone_file.py."""
    names, available, failures = set(), False, []
    for directory in DIRECTORIES:
        session = FileServiceService(rsd, Domain.APP_DATA_CONTAINER, 'com.apple.testmanagerd')
        await session.connect()
        control = CoreDeviceService(rsd, FileServiceService.CTRL_SERVICE_NAME)
        await control.connect()
        try:
            reply = await asyncio.wait_for(control.service.send_receive_request(
                {'Cmd': 'RetrieveDirectoryList', 'MessageUUID': str(uuid.uuid4()), 'Path': directory,
                 'SessionID': session.session}), 20)
            if 'FileList' in reply:
                names.update(recording_names(reply['FileList'], directory))
                available = True
            else:
                failures.append({'directory': directory, 'reply': reply})
        finally:
            await control.close()
            await session.close()
    if not available:
        raise RuntimeError(f'cannot list supported XCTest attachment locations: {failures}')
    return sorted(names)


async def run(args):
    rsd = RemoteServiceDiscoveryService((args.rsd[0], int(args.rsd[1])))
    await rsd.connect()
    before = await listing(rsd)
    targets = before if args.all else [name for name in before if name.upper() in {u.upper() for u in args.uuid}]
    result = None
    if targets:
        provider = Provider(rsd)
        async with provider:
            proxy = Proxy(provider)
            async with proxy:
                daemon = proxy.service.remote_service
                await daemon._IDE_initiateSessionWithIdentifier_capabilities_(
                    NSUUID.uuid4(), XCTCapabilities(CAPABILITIES))
                result = await asyncio.wait_for(
                    daemon.delete_attachments({NSUUID(name) for name in targets}), 30)
    after = await listing(rsd)
    print(json.dumps({'before': len(before), 'asked': len(targets), 'after': len(after),
                      'reply': repr(result)[:200]}))
    return 0 if not set(targets) & set(after) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rsd', nargs=2, required=True, metavar=('ADDRESS', 'PORT'))
    parser.add_argument('--uuid', action='append', default=[])
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    raise SystemExit(asyncio.run(asyncio.wait_for(run(args), 120)))


if __name__ == '__main__':
    main()
