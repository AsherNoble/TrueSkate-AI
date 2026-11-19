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
from pymobiledevice3.remote.core_device.file_service import (
    Domain, FEATURE_FILE_SYSTEM_OPERATION, FileServiceService)
from pymobiledevice3.exceptions import DeviceFeatureNotSupportedError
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


async def listing(rsd, *, locations=False):
    """Recording UUIDs on the phone. One request per connection: see pull_phone_file.py."""
    paths, available, failures = {}, False, []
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
                for name in recording_names(reply['FileList'], directory):
                    paths.setdefault(name, []).append(f'{directory}/{name}')
                available = True
            else:
                failures.append({'directory': directory, 'reply': reply})
        finally:
            await control.close()
            await session.close()
    if not available:
        raise RuntimeError(f'cannot list supported XCTest attachment locations: {failures}')
    return paths if locations else sorted(paths)


async def remove_saved_recording(rsd, path):
    """Remove a listed recording on a fresh connection, then let the caller relist."""
    session = FileServiceService(rsd, Domain.APP_DATA_CONTAINER, 'com.apple.testmanagerd')
    async with session:
        async with CoreDeviceService(rsd, FileServiceService.CTRL_SERVICE_NAME) as control:
            reply = await asyncio.wait_for(control.service.send_receive_request({
                'Cmd': 'FileSystemOperation', 'OperationType': 'RemoveFile',
                'SessionID': session.session, 'Path': path,
            }), 20)
            if 'Error' in reply or 'Response' not in reply:
                raise RuntimeError(f'device refused removal of saved recording: {reply}')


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
    remaining = await listing(rsd, locations=True)
    # Only an explicitly named, already-pulled recording is eligible for
    # file-service removal. The bulk cleanup path still uses XCTest only.
    if args.saved_file and targets and remaining.keys() & set(targets):
        try:
            rsd.require_feature(FileServiceService.CTRL_SERVICE_NAME, FEATURE_FILE_SYSTEM_OPERATION)
        except DeviceFeatureNotSupportedError:
            pass
        else:
            for target in targets:
                for path in remaining.get(target, []):
                    await remove_saved_recording(rsd, path)
            remaining = await listing(rsd, locations=True)
    after = sorted(remaining)
    print(json.dumps({'before': len(before), 'asked': len(targets), 'after': len(after),
                      'reply': repr(result)[:200]}))
    return 0 if not set(targets) & set(after) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rsd', nargs=2, required=True, metavar=('ADDRESS', 'PORT'))
    parser.add_argument('--uuid', action='append', default=[])
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--saved-file', action='store_true',
                        help='permit exact-file removal after verified host export')
    args = parser.parse_args()
    if args.saved_file and (args.all or len(args.uuid) != 1):
        parser.error('--saved-file requires exactly one --uuid')
    raise SystemExit(asyncio.run(asyncio.wait_for(run(args), 120)))


if __name__ == '__main__':
    main()
