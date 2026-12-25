"""Observe one recorder-owned, zero-gesture helper/game transition using Apple Instruments."""
import argparse
import asyncio
import json
import os
import re
from pathlib import Path
import time
from uuid import UUID

if __package__:
    from . import display_events as events, dvt_display as base
else:
    import display_events as events
    import dvt_display as base


def save_ready(path, value):
    if path.exists():
        raise FileExistsError('collector already has a readiness receipt')
    temp = path.with_suffix('.pending')
    with temp.open('x') as stream:
        json.dump(value, stream)
    os.replace(temp, path)


def capture_duration(seconds):
    # 59 s for one-minute recordings; up to 179 s for the long-recording profiles.
    if type(seconds) is not int or not 4 <= seconds <= 179:
        raise ValueError('display observation must be 4–179 seconds with a one-second stop allowance')
    return seconds


async def recording_trigger(run, endpoint_path, endpoint, deadline, closed, *, prearm, clock):
    """Wait for this collector's recording after connecting to its confirmed device."""
    recording = run/'recording.json'

    def check_owner():
        if closed() or time.monotonic() >= deadline or not endpoint_path.is_file():
            raise TimeoutError('capture owner stopped or recording trigger expired')
        if json.loads(endpoint_path.read_text()) != endpoint:
            raise RuntimeError('display observer endpoint changed during setup')

    check_owner()
    if prearm:
        challenge = endpoint.get('challenge', '')
        if not isinstance(challenge, str) or not re.fullmatch(r'[0-9a-f]{32}', challenge):
            raise ValueError('invalid display observer challenge')
        if recording.exists():
            raise RuntimeError('native recording already started before display observer armed')
        # Exercise the read-only Instruments service before the recorder starts.
        # The capture independently samples the device clock again at trace start.
        await clock()
        check_owner()
        if recording.exists():
            raise RuntimeError('native recording already started before display observer armed')
        save_ready(endpoint_path.parent/'observer-armed.json',
                   dict(challenge=challenge, armed_host_s=time.monotonic()))
    while not recording.is_file():
        check_owner()
        await asyncio.sleep(.035)
    check_owner()
    recording_uuid = json.loads(recording.read_text())['uuid']
    UUID(recording_uuid)
    return recording_uuid


async def observe(run, device_id_file, rules, *, game_first=False, seconds=33, arm_before_recording=False):
    seconds = capture_duration(seconds)
    from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService
    from pymobiledevice3.services.dvt.instruments.core_profile_session_tap import CoreProfileSessionTap
    from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider

    path = run/'capture-control'/'observer-rsd.json'
    deadline = time.monotonic() + 150
    codes = events.instrument_codes(rules)

    def closed():
        return (run.parent/'PAUSE').exists() or (run/'cleanup-intent.json').exists() or (run/'stop.json').exists()

    async def wait(path):
        while not path.is_file():
            if closed() or time.monotonic() >= deadline:
                raise TimeoutError('capture owner stopped or pretrigger expired')
            await asyncio.sleep(.035)

    await wait(path)
    endpoint = json.loads(path.read_text())
    out = run/'switch-instruments'
    out.mkdir(mode=0o700, exist_ok=False)
    base.save(out, 'graphics-codes.json', codes)
    try:
        async with asyncio.timeout_at(deadline + seconds + 5):
            async with RemoteServiceDiscoveryService((endpoint['address'], int(endpoint['port']))) as rsd:
                if rsd.udid.casefold() != device_id_file.read_text().strip().casefold():
                    raise ValueError('RSD belongs to a different physical device')
                async with DvtProvider(rsd) as dvt:
                    async def clock():
                        val = await CoreProfileSessionTap.get_time_config(dvt)
                        return {k: val[k] for k in ('numer', 'denom', 'mach_absolute_time')}

                    recording = await recording_trigger(run, path, endpoint, deadline, closed,
                                                        prearm=arm_before_recording, clock=clock)
                    before = await clock()
                    base.save(out, 'timebase.json', before)
                    filters = {event & 0xffff0000 for event in codes} | {0x07000000, 0x07020000}
                    tap = CoreProfileSessionTap(dvt, before, filters)
                    trigger, = tap._config['tc']
                    trigger.update(ta=[[0],[2]])
                    trigger.pop('csd', None)
                    tap._config['ur'] = 100
                    started = time.monotonic()
                    def ready(trace):
                        if closed() or not trace.game_threads or (not trace.helper_threads and not game_first):
                            raise RuntimeError('expected foreground and background process mappings are missing')
                        save_ready(path.parent/'observer-ready.json',
                                   dict(recording_uuid=recording, trace_started_host_s=started))
                    async def stop():
                        while path.is_file() and not closed():
                            await asyncio.sleep(.05)
                    wall = time.time_ns()
                    with (out/'display.ktrace').open('xb') as raw:
                        trace = events.ScopedTrace(raw, codes, helper=True, on_ready=ready)
                        tasks = []
                        try:
                            async with asyncio.timeout(seconds):
                                await tap.__aenter__()
                                tasks = [asyncio.create_task(tap.dump(trace)), asyncio.create_task(stop())]
                                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                                for task in done:
                                    task.result()
                        except TimeoutError:
                            pass
                        finally:
                            for task in tasks:
                                task.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                            await asyncio.wait_for(tap.__aexit__(None,None,None), 1)
                            base.save(out, 'status.json', dict(recording_uuid=recording, host_start_monotonic_s=started,
                                host_end_monotonic_s=time.monotonic(), host_wall_start_ns=wall,
                                host_wall_end_ns=time.time_ns(), events=trace.kept, omitted_other_events=trace.omitted,
                                game_first=game_first, requested_seconds=seconds,
                                kernel_loss_notices=trace.lost_records, game_threads=len(trace.game_threads),
                                helper_threads=len(trace.helper_threads), bytes=raw.tell()))
                    after = await clock()
                    base.save(out, 'timebase-after.json', after)
        report = events.decode((out/'display.ktrace').read_bytes(), codes, before, after)
        base.save(out, 'decoded.json', report)
    except BaseException as exc:
        base.save(out, 'failure.json', dict(type=type(exc).__name__, error=str(exc)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--device-id-file', type=Path, default=Path('/usr/local/libexec/trueskate/xr2.udid'))
    parser.add_argument('--rules', type=Path, default=base.RULES)
    parser.add_argument('--capture-seconds', type=int, choices=range(4,180), default=33, metavar='4..179',
                        help='maximum active profile, excluding one second reserved for stop')
    parser.add_argument('--game-first', action='store_true', help='start during game foreground; verify any unmapped helper from its own signed log')
    parser.add_argument('--arm-before-recording', action='store_true',
                        help='publish the collector challenge after warming the device connection and before native start')
    args = parser.parse_args()
    os.umask(0o077)
    asyncio.run(observe(args.run, args.device_id_file, args.rules, game_first=args.game_first,
                        seconds=args.capture_seconds, arm_before_recording=args.arm_before_recording))
