"""Capture four seconds of stock-game presentations through the native recorder's paired RSD."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import time

if __package__:
    from .display_events import ScopedTrace, decode, instrument_codes
else:
    from display_events import ScopedTrace, decode, instrument_codes


RULES = Path('/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/'
             'Contents/Extensions/com.apple.metalsystrace-surface-swap.dtac/modeling-rules')


def save(folder, name, data):
    (folder / name).write_text(json.dumps(data, indent=2) + '\n')


async def owned_coast(run):
    deadline = time.monotonic() + 150
    receipt = run / 'capture-control' / 'observer-rsd.json'
    while time.monotonic() < deadline:
        if (run.parent / 'PAUSE').exists() or (run / 'stop.json').exists() or (run / 'cleanup-intent.json').exists():
            raise RuntimeError('native acquisition paused or stopped')
        if receipt.is_file() and (run / 'push-response.json').is_file() and (run / 'game-coast-opening.png').is_file():
            return json.loads(receipt.read_text())
        await asyncio.sleep(.05)
    raise TimeoutError('native observer timed out before the acknowledged game coast')


async def capture(rsd, out, codes):
    from pymobiledevice3.services.dvt.instruments.core_profile_session_tap import CoreProfileSessionTap
    from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider

    async with DvtProvider(rsd) as dvt:
        async def clock():
            result = await CoreProfileSessionTap.get_time_config(dvt)
            return {k: result[k] for k in ('numer', 'denom', 'mach_absolute_time')}

        before = await clock()
        save(out, 'timebase.json', before)
        raw_path = out / 'display.ktrace'
        filters = {code & 0xffff0000 for code in codes}
        tap = CoreProfileSessionTap(dvt, before, filters)
        # The rig's pinned release enables stack sampling by default. Newer upstream
        # releases use these two no-op actions when sampling is disabled.
        trigger, = tap._config['tc']
        trigger.update(ta=[[0], [2]])
        trigger.pop('csd', None)
        tap._config['ur'] = 100
        with raw_path.open('xb') as file:
            trace = ScopedTrace(file, codes)
            started = time.monotonic()
            wall_started = time.time_ns()
            try:
                async with asyncio.timeout(4):
                    await tap.__aenter__()
                    await tap.dump(trace)
            except TimeoutError:
                pass
            finally:
                await asyncio.wait_for(tap.__aexit__(None, None, None), 1)
                save(out, 'status.json', dict(host_start_monotonic_s=started, host_end_monotonic_s=time.monotonic(),
                     host_wall_start_ns=wall_started, host_wall_end_ns=time.time_ns(),
                     header=trace.saw_header, game_threads=len(trace.game_threads), events=trace.kept,
                     omitted_other_events=trace.omitted))
        after = await clock()
        save(out, 'timebase-after.json', after)
        return before, after


async def observe(run, device_id_file, rules):
    from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService

    codes = instrument_codes(rules)
    ready = await owned_coast(run)
    if not isinstance(ready['address'], str) or type(ready['port']) is not int:
        raise ValueError('invalid capture-owned RSD receipt')
    out = run / 'coast-instruments'
    out.mkdir(mode=0o700, exist_ok=False)
    save(out, 'graphics-codes.json', codes)
    try:
        async with asyncio.timeout(12):
            async with RemoteServiceDiscoveryService((ready['address'], ready['port'])) as rsd:
                if rsd.udid.casefold() != device_id_file.read_text().strip().casefold():
                    raise ValueError('paired target differs from registered XR2')
                if (run.parent / 'PAUSE').exists() or (run / 'stop.json').exists():
                    raise RuntimeError('native capture stopped during observer setup')
                before, after = await capture(rsd, out, codes)
        report = decode((out / 'display.ktrace').read_bytes(), codes, before, after)
        save(out, 'decoded.json', report)
    except BaseException as exc:
        save(out, 'failure.json', dict(type=type(exc).__name__, error=str(exc)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='private output of the acquisition that publishes observer-rsd.json')
    parser.add_argument('--device-id-file', type=Path, default=Path('/usr/local/libexec/trueskate/xr2.udid'))
    parser.add_argument('--rules', type=Path, default=RULES, help='installed Metal System Trace event rules')
    args = parser.parse_args()
    os.umask(0o077)
    asyncio.run(observe(args.run, args.device_id_file, args.rules))
