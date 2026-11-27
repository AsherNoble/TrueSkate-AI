#!/usr/bin/env python3
"""Read the idle Pico 2 optical SRAM log without halting either processor.

Call only after playback has ended. Halting/resuming through SWD can leave the
RP2350 timer debug-paused. Two matching running reads establish a stable log
without touching core execution or timer registers. Check clock progress before
the next playback as well.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess

SIZE = 5136


def read_command(path, address):
    if any(c in str(path) for c in '{}\n\r'):
        raise ValueError('unsupported path characters')
    if not 0x20000000 <= address <= 0x20080000-SIZE:
        raise ValueError('optical symbol must be in Pico 2 SRAM')
    return ('gdb_port disabled; tcl_port disabled; telnet_port disabled; '
            f'adapter speed 1000; init; dump_image {{{path}}} {address:#x} {SIZE}; shutdown')


def validate_reads(first, second):
    if len(first) != SIZE or first != second:
        raise ValueError('optical log is incomplete or changed during read')
    magic, version, count, overflow = struct.unpack_from('<4I', first)
    if magic != 0x4f505431 or version != 1 or count > 128 or overflow:
        raise ValueError('invalid/overflowed optical log')
    return {'version': version, 'count': count, 'overflow': overflow}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--openocd', required=True)
    parser.add_argument('--scripts', required=True)
    parser.add_argument('--address', type=lambda s: int(s, 0), required=True,
                        help='pico_optical_log symbol address from this exact ELF')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    snapshots = []
    for suffix in ('a', 'b'):
        path = args.out.with_suffix(f'.{suffix}.bin').resolve()
        if path.exists():
            raise FileExistsError(path)
        result = subprocess.run([args.openocd, '-s', args.scripts,
            '-f', 'interface/cmsis-dap.cfg', '-f', 'target/rp2350.cfg',
            '-c', read_command(path, args.address)], capture_output=True, text=True, timeout=30)
        path.with_suffix('.log').write_text(result.stdout + result.stderr)
        result.check_returncode()
        snapshots.append(path.read_bytes())
    header = validate_reads(*snapshots)
    args.out.write_bytes(snapshots[0])
    print(json.dumps(header))


if __name__ == '__main__':
    main()
