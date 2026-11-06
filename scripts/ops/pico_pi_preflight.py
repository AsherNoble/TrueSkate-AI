#!/usr/bin/env python3
"""Read-only Raspberry Pi UART inventory. Never opens a serial port or changes OS settings.

Stdlib-only so it can run over SSH before the project is installed on a Pi.
Output deliberately excludes hostnames, addresses, MACs and board serial numbers.
"""
import glob
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


def read_text(path):
    try:
        return Path(path).read_text(errors='replace').strip('\0\n ')
    except OSError:
        return None


def inventory():
    model = read_text('/proc/device-tree/model')
    is_pi = bool(model and model.startswith('Raspberry Pi'))
    result = dict(model=model, platform=sys.platform, machine=platform.machine(), python_version=platform.python_version(),
                  raspberry_pi_detected=is_pi, serial_ports_opened=False, settings_changed=False)
    # Do not treat results from a Mac/development machine as a Pi's hardware inventory.
    if sys.platform != 'linux' or not is_pi:
        result['next_step'] = 'Run this script on the actual Raspberry Pi; no UART configuration inferred.'
        return result
    paths = sorted(set(path for pattern in ('/dev/serial[01]', '/dev/ttyAMA*', '/dev/ttyS*')
                       for path in glob.glob(pattern)))
    result['serial_nodes'] = [dict(path=path, target=str(Path(path).resolve()),
                                   present=Path(path).exists(), read_write_access=os.access(path, os.R_OK | os.W_OK)) for path in paths]
    cmdline = read_text('/proc/cmdline') or ''
    result['serial_console_devices'] = re.findall(r'(?:^|\s)console=((?:serial[01]|ttyAMA\d+|ttyS\d+)(?:,[^\s]+)?)', cmdline)
    allow = re.compile(r'^(?:enable_uart|core_freq|force_turbo)=|^dtoverlay=(?:disable-bt|miniuart-bt|uart\d)(?:$|[-,])')
    result['uart_config'] = {}
    for name in ('/boot/firmware/config.txt', '/boot/config.txt'):
        text = read_text(name)
        if text is not None:
            # These are candidates, not proof of the active configuration: boot
            # sections/includes/model filters and current pin mux also matter.
            result['uart_config'][name] = [line.split('#', 1)[0].strip() for line in text.splitlines()
                                          if allow.match(line.split('#', 1)[0].strip())]
    services = ['hciuart.service', 'serial-getty@serial0.service',
                'serial-getty@ttyAMA0.service', 'serial-getty@ttyS0.service']
    result['services'] = {}
    if shutil.which('systemctl'):
        for service in services:
            try:
                run = subprocess.run(['systemctl', 'is-active', service], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     universal_newlines=True, timeout=3)
                state = run.stdout.strip()
                result['services'][service] = state if state in ('active', 'inactive', 'failed', 'activating', 'deactivating') else 'unavailable'
            except (OSError, subprocess.TimeoutExpired):
                result['services'][service] = 'unavailable'
    result['pin_mux'] = None
    for tool, args in [('pinctrl', ['get', '14-15']), ('raspi-gpio', ['get', '14,15'])]:
        if not shutil.which(tool):
            continue
        try:
            run = subprocess.run([tool]+args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=3)
            if run.returncode == 0:
                result['pin_mux'] = dict(tool=tool, lines=run.stdout.strip().splitlines())
                break
        except (OSError, subprocess.TimeoutExpired):
            pass
    result['next_step'] = ('Review model, active console/pin mux and UART ownership before wiring. '
                           'No claim of PL011 selection,2Mbaud integrity or timing qualification.')
    return result


if __name__ == '__main__':
    print(json.dumps(inventory(), indent=2))
