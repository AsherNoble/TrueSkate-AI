"""Look for stock-game presents and display swaps in a bounded Apple Metal System Trace."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET


SCHEMAS = ('display-surface-swap', 'metal-command-buffer-frame-assignment',
           'ca-client-present-request', 'ca-client-presented-handler')
GAME_EXECUTABLE = 'True Skate'


def connected_device(discovery, udid):
    for row in discovery['result']['devices']:
        if row.get('hardwareProperties', {}).get('udid') != udid:
            continue
        connection = row.get('connectionProperties', {})
        return (connection.get('pairingState') == 'paired' and connection.get('tunnelState') == 'connected'
                and row.get('deviceProperties', {}).get('ddiServicesAvailable') is True)
    return False


def available(udid):
    with tempfile.TemporaryDirectory() as private:
        path = Path(private)/'devices.json'
        subprocess.run(['xcrun', 'devicectl', 'list', 'devices', '--timeout', '8', '--json-output', str(path)],
                       check=True, capture_output=True, timeout=12)
        return connected_device(json.loads(path.read_bytes()), udid)


def record(out, udid):
    if not available(udid):
        raise ValueError('XR2 is unavailable to Apple Instruments on the existing connection')
    trace = out/'capture.trace'
    with (out/'xctrace.log').open('xb') as log:
        subprocess.run(['xcrun', 'xctrace', 'record', '--template', 'Metal System Trace', '--all-processes',
                        '--time-limit', '6s', '--device', udid, '--output', str(trace)],
                       stdout=log, stderr=subprocess.STDOUT, timeout=45, check=True)
    return trace


def table_summary(path):
    """Inspect table column names and Apple-exported object references, retaining the complete raw XML."""
    root = ET.parse(path).getroot()
    rows = list(root.iter('row'))
    columns = [col.findtext('mnemonic') for col in root.findall('.//schema/col')]
    target = 0
    present = 0
    if 'process' in columns:
        definitions = {entry.get('id'):entry for row in rows for entry in row.iter() if 'id' in entry.attrib}
        def cell(row, name):
            element = row[columns.index(name)]
            return definitions[element.get('ref')] if 'ref' in element.attrib else element
        for row in rows:
            if len(row) != len(columns):
                raise ValueError('xctrace row does not match its declared schema')
            proc = cell(row, 'process')
            # xctrace typically formats a process as "name (pid)" and may also export its children.
            name = proc.get('fmt', '').rsplit(' (',1)[0]
            if name != GAME_EXECUTABLE and proc.findtext('name') != GAME_EXECUTABLE:
                continue
            target += 1
            if 'has-present' in columns:
                present += (cell(row, 'has-present').text or '').strip() == '1'
    return dict(rows=len(rows), columns=columns, game_rows=target, game_present_rows=present)


def inspect(trace, out):
    def export(path, args):
        subprocess.run(['xcrun', 'xctrace', 'export', '--input', str(trace), *args, '--output', str(path)],
                       capture_output=True, check=True, timeout=90)
    toc = out/'toc.xml'
    export(toc, ['--toc'])
    runs = ET.parse(toc).getroot().findall('run')
    if len(runs) != 1:
        raise ValueError('expected exactly one trace run')
    run = runs[0]
    schema_names = {t.get('schema') for t in run.findall('./data/table')}
    measurements = {}
    for name in SCHEMAS:
        if name in schema_names:
            path = out/(name+'.xml')
            export(path, ['--xpath', f'/trace-toc/run[@number="{int(run.attrib["number"])}"]/data/table[@schema="{name}"]'])
            measurements[name] = table_summary(path)
    return dict(schema='xr2-metal-display-feasibility-v1', tables=measurements, training_admission=False,
                display_swap_rows=measurements.get(SCHEMAS[0], {}).get('rows', 0),
                game_present_rows=measurements.get(SCHEMAS[1], {}).get('game_present_rows', 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--trace', type=Path, help='inspect one previously recorded trace without accessing a device')
    mode.add_argument('--record', action='store_true', help='record six seconds with XR2 already available to Xcode')
    parser.add_argument('--device-id-file', type=Path, default=Path('/usr/local/libexec/trueskate/xr2.udid'))
    parser.add_argument('--out', type=Path, required=True, help='new private directory for raw exports')
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    trace = args.trace
    if args.record:
        with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            trace = record(args.out, args.device_id_file.read_text().strip())
    result = inspect(trace, args.out)
    (args.out/'display-trace.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
