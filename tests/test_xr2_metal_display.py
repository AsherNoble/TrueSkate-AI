import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import probe_xr2_metal_display as probe


def test_unavailable_apple_route_never_starts_trace(tmp_path, monkeypatch):
    calls = []
    def cli(args, **kwargs):
        calls.append(args)
        assert args[1:4] == ['devicectl','list','devices']
        path = Path(args[args.index('--json-output')+1])
        path.write_text(json.dumps({'result':{'devices':[{
            'hardwareProperties':{'udid':'target'},'deviceProperties':{'ddiServicesAvailable':False},
            'connectionProperties':{'pairingState':'paired','tunnelState':'unavailable'}}]}}))
    monkeypatch.setattr(probe.subprocess, 'run', cli)
    with pytest.raises(ValueError, match='unavailable'):
        probe.record(tmp_path, 'target')
    assert len(calls) == 1 and not list(tmp_path.iterdir())


def test_available_route_and_bounded_recording(tmp_path, monkeypatch):
    row = dict(hardwareProperties=dict(udid='target'), deviceProperties=dict(ddiServicesAvailable=True),
               connectionProperties=dict(pairingState='paired',tunnelState='connected'))
    assert probe.connected_device({'result':{'devices':[row]}},'target')
    assert not probe.connected_device({'result':{'devices':[row]}},'different')
    calls = []
    monkeypatch.setattr(probe, 'available', lambda udid: True)
    monkeypatch.setattr(probe.subprocess, 'run', lambda args, **kw: calls.append((args,kw)))
    assert probe.record(tmp_path, 'target') == tmp_path/'capture.trace'
    args, opts = calls[0]
    assert args[args.index('--time-limit')+1] == '6s' and opts['timeout'] == 45
    assert '--all-processes' in args and '--attach' not in args and '--launch' not in args


def test_trace_inspection_distinguishes_game_presents_from_unrelated_rows(tmp_path, monkeypatch):
    xml = '''<trace-query-result><node><schema><col><mnemonic>process</mnemonic></col>
    <col><mnemonic>has-present</mnemonic></col></schema>
    <row><process id="1" fmt="True Skate (777)"/><uint32 id="2">1</uint32></row>
    <row><process ref="1"/><uint32>0</uint32></row>
    <row><process fmt="True Skate Tools (181)"/><uint32 ref="2"/></row></node></trace-query-result>'''
    tables = dict.fromkeys(probe.SCHEMAS[:2], xml)
    tables[probe.SCHEMAS[0]] = '<trace-query-result><node><row/></node></trace-query-result>'
    def cli(args, **kwargs):
        assert args[1:3] == ['xctrace','export']
        target = Path(args[args.index('--output')+1])
        if '--toc' in args:
            names = ''.join(f'<table schema="{s}"/>' for s in tables)
            target.write_text(f'<trace-toc><run number="1"><data>{names}</data></run></trace-toc>')
        else:
            target.write_text(tables[target.stem])
    monkeypatch.setattr(probe.subprocess, 'run', cli)
    result = probe.inspect(Path('saved.trace'),tmp_path)
    assert result['display_swap_rows'] == result['game_present_rows'] == 1
    assert result['tables'][probe.SCHEMAS[1]]['game_rows'] == 2
    assert result['training_admission'] is False
