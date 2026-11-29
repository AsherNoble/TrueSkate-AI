"""Check the staged URL registration and execute the actual marker delegate on macOS UIKit."""
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys

import pytest

OPS = Path(__file__).resolve().parents[1]/'scripts'/'ops'
sys.path.insert(0,str(OPS))
from xr2_timed_paths.replaykit import stage


def test_only_the_replaykit_host_registers_the_marker_url(tmp_path,monkeypatch):
    monkeypatch.setattr(stage.subprocess,'run',lambda *args,**kwargs:None)
    project=tmp_path/'build'
    stage.stage(project,'org.example.marker','127.0.0.1',39831)
    def info(path): return plistlib.loads(path.read_bytes())
    assert info(project/'Marker/Info.plist')['CFBundleURLTypes']==[
        dict(CFBundleURLName='org.example.marker.marker',CFBundleTypeRole='Editor',CFBundleURLSchemes=['trueskate-timeline'])]
    assert 'CFBundleURLTypes' not in info(project/'Witness/Info.plist')
    assert 'CFBundleURLTypes' not in info(OPS/'xr2_touch_timeline/Info.plist')


@pytest.mark.skipif(sys.platform!='darwin' or not shutil.which('xcrun'),reason='requires local Catalyst UIKit SDK')
def test_marker_handler_preserves_exact_lifecycle_and_rejects_relaunch_or_wrong_role(tmp_path):
    sdk=Path(subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip())
    frameworks=sdk/'System/iOSSupport/System/Library/Frameworks'
    if not (frameworks/'UIKit.framework').is_dir():
        pytest.skip('local SDK has no Catalyst UIKit')
    executable=tmp_path/'marker-handler'
    source=Path(__file__).with_name('fixtures')/'xr2_picker_marker.m'
    subprocess.run(['xcrun','clang','-fobjc-arc','-DTIMELINE_BROADCAST_PICKER=1','-target',
        f'{platform.machine()}-apple-ios18.0-macabi','-isysroot',str(sdk),'-F'+str(frameworks),
        *(item for name in ('Foundation','UIKit','QuartzCore','Metal','CoreGraphics','ReplayKit') for item in ('-framework',name)),
        str(source),str(OPS/'xr2_touch_timeline/TimelineClock.m'),'-o',str(executable)],check=True,capture_output=True)
    armed=['--picker-nonce','a'*48,'--timeline-metal']
    for mode,arguments in [('active',armed),('deferred',armed),('cold',armed),('unarmed',[]),
                           ('wrong-role',armed[:-1]),('wrong-case',['--picker-nonce','A'*48,'--timeline-metal']),
                           ('unexpected-token',[*armed,'--timeline-token','b'*48])]:
        subprocess.run([str(executable),mode,*arguments],check=True,timeout=10,capture_output=True)
