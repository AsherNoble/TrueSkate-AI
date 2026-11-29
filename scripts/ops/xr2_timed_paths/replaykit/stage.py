"""Create an isolated Xcode project with the existing marker app and a ReplayKit extension."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import plistlib
import re
import secrets
import shutil
import subprocess


def stage(out, bundle, receiver, port, build_version=None, delayed_read_ms=None, paced_markers=False, inspect_attachments=False):
    if not re.fullmatch(r'[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+', bundle):
        raise ValueError('invalid helper bundle identifier')
    ip = ipaddress.IPv4Address(receiver)
    ranges = ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '127.0.0.0/8')
    if not any(ip in ipaddress.IPv4Network(r) for r in ranges) or not 1024 <= port <= 65535:
        raise ValueError('supply the local rig IPv4 address and an unprivileged port')
    if delayed_read_ms is not None and (type(delayed_read_ms) is not int or not 1 <= delayed_read_ms <= 10):
        raise ValueError('delayed read target must be 1 to 10 milliseconds')
    here = Path(__file__).resolve().parent
    original = here.parents[1] / 'xr2_touch_timeline'
    out.mkdir(parents=True, exist_ok=False)
    host, extension = out/'Marker', out/'Witness'
    host.mkdir()
    extension.mkdir()
    for name in ('main.m','TimelineClock.h','TimelineClock.m','Info.plist','PrivacyInfo.xcprivacy'):
        shutil.copy2(original/name, host/name)
    host_info=plistlib.loads((host/'Info.plist').read_bytes())
    if build_version is not None:
        if not re.fullmatch(r'[0-9]+(?:\.[0-9]+){0,2}',build_version):
            raise ValueError('invalid iOS build version')
        host_info['CFBundleVersion']=build_version
    host_info.setdefault('CFBundleURLTypes',[]).append(dict(CFBundleURLName=bundle+'.marker',
        CFBundleTypeRole='Editor',CFBundleURLSchemes=['trueskate-timeline']))
    (host/'Info.plist').write_bytes(plistlib.dumps(host_info))
    for name in ('SampleHandler.m', 'VideoSample.h', 'VideoSample.m', 'TimingAttachments.m'):
        shutil.copy2(here/name, extension/name)
    info = dict(CFBundleExecutable='$(EXECUTABLE_NAME)', CFBundleIdentifier='$(PRODUCT_BUNDLE_IDENTIFIER)',
                CFBundleName='XR2 Frame Witness', CFBundleDisplayName='XR2 Frame Witness',
                CFBundlePackageType='XPC!', CFBundleVersion=host_info['CFBundleVersion'],
                CFBundleShortVersionString=host_info['CFBundleShortVersionString'],
                NSLocalNetworkUsageDescription='Send timing and low-resolution frame samples to the local gesture rig.',
                NSExtension=dict(NSExtensionPointIdentifier='com.apple.broadcast-services-upload',
                                 NSExtensionPrincipalClass='SampleHandler',
                                 RPBroadcastProcessMode='RPBroadcastProcessModeSampleBuffer'))
    # The existing host plist hardcodes its executable as TouchTimeline.
    (extension/'Info.plist').write_bytes(plistlib.dumps(info))
    config = dict(key=secrets.token_hex(16), receiver=str(ip), port=port)
    if inspect_attachments:
        config['inspect_attachments']=True
    if delayed_read_ms is not None:
        config['delayed_read_ms']=delayed_read_ms
    (extension/'WitnessConfig.plist').write_bytes(plistlib.dumps(config))
    base = dict(CODE_SIGN_STYLE='Automatic', TARGETED_DEVICE_FAMILY='1',
                IPHONEOS_DEPLOYMENT_TARGET='18.0', CLANG_ENABLE_OBJC_ARC='YES')
    def target(kind, source, settings, dependencies):
        return dict(type=kind, platform='iOS', sources=[dict(path=source, excludes=['Info.plist'])],
                    settings=dict(base={**base,**settings,'INFOPLIST_FILE':source+'/Info.plist'}),
                    dependencies=dependencies)
    frameworks = lambda *names: [dict(sdk=name+'.framework') for name in names]
    marker_flags='$(inherited) TIMELINE_BROADCAST_PICKER=1'
    if paced_markers:
        marker_flags+=' TIMELINE_PACED_MARKERS=1'
    spec = dict(name='TouchTimeline', targets={
        'TouchTimeline':target('application','Marker',dict(PRODUCT_BUNDLE_IDENTIFIER=bundle,
                               GCC_PREPROCESSOR_DEFINITIONS=marker_flags),
                               [dict(target='FrameWitness',embed=True),*frameworks('UIKit','QuartzCore','Metal','ReplayKit')]),
        'FrameWitness':target('app-extension','Witness',dict(PRODUCT_BUNDLE_IDENTIFIER=bundle+'.FrameWitness',
                               APPLICATION_EXTENSION_API_ONLY='YES',SKIP_INSTALL='YES'),
                               frameworks('ReplayKit','CoreVideo','CoreMedia','Foundation','IOSurface'))})
    if delayed_read_ms is not None:
        # The two pixel fingerprints must finish inside the measured 12 ms callback budget.
        spec['targets']['FrameWitness']['settings']['base']['GCC_OPTIMIZATION_LEVEL']='2'
    (out/'project.yml').write_text(json.dumps(spec,indent=2))
    subprocess.run(['xcodegen','generate','--spec',str(out/'project.yml')],cwd=out,check=True)
    return out/'TouchTimeline.xcodeproj'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--helper-bundle',required=True)
    p.add_argument('--receiver',required=True)
    p.add_argument('--port',type=int,default=39831)
    p.add_argument('--build-version',help='set the same CFBundleVersion on the staged host and extension')
    p.add_argument('--delayed-read-ms',type=int,choices=range(1,11),
                   help='opt in to a second pixel read inside each callback (target milliseconds after callback entry)')
    p.add_argument('--paced-markers',action='store_true',help='enable explicit presentation pacing on the helper marker')
    p.add_argument('--inspect-attachments',action='store_true',help='sample buffer attachment keys and numeric timing fields twice per second')
    a=p.parse_args()
    os.umask(0o077)
    print(stage(a.out.resolve(),a.helper_bundle,a.receiver,a.port,a.build_version,a.delayed_read_ms,a.paced_markers,a.inspect_attachments))
