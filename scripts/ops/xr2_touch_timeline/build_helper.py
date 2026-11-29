"""Build the standalone arm64 helper and stage its Xcode project for signing."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import plistlib
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--bundle", default="com.trueskate.research.touchtimeline")
pip_source=parser.add_mutually_exclusive_group()
pip_source.add_argument("--pip-clock", action="store_true", help="include the bounded Metal Picture in Picture diagnostic")
pip_source.add_argument("--pip-media-clock",action="store_true",help="include the finite AVPlayerLayer PiP diagnostic")
parser.add_argument("--build-version", type=int, help="private helper build number")
args = parser.parse_args()
if args.build_version is not None and args.build_version < 1:
    parser.error("build version must be positive")
if not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", args.bundle):
    parser.error("invalid helper bundle")
root = Path(__file__).resolve().parent
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
app = out / "unsigned" / "TouchTimeline.app"
app.mkdir(parents=True)
for name in ("main.m", "TimelineClock.h", "TimelineClock.m", "Info.plist",
             "PrivacyInfo.xcprivacy", "project.yml"):
    shutil.copy2(root / name, out / name)
info = plistlib.loads((out / "Info.plist").read_bytes())
if args.build_version is not None:
    info["CFBundleVersion"] = str(args.build_version)
options = []
if args.pip_clock or args.pip_media_clock:
    info["UIBackgroundModes"] = ["audio"]
    names = ("PipClock.h", "PipClock.m")
    for name in names:
        shutil.copy2(root / "pip" / name, out / name)
    frameworks = ["MetalKit", "AVFoundation", "AVKit"]
    options = ["-DTIMELINE_PIP_CLOCK=1", "PipClock.m"]
    resources=[]
    flags="$(inherited) TIMELINE_PIP_CLOCK=1"
    if args.pip_media_clock:
        from pip_media_asset import encode
        asset=out/'PipClockVideo.mp4'
        encode(asset)
        info['PipMediaSHA256']=hashlib.sha256(asset.read_bytes()).hexdigest()
        shutil.copy2(asset,app/asset.name)
        resources.append(asset.name)
        options.append("-DTIMELINE_PIP_MEDIA=1")
        flags+=" TIMELINE_PIP_MEDIA=1"
        frameworks.append("CoreMedia")
    for framework in frameworks:
        options.extend(["-framework", framework])
    # This isolated host keeps the original signed helper's bundle identifier.
    # Only its explicit diagnostic launch flag can start the PiP clock.
    spec = dict(name="TouchTimeline", targets=dict(TouchTimeline=dict(
        type="application", platform="iOS", deploymentTarget="18.0",
        sources=["main.m", "TimelineClock.m", "TimelineClock.h", *names, "PrivacyInfo.xcprivacy", *resources],
        dependencies=[dict(sdk=f+".framework") for f in ["UIKit","QuartzCore","Metal",*frameworks]],
        settings=dict(base=dict(PRODUCT_BUNDLE_IDENTIFIER=args.bundle, INFOPLIST_FILE="Info.plist",
            CODE_SIGN_STYLE="Automatic", TARGETED_DEVICE_FAMILY="1", CLANG_ENABLE_OBJC_ARC="YES",
            GCC_PREPROCESSOR_DEFINITIONS=flags)))))
    (out/"project.yml").write_text(json.dumps(spec,indent=2))
(out / "Info.plist").write_bytes(plistlib.dumps(info))
subprocess.run(["xcodegen", "generate", "--spec", "project.yml"], cwd=out, check=True)
sdk = subprocess.check_output(["xcrun", "--sdk", "iphoneos", "--show-sdk-path"], text=True).strip()
subprocess.run(["xcrun", "--sdk", "iphoneos", "clang", "-target", "arm64-apple-ios18.0",
                "-isysroot", sdk, "-fobjc-arc", "-fblocks", "-O2", "-Wall", "-Wextra",
                "-Wno-unused-parameter", "-framework", "Foundation", "-framework", "UIKit",
                "-framework", "QuartzCore", "-framework", "Metal", "main.m", "TimelineClock.m",
                *options, "-o", str(app / "TouchTimeline")], cwd=out, check=True)
info["CFBundleIdentifier"] = args.bundle
(app / "Info.plist").write_bytes(plistlib.dumps(info))
shutil.copy2(root / "PrivacyInfo.xcprivacy", app)
print(app)
