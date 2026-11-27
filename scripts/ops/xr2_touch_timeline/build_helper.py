"""Build the standalone arm64 helper and stage its Xcode project for signing."""
import argparse
from pathlib import Path
import plistlib
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--bundle", default="com.trueskate.research.touchtimeline")
args = parser.parse_args()
root = Path(__file__).resolve().parent
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
app = out / "unsigned" / "TouchTimeline.app"
app.mkdir(parents=True)
for name in ("main.m", "TimelineClock.h", "TimelineClock.m", "Info.plist",
             "PrivacyInfo.xcprivacy", "project.yml"):
    shutil.copy2(root / name, out / name)
subprocess.run(["xcodegen", "generate", "--spec", "project.yml"], cwd=out, check=True)
sdk = subprocess.check_output(["xcrun", "--sdk", "iphoneos", "--show-sdk-path"], text=True).strip()
subprocess.run(["xcrun", "--sdk", "iphoneos", "clang", "-target", "arm64-apple-ios18.0",
                "-isysroot", sdk, "-fobjc-arc", "-fblocks", "-O2", "-Wall", "-Wextra",
                "-Wno-unused-parameter", "-framework", "Foundation", "-framework", "UIKit",
                "-framework", "QuartzCore", "-framework", "Metal", "main.m", "TimelineClock.m",
                "-o", str(app / "TouchTimeline")], cwd=out, check=True)
info = plistlib.loads((root / "Info.plist").read_bytes())
info["CFBundleIdentifier"] = args.bundle
(app / "Info.plist").write_bytes(plistlib.dumps(info))
shutil.copy2(root / "PrivacyInfo.xcprivacy", app)
print(app)
