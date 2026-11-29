"""Stage the on-device screenshot route in a disposable checkout of the WDA fork."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess


def stage(source, ref, output, runner_id=None):
    revision = subprocess.check_output(
        ['git', '-C', str(source), 'rev-parse', '--verify', '--end-of-options', ref+'^{commit}'],
        text=True,
    ).strip()
    # Local clone with no hard links, no network and no changes to the operator's checkout.
    if output.exists():
        raise ValueError('stage output must be new')
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError('stage outside the original WDA checkout')
    if runner_id and not re.fullmatch(r'[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+', runner_id):
        raise ValueError('expected a base runner bundle identifier')
    subprocess.run(['git', 'clone', '--quiet', '--no-hardlinks', '--no-checkout',
                    str(source.resolve()), str(output)], check=True)
    subprocess.run(['git', '-C', str(output), 'checkout', '--detach', '--quiet', revision], check=True)
    commands = output/'WebDriverAgentLib/Commands'
    file = commands/'FBScreenshotCommands.m'
    text = file.read_text()
    header = '#import "FBScreenshotCommands.h"'
    route = '    [[FBRoute GET:@"/screenshot"].withoutSession'
    if text.count(header) != 1 or text.count(route) != 1 or text.count('@end') != 1:
        raise ValueError('unrecognized WDA screenshot handler')
    file.write_text(text.replace(header, header+'\n#import "FBFrameWitness.h"')
                    .replace(route, '    [[FBRoute GET:@"/wda/frameWitness"].withoutSession '
                             'respondWithTarget:self action:@selector(frameWitnessInfo:)],\n'
                             '    [[FBRoute POST:@"/wda/frameWitness"].withoutSession '
                             'respondWithTarget:self action:@selector(handleFrameWitness:)],\n'+route)
                    .replace('@end', '+ (id<FBResponsePayload>)frameWitnessInfo:(FBRouteRequest *)request\n'
                             '{\n  return FBResponseWithObject(@{@"schema": @"xr2-device-screenshot-burst-v1"});\n}\n\n'
                             '+ (id<FBResponsePayload>)handleFrameWitness:(FBRouteRequest *)request\n'
                             '{\n  return FBFrameWitness(request);\n}\n\n@end'))
    shutil.copyfile(Path(__file__).with_name('FBFrameWitness.h'), commands/'FBFrameWitness.h')
    if runner_id:
        project = output/'WebDriverAgent.xcodeproj/project.pbxproj'
        project_text, count = re.subn(
            r'PRODUCT_BUNDLE_IDENTIFIER = [\w.-]+\.WebDriverAgentRunner;',
            'PRODUCT_BUNDLE_IDENTIFIER = '+runner_id+';', project.read_text())
        if count == 0:
            raise ValueError('unrecognized WDA runner identifiers')
        project.write_text(project_text)
    return revision


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--ref', default='HEAD', help='committed version matching the deployed WDA fork')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--runner-id', help='optional provisioned base bundle ID, without the .xctrunner suffix')
    args = parser.parse_args()
    print(stage(args.source, args.ref, args.out, args.runner_id))
