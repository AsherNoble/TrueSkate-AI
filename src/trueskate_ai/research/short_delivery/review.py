"""Eight native-frame game checks using the shared curved/trick review server."""
import json
from pathlib import Path
import subprocess
import numpy as np
from trueskate_ai.model1.curved.capture import probe_pts,file_sha256,source_time_base
from trueskate_ai.model1.curved.contract import digest,save_json
from trueskate_ai.model1.trick.review import serve
from trueskate_ai.collection.tap_timing_calibration import TwoAnchorTimingFit
from .diagnostic import patterns


def prepare(source,out):
    source,out=Path(source),Path(out)
    out.mkdir(parents=True,exist_ok=True);(out/'review').mkdir(exist_ok=True)
    samples,folders,selection=[],{},[]
    names={'pop-75','flick-60-40','hold-100-flick','catch-520'}
    paths={p['id']:p for p in patterns()}
    for phone in ('iPhone_XR','iPhone_XR2'):
        root=source/phone
        calibration=json.loads((root/'calibration.json').read_text())
        if not calibration['accepted']:raise ValueError('calibrated originals required')
        execution=json.loads((root/'execution.json').read_text())
        pts=probe_pts(root/'original.mov'); fit=calibration['fit']
        events=execution['events']; records=execution['timing']['records']
        controls=[e for e in events if e['kind']!='diagnostic']
        offset=float(np.median([r['request_entered']['monotonic_s']-e['host_start_monotonic_s']
                                for e,r in zip(controls,records)]))
        # Fit field names are the existing calibration contract.
        timeline=TwoAnchorTimingFit(**fit)
        for event in events:
            if event.get('id') not in names:continue
            identity=len(samples)+1; code=f'{identity:02}'
            begin=timeline.video_time_s(event['host_start_monotonic_s']+offset)
            first=max(0,int(np.searchsorted(pts,begin-.35)))
            chosen=pts[first:first+120]
            if len(chosen)!=120:raise ValueError('complete native context required')
            folder=out/f'clip-{code}';folder.mkdir(exist_ok=True)
            target=folder/'clip.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(root/'original.mov'),'-vf',
                f'select=between(n\\,{first}\\,{first+119}),setpts=PTS-STARTPTS','-fps_mode','passthrough',
                '-enc_time_base',source_time_base(root/'original.mov'),
                '-c:v','libx264','-crf','18','-threads','1',str(target)],check=True,capture_output=True)
            encoded=probe_pts(target,recording=False)
            if len(encoded)!=120 or not np.allclose(encoded-encoded[0],chosen-chosen[0],atol=.001):
                raise ValueError('review native-frame timeline mismatch')
            path=paths[event['id']]['gesture']; start=begin-chosen[0]
            samples.append(dict(id=identity,code=code,recording=phone,run=identity,run_kind=event['id'],
                park='Skatepark: Inbound',device=phone,clock_rate=timeline.rate,
                frame_times_s=(chosen-chosen[0]).tolist(),strokes=[dict(family=event['id'],
                onset_s=start,release_s=start+timeline.rate*path['times_ms'][-1]/1000,**path)]))
            folders[identity]=folder
            selection.append(dict(code=code,recording=phone,run=identity,clip_sha256=file_sha256(target)))
    selected=dict(experiment='M1-COMMAND-RECOVERY-20261027',clips=selection)
    selected['sha256']=digest(selected)
    save_json(out/'review/selection.json',selected,exclusive=False)
    manifest=dict(experiment=selected['experiment'],sha256=selected['sha256'],ring_pt=10,samples=samples)
    return manifest,folders


def review(source,out,*,port=8768,open_browser=False):
    return serve(out,port=port,open_browser=open_browser,review_data=prepare(source,out))
