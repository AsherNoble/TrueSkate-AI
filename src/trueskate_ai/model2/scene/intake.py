"""Incremental clip import; source files and prior split assignments stay intact."""
from pathlib import Path
import filecmp
import re
import shutil
from .data import read_json,write_json,recordings
from .labelling import video_times


def import_clips(folder,out,*,previous=None,device='iPhone_11',single_attempt=False):
    folder,out=Path(folder),Path(out)
    if not folder.is_absolute() or not out.is_absolute():raise ValueError('absolute clip and output folders required')
    sources=sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ('.mp4','.mov','.m4v')],
                   key=lambda p:[int(v) if v.isdigit() else v.lower() for v in re.split(r'(\d+)',p.name)])
    if not sources:raise ValueError('no video clips found')
    old=read_json(previous)['recordings'] if previous else []
    rows=[dict(r) for r in old]
    out.mkdir(parents=True,exist_ok=False);(out/'clips').mkdir()
    mapping=[];skipped=[]
    for source in sources:
        if any(filecmp.cmp(source,r['video'],shallow=False) for r in rows):
            skipped.append(str(source));continue
        times=video_times(source)
        number=len(rows)+1
        while any(r['id']==f'workshop-clip-{number:04d}' for r in rows):number+=1
        identity=f'workshop-clip-{number:04d}'
        target=out/'clips'/(identity+source.suffix.lower())
        shutil.copy2(source,target)
        row=dict(id=identity,source_recording=identity,video=str(target),origin='human',park='The Workshop',
                 device=device,trail_visible=True,single_attempt=single_attempt,duration_s=float(times[-1]-times[0]))
        rows.append(row);mapping.append(dict(original=str(source),copy=str(target),id=identity))
    manifest=out/'recordings.json';write_json(manifest,dict(schema='scene_recordings_v1',recordings=rows))
    # Assign new groups once, using old persisted assignments where supplied.
    rows=recordings(manifest)
    write_json(manifest,dict(schema='scene_recordings_v1',recordings=rows))
    total_duration_s=0.
    for row in rows:
        duration=row.get('duration_s')
        if duration is None:
            times=video_times(row['video'])
            duration=float(times[-1]-times[0])
        total_duration_s+=duration
    write_json(out/'intake.json',dict(mapping=mapping,duplicate_sources_skipped=skipped,
        total_duration_s=total_duration_s))
    (out/'INDEX.md').write_text('# Workshop refinement clips\n\nOriginal paths and renamed copies: intake.json. Stable splits: recordings.json.\n')
    return manifest
