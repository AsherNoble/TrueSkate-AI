"""Short videos and independent outcome records for each executed session sequence."""
from pathlib import Path
import subprocess
from .data import read_json,write_json
from .labelling import video_times


def trim_session(directory):
    directory=Path(directory)
    calibration=read_json(directory/'calibration.json')
    if not calibration.get('accepted'):raise ValueError('verified session calibration required before trimming')
    session=read_json(directory/'session.json');execution=read_json(directory/'execution.json')
    start_event=next(e for e in execution['events'] if e['role']=='start')
    # Bridge host-monotonic execution stamps to video PTS using the same native
    # start calibration marker, avoiding wall-clock conversion and stopwatch guesses.
    video_start=calibration['detections']['start']['onset_s']
    host_start=start_event['call_start_monotonic_s']
    rate=calibration['fit']['rate']
    pts=video_times(directory/'original.mov')
    result=[]
    for decision in session['decisions']:
        if decision.get('status')!='executed':continue
        index=decision['sequence_index']
        gestures=execution['gestures'][decision['gesture_start']:decision['gesture_end']]
        first=gestures[0]['submitted_s'];last=gestures[-1]['returned_s']
        begin=max(float(pts[0]),video_start+(first-host_start)*rate-1.)
        end=min(float(pts[-1]),video_start+(last-host_start)*rate+4.)
        out=directory/f'sequence-{index:03d}'
        out.mkdir(exist_ok=False)
        target=out/f'Model 2 - {directory.name} - sequence-{index:03d}.mov'
        subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n','-ss',str(begin),
            '-i',str(directory/'original.mov'),'-t',str(end-begin),'-map','0:v:0','-an',
            '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
        record=dict(sequence_index=index,source_start_s=begin,source_end_s=end,video=str(target),decision=decision)
        write_json(out/'clip.json',record)
        result.append(record)
    write_json(directory/'review-clips.json',dict(schema='scene_session_clips_v1',clips=result))
    return result
