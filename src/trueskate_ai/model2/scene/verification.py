"""Native 60 Hz attempt verification, retaining the existing calibration pass rule."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .data import read_json, write_json
from .labelling import video_times
from trueskate_ai.research.audit_video import _decode_source_frames
from trueskate_ai.research.audit_calibration import fit_markers
from trueskate_ai.collection.die_five_calibration import detect_die_five_onset, die_five_points
from trueskate_ai.collection.wda_action_timing import validate_action_timing_report
from trueskate_ai.model1.trick.live import WDA_REVISION


def verify_attempt(out):
    out=Path(out)
    result=dict(accepted=False,training_admission=False)
    try:
        planned,execution=read_json(out/'planned.json'),read_json(out/'execution.json')
        if execution['error']:raise ValueError('execution failed')
        records=validate_action_timing_report(read_json(out/'wda-timing.json'),expected_revision=WDA_REVISION,
                                             expected_count=len(planned['commands']))
        pts=video_times(out/'original.mov')
        if not 58 <= (len(pts)-1)/(pts[-1]-pts[0]) <= 62:raise ValueError('recording cadence differs')
        _decode_source_frames(out/'original.mov',pts,keep=False)
        result.update(decoded_frame_count=len(pts),duration_s=float(pts[-1]-pts[0]))
        stamps,onsets,detections={},{},{}
        for event,record in zip(execution['events'],records):
            stamp=record['submitted_to_ios']
            approximate=stamp['epoch_s']-execution['video']['started_at_epoch_s']
            frames,times,numbers=_decode_source_frames(out/'original.mov',pts,start=approximate-.75,end=approximate+.75)
            detection=detect_die_five_onset(frames,times,command_s=approximate,points=die_five_points(71),reference_window_s=.75)
            role=event['role'];detections[role]=dict(**asdict(detection),source_frames=numbers)
            result['detections']=detections
            if not detection.accepted:raise ValueError('calibration marker failed: '+role)
            stamps[role],onsets[role]=stamp['monotonic_s'],detection.onset_s
        fit,error=fit_markers(stamps,onsets,float(np.median(np.diff(pts))))
        result.update(accepted=True,fit=asdict(fit),heldout_middle_error_s=error)
    except Exception as exc:
        result['error']=str(exc)
        write_json(out/'calibration.json',result)
        raise
    write_json(out/'calibration.json',result)
    return result
