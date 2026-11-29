"""Native diagnostic video calibration; trail visibility never stands for touch delivery."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from trueskate_ai.collection.die_five_calibration import detect_die_five_onset,die_five_points
from trueskate_ai.collection.wda_action_timing import validate_action_timing_report
from trueskate_ai.model1.curved.capture import probe_pts
from trueskate_ai.research.audit_calibration import fit_markers
from trueskate_ai.research.audit_video import _decode_source_frames


def analyze_video(root):
    root=Path(root)
    execution=json.loads((root/'execution.json').read_text())
    result=dict(accepted=False,training_excluded=True)
    try:
        if execution['failures']: raise ValueError('execution failed')
        report=execution['timing']
        controls=[e for e in execution['events'] if e['kind']!='diagnostic']
        records=validate_action_timing_report(report,expected_revision=report['build_revision'],expected_count=len(controls))
        pts=probe_pts(root/'original.mov')
        _decode_source_frames(root/'original.mov',pts,keep=False)
        stamps,onsets,detections={},{},{}
        for event,record in zip(controls,records):
            if event['kind']!='control':continue
            approximate=record['submitted_to_ios']['epoch_s']-execution['video']['started_at_epoch_s']
            frames,times,numbers=_decode_source_frames(root/'original.mov',pts,start=approximate-.75,end=approximate+.75)
            detection=detect_die_five_onset(frames,times,command_s=approximate,points=die_five_points(71),reference_window_s=.75)
            detections[event['role']]=dict(**asdict(detection),source_frames=numbers)
            if not detection.accepted:raise ValueError('missing marker: '+event['role'])
            stamps[event['role']]=record['submitted_to_ios']['monotonic_s']
            onsets[event['role']]=detection.onset_s
        fit,middle=fit_markers(stamps,onsets,float(np.median(np.diff(pts))))
        result.update(accepted=True,decoded_native_frames=len(pts),effective_fps=float((len(pts)-1)/(pts[-1]-pts[0])),
                      fit=asdict(fit),heldout_middle_error_s=middle,detections=detections,
                      diagnostic_commands=sum(e['kind']=='diagnostic' for e in execution['events']),
                      limitations='game pixels show trail/board effects, not delivered touch coordinates')
    except Exception as exc:result['error']=str(exc)
    (root/'calibration.json').write_text(json.dumps(result,indent=2))
    return result
