import ast,json
from pathlib import Path
import numpy as np
from trueskate_ai.collection import pico_gestures as pg
from trueskate_ai.collection.pico_motion_alignment import aligned_states
from trueskate_ai.model1.pico_clips import clip_starts
from trueskate_ai.model2.execution_trace import Submission,receiver_slot_us
# Use actual generator and exact collector transition compression, no device imports.
path=Path('scripts/ops/collect_pico_gestures.py')
fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='transitions')
ns={'Submission':Submission};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
gestures=[dict(finger=0,family='straight',onset_ms=100.,times_ms=[0.,500.],xs=[.2,.6],ys=[.4,.4]),
          dict(finger=1,family='tap',onset_ms=305.,times_ms=[0.,20.],xs=[.7,.7],ys=[.6,.6])]
knots,_=pg.knots(gestures,2.1,reset=False)
receipts=[Submission(1,i,receiver_slot_us(0,i),tuple((bool(k.mask>>f&1),k.coords[2*f],k.coords[2*f+1]) for f in range(3))) for i,k in enumerate(knots)]
rows=ns['transitions'](receipts)
# Shift video clock phase by 2ms. One missing frame creates an allowed 33.3ms gap.
# Frame times .302 -> .335333 bracket the short second contact at .318 -> .334.
pts=np.delete(np.arange(121)/60+.002,19)
meta=dict(player=dict(origin_board_us=0,first_tick=0),gestures=gestures,transitions=rows)
s=aligned_states(meta,pts,0,0)
second=[r.board_us for r in receipts if r.state[1][0]]
result=dict(max_gap_ms=float(np.diff(pts).max()*1000),
second_contact_down_report_us=second,second_contact_up_report_us=receipts[gestures[1]['up_tick']].board_us,
second_contact_frames=int(s[:,1,0].sum()),admitted_single_finger_clip_starts=clip_starts(s,pts))
print(json.dumps(result,indent=2))
Path('tmp/redteam-everything/result.json').write_text(json.dumps(result,indent=2)+'\n')
