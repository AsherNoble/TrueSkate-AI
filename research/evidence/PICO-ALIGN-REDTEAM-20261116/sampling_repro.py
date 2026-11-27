import ast,json
from pathlib import Path
import numpy as np
from trueskate_ai.collection import pico_gestures as pg
from trueskate_ai.collection.pico_motion_alignment import aligned_states
from trueskate_ai.model2.execution_trace import Submission
p=Path('scripts/ops/collect_pico_gestures.py')
fn=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='transitions')
ns={'Submission':Submission};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ns)
g=dict(finger=0,family='hold',onset_ms=100.,times_ms=[0.,800.,840.],xs=[.2,.2,.8],ys=[.4,.4,.4])
knots,_=pg.knots([g],1.2,reset=False)
receipts=[Submission(1,i,round(i*1e6/60),tuple((bool(k.mask>>f&1),k.coords[2*f],k.coords[2*f+1]) for f in range(3))) for i,k in enumerate(knots)]
rows=ns['transitions'](receipts)
meta=dict(player=dict(origin_board_us=0,first_tick=0),gestures=[g],transitions=rows)
pts=np.array([.1,.3,.5,.7,.883333,.9,.916667,.933333])
states=aligned_states(meta,pts,0,0)
truth=np.array([pg.position(g,t*1000) for t in pts])
print(json.dumps(dict(rows=rows,pts=pts.tolist(),label_x=states[:,0,1].tolist(),expected_x=truth[:,0].tolist(),max_hold_error_pt=float(np.max(np.abs(states[:6,0,1]-truth[:6,0]))*414)),indent=2))
# Missing last lift invents contact far past the observation range.
missing=meta|{'transitions':rows[:-1]}
print('truncated-last-lift',aligned_states(missing,[2.,10.],0,0)[:,0].tolist())
# Out-of-domain states accepted; separate lower-priority defensive gap.
invalid={'player':{'origin_board_us':0},'transitions':[[0,2,15000,-5000,0,0,0],[100000,0,0,0,0,0,0]]}
print('invalid-state',aligned_states(invalid,[.05],0,0).tolist())
