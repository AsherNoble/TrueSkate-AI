import json
import numpy as np
from trueskate_ai.collection import pico_motion_alignment as ma
from trueskate_ai.collection.pico_labels import WIDTH,HEIGHT

results={}
# No observed offset is within 40 ms of the accepted recording offset.
rows=[dict(gesture=g,offset_s=.8+err) for g in range(8) for err in [-.04,.04]]
results['within_gesture_bimodal']=ma.fit_motion_offset(rows)
results['within_gesture_bimodal']['closest_observation_ms']=min(abs(x['offset_s']-.8)*1000 for x in rows)
# Nearly half of the recording can require a different clock offset.
rows=[dict(gesture=g,offset_s=.8+(.1 if g>=8 else 0)) for g in range(15) for _ in range(3)]
results['two_recording_regimes']=ma.fit_motion_offset(rows)

# A fixed orange trail-shaped background, repeated unaltered in every frame.
# Independently render as Gaussian brush stamps. No moving pixels are present.
yy,xx=np.mgrid[:HEIGHT,:WIDTH]
speed=1000.;truth=.18
profile=sum(np.exp(-age/.09)*np.exp(-(np.arange(WIDTH)-(20+speed*(truth-age)))**2/(2*5**2))
            for age in np.arange(0,.8,.001))
profile*=100/profile.max()
score=np.exp(-(yy-HEIGHT*.5)**2/(2*5**2))*profile[None,:]
# Convert the score to an actual orange image, then run production colour scoring.
bgr=np.stack([np.full_like(score,40),40+score*.5,40+score],axis=-1).astype(np.uint8)
static_score=ma.colour_score(bgr)
rows=[];tips=[]
for g in range(8):
 local=np.arange(0,.351,.002);times=g+local
 xy=np.column_stack([(20+speed*local)/WIDTH,np.full(len(local),.5)])
 for centre in [g+.19,g+.206666667]:
  tip=ma.moving_tip(static_score,times,xy,centre)
  if tip:
   rows.append(dict(gesture=g,offset_s=centre+.8-tip['board_s']))
   tips.append(tip)
results['identical_static_background']=ma.fit_motion_offset(rows)
results['identical_static_background']['first_two_tips']=tips[:2]
print(json.dumps(results,indent=2))
