import json,numpy as np
from trueskate_ai.collection import pico_motion_alignment as ma
from trueskate_ai.collection.pico_labels import WIDTH,HEIGHT
true=.2; t=np.arange(0,.401,.001);xs=np.arange(WIDTH); yy=np.arange(HEIGHT)[:,None]
results=[]
for v0,v1 in [(300,1200),(1200,300),(600,2400),(2400,600),(0,1200),(1200,0)]:
 for change in [.15,.17,.18,.19,.195,.205,.21]:
  def pos(q):
   base=v0*np.minimum(q,change)+v1*np.maximum(q-change,0)
   reference=v0*min(true,change)+v1*max(true-change,0)
   return 200+base-reference
  xy=np.column_stack([pos(t)/WIDTH,np.full(len(t),.5)])
  ages=np.arange(0,.8,.001)
  profile=sum(np.exp(-age/.09)*np.exp(-(xs-pos(true-age))**2/(2*8**2)) for age in ages)
  profile*=100/profile.max()
  score=np.exp(-(yy-HEIGHT*.5)**2/(2*8**2))*profile[None,:]
  tip=ma.moving_tip(score,t,xy,true)
  if tip:results.append(dict(v0=v0,v1=v1,change=change,error_ms=round((tip['board_s']-true)*1000,3),**tip))
print(json.dumps(results,indent=2))
