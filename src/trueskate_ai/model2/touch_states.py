"""Per-frame touch states from labelled gestures (the operator's Feb 2026 Model 2 design).

Each frame holds (active, x, y) per finger, normalized screen coordinates. Every
gesture is treated alike; overlapping gestures take the lowest free finger.
"""
import numpy as np


def assign_fingers(gestures, fingers=2):
    free_at=[-np.inf]*fingers; result=[]
    for g in sorted(gestures,key=lambda g:g['onset_s']):
        end=g['onset_s']+g['times_ms'][-1]/1000
        slot=next((i for i,t in enumerate(free_at) if t<=g['onset_s']),None)
        if slot is None: raise ValueError(f'more than {fingers} simultaneous touches')
        free_at[slot]=end; result.append((slot,g))
    return result


def touch_states(gestures, times_s, fingers=2):
    """Array (frames, fingers, 3) of active, x, y at each time; x and y are 0 when lifted."""
    times=np.asarray(times_s,float); states=np.zeros((len(times),fingers,3))
    for slot,g in assign_fingers(gestures,fingers):
        local=(times-g['onset_s'])*1000; t=np.asarray(g['times_ms'],float)
        on=(local>=0)&(local<t[-1])
        points=np.asarray(g['points'],float)
        states[on,slot,0]=1
        states[on,slot,1]=np.interp(local[on],t,points[:,0])
        states[on,slot,2]=np.interp(local[on],t,points[:,1])
    return states
