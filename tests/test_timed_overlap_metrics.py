"""Overlapping training memberships are never repeated held-out evidence."""
from copy import deepcopy

import numpy as np
import pytest

from trueskate_ai.model1 import timed_training as training
from trueskate_ai.model1.timed_contacts import SCHEMA
from trueskate_ai.model1.timed_dataset import TimedWindows,query_grid,episode_union


def fixture(split='validation'):
    pts=np.rint(np.arange(300)/60*1e6).astype(np.int64)
    frames=np.zeros((len(pts),288,128,3),dtype=np.uint8)
    row=dict(id='one',group='one',split=split,park='Workshop',deck='deck',
             episodes=[[0,120],[60,120],[120,120]],
             episode_selection={'profile':'native-overlap-stride-v1','stride_frames':60})
    contacts=[]
    for track,a,b,xy in ((0,78,90,[.4,.5]),(1,143,155,[.6,.7])):
        start,end=int(pts[a]),int(pts[b])
        contacts.append(dict(track=track,down_us=start,up_us=end,samples=[[start,*xy]],lift_xy=xy))
    labels=dict(schema=SCHEMA,timebase='native-video-us',source={'kind':'pico-usb-completion','admission':'passed'},
                tracks_known=[True]*3,roles_known=[True]*2,contacts=contacts,valid_intervals_us=[[0,int(pts[-1])]])
    return row,frames,pts,labels


@pytest.mark.parametrize('split',['validation','test'])
def test_evaluation_counts_physical_contacts_and_query_times_once(monkeypatch,split):
    record=fixture(split);row,frames,pts,labels=record
    calls=[]
    def infer(model,frames,t,device):
        calls.append(t.copy())
        q=query_grid(t[0],t[-1]);return q,labels['contacts']
    monkeypatch.setattr(training,'infer_arrays',infer)
    result=training.evaluate(object(),[record],split,'cpu')
    assert result['reference']==result['predicted']==result['strict_pass']==2
    assert result['strict_f1']==result['event_f1']==1.
    assert result['evaluation_scope']=='unique-native-overlap-union-v1'
    assert result['clip_memberships']==3 and result['unique_evaluation_regions']==1
    assert result['unique_native_frames']==240
    assert len(calls)==1 and np.array_equal(calls[0],pts[:240])
    assert result['reference_contact_breakdown']['park']['Workshop']['reference']==2


def test_preflight_distinguishes_clip_count_from_unique_evidence(monkeypatch):
    records=[fixture('train'),fixture('validation'),fixture('test')]
    monkeypatch.setattr(training,'load_bundle',lambda _:('fixture',records))
    report=training.bundle_preflight('unused',width=4)
    assert report['episodes']==9 and report['trainable']
    for split in ('train','validation','test'):
        r=report['splits'][split]
        assert r['episodes']==3 and r['clip_native_frames']==360 and r['unique_native_frames']==240
        assert r['native_frame_reuse_factor']==1.5 and r['contacts']=={0:1,1:1}
        assert r['unique_evaluation_regions']==1 and r['overlap_clip_counts_by_stride']=={'60':3}
        assert r['windows']==len(TimedWindows(records,split))==(3 if split=='train' else 2)


def test_separate_compacted_native_regions_are_not_joined_across_gap(monkeypatch):
    row,frames,pts,labels=fixture('validation')
    # The first two windows overlap, but the third is separate. The compact
    # file has adjacent rows while the original native timestamps retain a gap.
    row['episodes']=[[0,120],[60,120],[240,120]]
    pts=np.rint(np.arange(360)/60*1e6).astype(np.int64)
    frames=np.zeros((len(pts),288,128,3),dtype=np.uint8)
    labels=deepcopy(labels);labels['valid_intervals_us']=[[0,int(pts[179])],[int(pts[240]),int(pts[-1])]]
    start,end=int(pts[270]),int(pts[280]);labels['contacts'].append(dict(track=0,down_us=start,up_us=end,
            samples=[[start,.4,.5]],lift_xy=[.4,.5]))
    raw=(row,frames,pts,labels)
    compact=deepcopy(row);compact['source_episodes']=row['episodes'];compact['episodes']=[[0,120],[60,120],[180,120]]
    selected=np.r_[0:180,240:360]
    packed=(compact,frames[selected],pts[selected],labels)
    assert episode_union(compact['episodes'])==[[0,180],[180,120]]
    monkeypatch.setattr(training,'load_bundle',lambda p:('raw',[raw]) if p=='raw' else ('compact',[packed]))
    assert training.bundle_preflight('raw',width=4)['splits']==training.bundle_preflight('compact',width=4)['splits']
