from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths import workshop_bookends
from xr2_timed_paths.replaykit.live import launch_marker_picker


@pytest.mark.parametrize('mode',['warm','cold','unarmed-running'])
def test_marker_entry_never_terminates_broadcast_host_after_consent(tmp_path,monkeypatch,mode):
    helper='com.trueskate.research.touchtimeline'
    base='http://registered/session/live'
    marks=workshop_bookends.Bookends('registered',base,helper,tmp_path,None)
    requests=[]
    def request(url,body=None,**kwargs):
        requests.append((url,body))
        if url.endswith('/state'):
            return {'value':1 if mode=='cold' else 4}
        if url.endswith('/wda/activeAppInfo'):
            return {'value':{'bundleId':helper}}
        return {'value':None}
    monkeypatch.setattr(workshop_bookends,'http',request)
    probes=[]
    monkeypatch.setattr(marks,'probes',probes.append)
    if mode=='warm':
        marks.picker_nonce=launch_marker_picker(base,helper,request)
        assert requests[1][1]['arguments']==['--picker-nonce',marks.picker_nonce,'--timeline-metal']
        nonce=marks.picker_nonce
        requests.clear()
    if mode=='unarmed-running':
        with pytest.raises(RuntimeError,match='no armed picker'):
            marks.prepare_broadcast()
        assert requests==[(base+'/wda/apps/state',{'bundleId':helper})]
        assert not marks.launched and not probes
        return
    marks.prepare_broadcast()
    assert not any(url.endswith('/terminate') for url,_ in requests)
    assert marks.launched and probes==['opening']
    if mode=='warm':
        assert not any(url.endswith('/launch') for url,_ in requests)
        url,body=requests[0]
        assert url==base+'/url' and body['bundleId']==helper and marks.picker_nonce is None
        transition=urlsplit(body['url'])
        assert (transition.scheme,transition.netloc,transition.path)==('trueskate-timeline','marker','/start')
        assert parse_qs(transition.query)=={'nonce':[nonce],'run':[marks.run],'token':[marks.token]}
    else:
        assert requests[1][1]['arguments']==['--timeline-run',marks.run,'--timeline-token',marks.token,'--timeline-metal']
