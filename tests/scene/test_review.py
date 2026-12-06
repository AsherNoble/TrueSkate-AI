"""Exercise the shipped review JavaScript rather than a copy of its logic."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_execution_warnings_show_overlong_groups_without_changing_raw():
    from copy import deepcopy
    from trueskate_ai.policy.scene.review import execution_warnings
    sequence={'schema':'scene_sequence_v1','gestures':[
        {'onset_ms':0,'points':[[.5,.5],[.6,.6]],'times_ms':[0,100]},
        {'onset_ms':21000,'points':[[.5,.5],[.6,.6]],'times_ms':[0,100]}]}
    original=[dict(id='long',sequence=sequence,flags=['model warning']),
              dict(id='valid',sequence={**sequence,'gestures':sequence['gestures'][:1]},flags=[]),
              dict(id='unsupported',sequence=None,flags=[])]
    before=deepcopy(original)
    shown=execution_warnings(original)
    assert original==before
    assert 'model warning' in shown[0]['flags']
    assert any('20 second execution cap' in flag for flag in shown[0]['flags'])
    assert shown[1]['flags']==[]
    assert shown[2]['flags']==['execution: no representable raw sequence']


def test_invalid_correction_cannot_export_or_leave_episode():
    node=shutil.which('node')
    if not node:pytest.skip('node is needed to exercise browser review JavaScript')
    page=(Path(__file__).parents[2]/'src/trueskate_ai/policy/scene/review.html').read_text()
    script=page.split('<script>')[1].split('</script>')[0].split('(async()=>{data=')[0]
    harness="""
const assert=require('node:assert/strict');
const elements=new Map();
global.document={getElementById(id){if(!elements.has(id))elements.set(id,{value:'',checked:false,style:{},pause(){},load(){}});return elements.get(id)}};
let exported=0, draftKey=null;
global.fetch=async()=>{exported++;throw Error('invalid correction must not export')};
global.localStorage={setItem(key){draftKey=key}};
"""
    assertions="""
data={draft_key:'unique-label-run',episodes:[{id:'a'},{id:'b'}]};
rows=[{id:'a',verdict:'usable',outcome:'landed',correction:{sequence:'old'}},{id:'b',verdict:'incorrect',outcome:''}];
$('verdict').value='usable';
$('correction').value='{invalid';
assert.equal(save(),false);
open(1);assert.equal(index,0);
(async()=>{
 await $('export').onclick();assert.equal(exported,0);assert.equal(draftKey,null);
 $('correction').value='';assert.equal(save(),true);assert.equal(draftKey,'unique-label-run');
 assert.equal(rows[0].correction,null);
 assert.deepEqual(rows.map(r=>r.verdict),['usable','incorrect']);
 assert.ok(rows.every(r=>!('outcome' in r)));
 assert.ok(!elements.has('outcome'));
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run([node],input=harness+script+assertions,text=True,check=True,capture_output=True)


def test_review_confirmation_validates_inputs_persists_and_resets_after_edit():
    node=shutil.which('node')
    if not node:pytest.skip('node is needed to exercise browser review JavaScript')
    page=(Path(__file__).parents[2]/'src/trueskate_ai/policy/scene/review.html').read_text()
    script=page.split('<script>')[1].split('</script>')[0].split('(async()=>{data=')[0]
    harness="""
const assert=require('node:assert/strict');
const elements=new Map();
global.document={getElementById(id){if(!elements.has(id))elements.set(id,{value:'',checked:false,style:{},pause(){},load(){}});return elements.get(id)}};
let saved;
global.localStorage={setItem(key,value){saved=JSON.parse(value)}};
"""
    assertions="""
data={draft_key:'same-draft',review:{schema:'scene_review_v2'}};
const advanced=[];open=i=>advanced.push(i);
rows=[{id:'new',reviewer_provenance:'unchecked'},{id:'old',verdict:'incorrect',reason:'preserve'}];
$('behavior').value='';$('reason').value='keep notes';$('correction').value='';
$('markReviewed').onclick();
assert.match($('message').textContent,/verdict/);assert.ok(!rows[0].review_confirmed);assert.deepEqual(advanced,[]);
assert.equal($('reviewFeedback').hidden,false);assert.match($('reviewFeedback').textContent,/verdict/);
assert.equal($('markReviewed').textContent,'Choose a verdict below');
$('verdict').value='usable';$('markReviewed').onclick();
assert.match($('message').textContent,/boundaries/);assert.ok(!rows[0].boundaries_checked);assert.deepEqual(advanced,[]);
assert.equal($('markReviewed').textContent,'Check boundaries below');
assert.match($('reviewFeedback').textContent,/boundaries/);
$('boundaries').checked=true;$('markReviewed').onclick();
assert.equal(rows[0].review_confirmed,true);assert.equal(rows[0].reviewer_provenance,'human');
assert.deepEqual(advanced,[1]);
rows=JSON.parse(JSON.stringify(saved.episodes));reviewStatus();
assert.equal($('markReviewed').textContent,'Reviewed ✓');
assert.equal(rows[0].reason,'keep notes');assert.deepEqual(rows[1],{id:'old',verdict:'incorrect',reason:'preserve'});
index=1;$('verdict').value='incorrect';$('boundaries').checked=true;$('markReviewed').onclick();
assert.deepEqual(advanced,[1]);assert.match($('reviewFeedback').textContent,/Final sequence reviewed/);
index=0;$('verdict').value='usable';
$('reason').value='updated notes';$('reason').onchange();
assert.equal(rows[0].review_confirmed,false);assert.equal($('markReviewed').disabled,false);
assert.equal(saved.episodes[0].reason,'updated notes');
$('correction').value='{invalid';$('markReviewed').onclick();
assert.equal(rows[0].review_confirmed,false);assert.match($('message').textContent,/Correction JSON/);assert.deepEqual(advanced,[1]);
$('correction').value='';
const lastStored=JSON.stringify(saved);
global.localStorage.setItem=()=>{throw Error('Quota exceeded')};
$('markReviewed').onclick();
assert.equal(rows[0].review_confirmed,true);
assert.equal(JSON.stringify(saved),lastStored);
assert.equal(rows[0].reason,'updated notes');
assert.match($('reviewFeedback').textContent,/Browser draft saving failed/);assert.deepEqual(advanced,[1]);
let exportedPayload;
global.fetch=async(url,options)=>{exportedPayload=JSON.parse(options.body);return {ok:true,json:async()=>({path:'review.json'})}};
(async()=>{
 await $('export').onclick();
 assert.equal(exportedPayload.episodes[0].reason,'updated notes');
 assert.equal(exportedPayload.episodes[0].review_confirmed,true);
 assert.match($('reviewFeedback').textContent,/Saved review.json/);
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run([node],input=harness+script+assertions,text=True,check=True,capture_output=True)


def test_video_playback_uses_presented_media_time_and_jpegs_only_for_paused_steps():
    node=shutil.which('node')
    if not node:pytest.skip('node is needed to exercise browser review JavaScript')
    page=(Path(__file__).parents[2]/'src/trueskate_ai/policy/scene/review.html').read_text()
    script=page.split('<script>')[1].split('</script>')[0].split('(async()=>{data=')[0]
    harness="""
const assert=require('node:assert/strict');
const elements=new Map(),images=[];let callback,paused=0;
const ctx={clearRect(){},drawImage(){}};
global.document={getElementById(id){if(!elements.has(id))elements.set(id,{value:'',checked:false,style:{},pause(){paused++},load(){},getContext(){return ctx}});return elements.get(id)}};
global.Image=class {constructor(){this.naturalWidth=750;this.naturalHeight=1624}set src(value){images.push(value)}async decode(){}};
global.localStorage={setItem(){}};
"""
    assertions="""
(async()=>{
 data={episodes:[{id:'long',recording:'source',onset_s:0,end_s:85,flags:[],sequence:null}],sources:{source:{times:Array.from({length:5101},(_,i)=>i/60)}}};
 rows=[{id:'long'}];
 const v=$('video');Object.assign(v,{readyState:4,seeking:false,currentTime:0,videoWidth:750,videoHeight:1624,async play(){},requestVideoFrameCallback(fn){callback=fn;return 1},cancelVideoFrameCallback(){}});
 await play();assert.equal(playing,true);assert.equal(v.src,'/video/0');assert.deepEqual(images,[]);
 callback(0,{mediaTime:10});assert.equal(frame,600);assert.deepEqual(images,[]);
 v.onwaiting();assert.equal(frame,600);assert.match($('playbackStatus').textContent,/Buffering/);
 // A stalled decoder must not advance overlays using elapsed wall time.
 assert.equal(frame,600);
 callback(1000000,{mediaTime:63});assert.equal(frame,3780);assert.deepEqual(images,[]);
 stop();assert.equal(playing,false);assert.ok(paused>0);
 step(1);await Promise.resolve();assert.equal(frame,3781);assert.equal(images.at(-1),'/frame/0/3781');
 assert.equal(nativeIndex([10,10.02,10.04],10.039),2);
 frame=5100;await play();assert.equal(frame,0); // Replay begins at this sequence's lead-in.
 callback(2000000,{mediaTime:85});await Promise.resolve();
 assert.equal(playing,false);assert.equal(frame,5100);assert.equal(images.at(-1),'/frame/0/5100');
 data.sources.source.times=data.sources.source.times.map(t=>t+2);
 videoFrame(2.5);assert.equal(frame,30); // Original PTS are not normalized to clip zero.
 v.videoWidth=0;v.videoHeight=0;await play();await Promise.resolve();
 assert.equal(playing,false);assert.equal(frame,30);
 assert.ok($('canvas').width>0);assert.match($('playbackStatus').textContent,/unavailable/);
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run([node],input=harness+script+assertions,text=True,check=True,capture_output=True)
