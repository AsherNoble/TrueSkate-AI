"""Exercise the shipped review JavaScript rather than a copy of its logic."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_execution_warnings_show_overlong_groups_without_changing_raw():
    from copy import deepcopy
    from trueskate_ai.model2.scene.review import execution_warnings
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
    page=(Path(__file__).parents[2]/'src/trueskate_ai/model2/scene/review.html').read_text()
    script=page.split('<script>')[1].split('</script>')[0].split('(async()=>{data=')[0]
    harness="""
const assert=require('node:assert/strict');
const elements=new Map();
global.document={getElementById(id){if(!elements.has(id))elements.set(id,{value:'',checked:false});return elements.get(id)}};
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
    page=(Path(__file__).parents[2]/'src/trueskate_ai/model2/scene/review.html').read_text()
    script=page.split('<script>')[1].split('</script>')[0].split('(async()=>{data=')[0]
    harness="""
const assert=require('node:assert/strict');
const elements=new Map();
global.document={getElementById(id){if(!elements.has(id))elements.set(id,{value:'',checked:false});return elements.get(id)}};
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
