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
