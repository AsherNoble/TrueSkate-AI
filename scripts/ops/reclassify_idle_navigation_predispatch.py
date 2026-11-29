#!/usr/bin/env python3
"""Audit a recovered stock-prelude software false-negative, never replay raw.

Only the exact missing idle-navigation propagation failure can be excluded
from the consecutive physical fault counter. Ordinary scene, motion, native
cleanup and immutable failed-capture receipts remain required.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from collect_timed_pico_capture import file_hash,load,save,validate_scene
from collect_pico_gestures import verify_gameplay
from extend_recursive_smoke_manifest import retain,serialized,sha
from recover_timed_capture_retry import failed_capture_evidence
from trueskate_ai.collection.skateboards import PARKS

SCHEMA='recursive-idle-navigation-predispatch-software-fault-v1'
ERROR='settled stock scene did not match before the motion dispatch deadline'
REJECTION='menu or editor visible'
DISPOSITION='failed capture; recovered clean; permanently withheld'


class Reached(Exception):
    pass


def prove_fixed_propagation(park):
    """Exercise both actual propagation calls without any phone request."""
    from xr2_timed_paths.frame_witness import stock_capture
    import probe_xr2_frame_witness as probe
    from record_pico_kickflips import GAME
    if park not in PARKS:raise ValueError('idle navigation correction limited to qualified named parks')
    with tempfile.TemporaryDirectory() as tmp:
        for allowed in (False,True):
            out=Path(tmp)/str(allowed);out.mkdir()
            options=[]
            def fake_push(args,*a,**kw):options.append(args);raise Reached()
            args=SimpleNamespace(out=out,park=park,park_reference=out/'ref.png',
                                 pause_file=out/'PAUSE',allow_idle_navigation=allowed)
            marks=SimpleNamespace(foreground=lambda:GAME)
            child=SimpleNamespace(poll=lambda:None);expired=SimpleNamespace(is_set=lambda:False)
            recording=dict(uuid=str(uuid.uuid4()))
            now=time.monotonic()
            with patch.object(stock_capture.motion_probe,'push_once',fake_push):
                try:stock_capture.prepare_reentry(args,'no-phone',marks,recording,child,now+30,now+60,expired,lambda *a,**k:None)
                except Reached:pass
            if len(options)!=1:raise ValueError('stock idle navigation propagation did not reach prelude guard')
            checked=[]
            def fake_verify(scene_args,*a,**kw):checked.append(scene_args);raise Reached()
            with patch.object(probe,'workshop_push',lambda:{}),patch.object(probe,'verify_dispatched_scene',fake_verify):
                try:probe.push_once(options[0],'no-phone',recording,now+60,expired,lambda *a,**k:None)
                except Reached:pass
            if len(checked)!=1 or checked[0].allow_idle_navigation is not allowed:
                raise ValueError('current stock prelude does not propagate explicit idle navigation guard')
    return {str(Path(module.__file__).name):file_hash(Path(module.__file__)) for module in (stock_capture,probe)}


def failed_material(root,row,state,profile,qualification):
    rid=row['id'];folder=root/rid;park,slot=row['park'],row['skateboard']
    fault=state['capture_failures'].get(rid)
    proof_path=folder/'retry-recovery'/'proof.json'
    if (state['recordings'].get(rid)!=DISPOSITION or not fault or file_hash(proof_path)!=fault['proof_sha256']
            or any((folder/name).exists() for name in ('capture.json','raw-acquisition.json','admission.json',
                                                       'admitted-bundle','receipts.json','player.json',
                                                       'cadence-prelude/push-intent.json','cadence-prelude/push-response.json'))):
        raise ValueError('not an exact clean recovered predispatch failure without gameplay dispatch')
    proof=load(proof_path);identity=failed_capture_evidence(folder,park,slot,profile,qualification)
    if (proof.get('status')!='clean-failed-capture' or any(proof.get(k)!=v for k,v in identity.items())
            or identity.get('idle_navigation_allowed') is not True):
        raise ValueError('recovered physical/scene evidence does not reproduce')
    scene=load(folder/'scene.json')
    if scene['park'].get('idle_navigation_allowed') is not True:raise ValueError('failed capture did not request corrected idle navigation')
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    if (not events or events[-1].get('event')!='stopped' or events[-1].get('error')!=ERROR
            or sum(e.get('event')=='pre-switch-push-begin' for e in events)!=1
            or any(e.get('event') in ('pre-switch-push-acknowledged','player-started','board-disarmed',
                                     'cadence-reset-intent','cadence-reset-acknowledged') for e in events)):
        raise ValueError('failure is not the exact stock prelude menu-guard rejection')
    rejects=[e for e in events if e.get('event')=='prelude-dispatch-scene']
    if not rejects or any(e.get('verified') is not False or e.get('error')!=REJECTION for e in rejects):
        raise ValueError('prelude rejection was not exclusively the old default menu guard')
    reference=folder/'park-reference.png';board=folder/'skateboard-reference.png'
    if (file_hash(reference)!=file_hash(Path(row['park_reference']))
            or scene['park']['reference_sha256']!=file_hash(reference)
            or scene['skateboard']['id']!=slot or scene['skateboard']['reference_sha256']!=file_hash(board)):
        raise ValueError('failed scene reference or selected board differs from manifest')
    positive=[];screens={}
    for e in rejects:
        name=e['screenshot']
        if Path(name).name!=name:raise ValueError('invalid rejected screenshot path')
        image=folder/'cadence-prelude'/name;screens[name]=file_hash(image)
        try:verify_gameplay(image)
        except ValueError as exc:
            if str(exc)!=REJECTION:raise ValueError('saved rejection does not reproduce old menu guard') from exc
        else:raise ValueError('saved rejection no longer reproduces old menu guard')
        try:
            corrected=validate_scene(image,reference,park,None,None,skateboard=slot,
                                     skateboard_reference=board,allow_idle_navigation=True)
        except ValueError:
            continue
        positive.append(dict(screenshot=name,scene=corrected))
    if not positive:raise ValueError('no rejected screenshot passes ordinary corrected park and board scene guard')
    return dict(id=rid,park=park,skateboard=slot,old_fault=fault,identity=identity,
                source_plan_sha256=file_hash(Path(row['plan'])),park_reference_sha256=file_hash(reference),
                skateboard_reference_sha256=file_hash(board),screenshots=screens,corrected_scene=positive)


def validated_software_faults(root,state):
    """Read-only retained classification proof; never change the failure ledger."""
    root=Path(root).resolve();result=set()
    for rid,record in state.get('software_predispatch_failures',{}).items():
        path=(root/record['receipt']).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=record['receipt_sha256']:
            raise ValueError('software predispatch correction receipt changed')
        proof=load(path);folder=root/rid;material=proof['material']
        if (proof.get('schema')!=SCHEMA or material['id']!=rid
                or not material.get('corrected_scene') or not proof.get('corrected_code_sha256')
                or file_hash(path.parent/'campaign-before.json')!=proof['ledger_before_sha256']
                or state['capture_failures'].get(rid)!=material['old_fault']
                or state['recordings'].get(rid)!=DISPOSITION
                or file_hash(folder/'retry-recovery'/'proof.json')!=material['old_fault']['proof_sha256']
                or file_hash(folder/'events.jsonl')!=material['identity']['events_sha256']
                or file_hash(folder/'scene.json')!=material['identity']['scene_sha256']
                or file_hash(folder/'park-reference.png')!=material['park_reference_sha256']
                or file_hash(folder/'skateboard-reference.png')!=material['skateboard_reference_sha256']
                or any(file_hash(folder/'cadence-prelude'/name)!=digest for name,digest in material['screenshots'].items())
                or any((folder/name).exists() for name in ('capture.json','raw-acquisition.json','admission.json','receipts.json',
                                                          'cadence-prelude/push-intent.json','cadence-prelude/push-response.json'))):
            raise ValueError('corrected software predispatch source evidence changed')
        result.add(rid)
    return result


def classify(manifest,root,ids,profile,qualification):
    manifest,root=Path(manifest).resolve(),Path(root).resolve();ledger=root/'campaign.json'
    before=ledger.read_bytes();state=json.loads(before)
    if state['manifest_sha256']!=file_hash(manifest):raise ValueError('campaign manifest does not match ledger')
    rows={r['id']:dict(r,plan=str((manifest.parent/r['plan']).resolve()),park_reference=str((manifest.parent/r['park_reference']).resolve()))
          for r in load(manifest)['recordings']}
    if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(rows):raise ValueError('explicit distinct failed recording IDs required')
    existing=validated_software_faults(root,state)
    updated=deepcopy(state);created=[]
    for rid in ids:
        if rid in existing:continue
        material=failed_material(root,rows[rid],state,profile,qualification)
        fixed=prove_fixed_propagation(material['park'])
        proof=dict(schema=SCHEMA,manifest_sha256=file_hash(manifest),ledger_before_sha256=sha(before),
                   profile_sha256=file_hash(Path(profile)),qualification_sha256=file_hash(Path(qualification)),
                   corrected_code_sha256=fixed,material=material)
        audit=root/'software-predispatch-corrections'/f'{rid}-{sha(before)[:12]}'
        retain(audit/'campaign-before.json',before)
        receipt=audit/'proof.json';retain(receipt,serialized(proof))
        updated.setdefault('software_predispatch_failures',{})[rid]=dict(receipt=str(receipt.relative_to(root)),receipt_sha256=file_hash(receipt))
        created.append(rid)
    validated_software_faults(root,updated)
    if ledger.read_bytes()!=before:raise ValueError('campaign ledger changed during locked correction')
    if created:save(ledger,updated)
    return dict(classified=created,software_faults=sorted(validated_software_faults(root,updated)),physical_fault_cap=state.get('retry_clean_faults'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('manifest','run-root','selector-profile','selector-qualification'):p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--id',action='append',required=True)
    a=p.parse_args();os.umask(0o077)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=classify(a.manifest,a.run_root,a.id,a.selector_profile,a.selector_qualification)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
