"""Stage bounded corpus chunks on Modal without filling the laptop disk."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
STAGING='command-recovery-stage-20261027'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--assignment',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--ledger',type=Path)
    args=p.parse_args()
    from trueskate_ai.model1.trick.dataset import clip_rows
    from trueskate_ai.model1.trick.stream_bundle import pack_rows,finish
    from trueskate_ai.model1.curved.contract import digest
    import modal
    volume=modal.Volume.from_name('trueskate-trick-model1')
    def upload(paths):
        with volume.batch_upload(force=True) as batch:
            for path in paths:batch.put_file(str(path),'/' + STAGING+'/'+str(path.relative_to(args.out)))
    plan=json.loads(args.assignment.read_text())['sessions']
    rows=[]
    for session in plan:
        root=args.corpus/session['root']
        if not any((root/'recordings').glob('*/run-*/meta.json')):continue
        if any(not (p.parent/'admission.json').exists() for p in (root/'recordings').glob('*/execution.json')):continue
        candidates,_=clip_rows(args.corpus,[session['root']])
        if len(candidates)<session['quota']:continue  # A partial session must finish before its selection is packed.
        for row in candidates[:session['quota']]:
            meta=json.loads((args.corpus/row['sample_dir']/'meta.json').read_text())
            row.update(session=session['session'],split=session['split'],campaign=True,group=session['session'],
                       realization_id=digest([dict(payload=g['payload_sha256']) for g in meta['strokes']]))
            rows.append(row)
    saved=pack_rows(rows,args.corpus,args.out,upload=upload)
    if not args.manifest:
        print(json.dumps(dict(staged=len(saved['files']))));return
    manifest=json.loads(args.manifest.read_text())
    index=finish(manifest,args.out,upload=upload)
    if not args.ledger:p.error('finalization requires the campaign ledger')
    from trueskate_ai.model1.trick.campaign import Ledger
    Ledger(args.ledger).reserve('bundle-finalize','overhead',.05)
    app=modal.App('trueskate-command-bundle-finalize')
    @app.function(image=modal.Image.debian_slim(python_version='3.11'),cpu=.25,memory=256,
                  timeout=60,serialized=True,retries=0,max_containers=1,volumes={'/data':volume})
    def finalize(identity):
        from pathlib import Path
        import json,os
        source=Path('/data')/STAGING;target=Path('/data')/identity
        if target.exists():
            if json.loads((target/'bundle.json').read_text())['sha256']!=identity:raise ValueError('target differs')
            return identity
        if json.loads((source/'bundle.json').read_text())['sha256']!=identity:raise ValueError('staging differs')
        os.rename(source,target);volume.commit();return identity
    with modal.enable_output(),app.run():print(finalize.remote(index['sha256']))


if __name__=='__main__':main()
