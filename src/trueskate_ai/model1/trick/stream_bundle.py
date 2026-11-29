"""Pack bounded chunks into durable remote staging; keep native corpus clips locally."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from .dataset import _pack_one,BUNDLE_KIND,verify_manifest
from trueskate_ai.model1.curved.contract import digest,save_json


def pack_rows(rows,data_root,out,*,upload,chunk=16,jobs=2):
    """upload(paths) must finish successfully before disposable frame arrays are removed.

    Persist progress after each uploaded chunk. Metadata stays local; source clips
    and their original hashes are never deleted here. Interrupted chunks regenerate
    deterministically into this campaign's own remote staging directory.
    """
    if not 1<=chunk<=64 or not 1<=jobs<=4:raise ValueError('bounded packing required')
    out=Path(out);data_root=Path(data_root)
    (out/'frames').mkdir(parents=True,exist_ok=True);(out/'meta').mkdir(exist_ok=True)
    progress=out/'packing.json'
    saved=json.loads(progress.read_text()) if progress.exists() else dict(files={},sources={})
    todo=[]
    for row in rows:
        identity=dict(meta_sha256=row['meta_sha256'],media_sha256=row['media_sha256'])
        if row['id'] in saved['files']:
            if saved['sources'][row['id']]!=identity:raise ValueError('already packed source changed')
        else:todo.append(row)
    for start in range(0,len(todo),chunk):
        group=todo[start:start+chunk]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            entries=list(pool.map(lambda row:_pack_one(data_root,out,row,(128,288)),group))
        paths=[out/e[k] for e in entries for k in ('frames','meta')]
        upload(paths)  # SDK upload completion is required; training rechecks all frame hashes.
        for row,entry in zip(group,entries):
            saved['files'][row['id']]=entry
            saved['sources'][row['id']]=dict(meta_sha256=row['meta_sha256'],media_sha256=row['media_sha256'])
        temporary=progress.with_suffix('.partial');temporary.write_text(json.dumps(saved,indent=2));temporary.replace(progress)
        for entry in entries:(out/entry['frames']).unlink()  # Own reproducible uploaded arrays only.
        print(json.dumps(dict(packed=len(saved['files']),new_total=len(todo),chunk=len(group))),flush=True)
    return saved


def finish(manifest,out,*,upload):
    manifest=verify_manifest(manifest);out=Path(out)
    saved=json.loads((out/'packing.json').read_text())
    expected={r['id'] for r in manifest['samples']}
    if set(saved['files'])!=expected:raise ValueError('packed corpus differs from final balanced manifest')
    for row in manifest['samples']:
        if saved['sources'][row['id']]!={k:row[k] for k in ('meta_sha256','media_sha256')}:
            raise ValueError('source changed after streaming pack')
    save_json(out/'manifest.json',manifest,exclusive=False)
    index=dict(kind=BUNDLE_KIND,manifest_sha256=manifest['sha256'],image_width=128,image_height=288,
               files=saved['files'])
    index['sha256']=digest(index)
    save_json(out/'bundle.json',index,exclusive=False)
    upload([out/'manifest.json',out/'bundle.json'])
    return index
