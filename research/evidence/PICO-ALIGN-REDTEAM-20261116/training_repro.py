import importlib.util,json
from pathlib import Path
import numpy as np
from trueskate_ai.model1 import pico_clips as pc
root=Path('tmp/redteam-training/bundle');(root/'frames').mkdir(parents=True,exist_ok=True);(root/'labels').mkdir(exist_ok=True)
frames=np.zeros((120,pc.IMAGE_HEIGHT,pc.IMAGE_WIDTH,3),np.uint8)
np.save(root/'frames/r.npy',frames)
states=np.zeros((120,2,3),np.float32);states[20:40,0]=[1,.3,.4];pts=np.arange(120)/60
label=root/'labels/r.npz';np.savez(label,states=states,video_s=pts)
entry=dict(recording='r',split='train',starts=[0],frames='frames/r.npy',labels='labels/r.npz')
(root/'bundle.json').write_text(json.dumps(dict(kind=pc.KIND,image_width=pc.IMAGE_WIDTH,image_height=pc.IMAGE_HEIGHT,recordings=[entry])))
old_hash=pc.bundle_hash(root);old_x=pc.PicoClipDataset(root,'train')[0]['xy'][25,0].item()
states[20:40,0,1]=.8;np.savez(label,states=states,video_s=pts)
new_hash=pc.bundle_hash(root);new_x=pc.PicoClipDataset(root,'train')[0]['xy'][25,0].item()
print('changed labels accepted, identity unchanged:',old_hash==new_hash,'target x:',old_x,'->',new_x)
(root/'.menu').touch();print('bundle with .menu still loaded:',len(pc.PicoClipDataset(root,'train')))
# Duplicate recording may span splits; no split invariant checked.
other=dict(entry,split='validation')
index=json.loads((root/'bundle.json').read_text());index['recordings'].append(other);(root/'bundle.json').write_text(json.dumps(index))
print('identical recording and label file accepted in both splits:',len(pc.PicoClipDataset(root,'train')),len(pc.PicoClipDataset(root,'validation')))
# Builder accepts stale files without alignment metadata or collection admission.
spec=importlib.util.spec_from_file_location('builder','scripts/model1/build_pico_bundle.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
source=Path('tmp/redteam-training/soak');source.mkdir(exist_ok=True);np.savez(source/'segment-0001.labels.npz',states=states,video_s=pts);(source/'.menu').touch()
result=b.one((source/'segment-0001.labels.npz',root,60,True));print('builder accepts unversioned labels from marked root:',result['starts'])
