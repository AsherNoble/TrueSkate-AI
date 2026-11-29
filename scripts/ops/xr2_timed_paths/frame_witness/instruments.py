"""Diagnostic outer intervals for a stock game screenshot using the existing paired developer service."""
import json
import math
from pathlib import Path
import subprocess
import uuid

from collect_timed_pico_capture import file_hash, save
from record_pico_kickflips import GAME, http
from xr2_timed_paths.game_witness import clock_regions, fit_bookends, image_matches
from xr2_touch_timeline.capture_utils import is_timeline_helper

from .capture import Witnesses


class InstrumentsWitnesses:
    def __init__(self, args, rsd, uid, run):
        self.folder,self.rsd,self.run = args.out,rsd,run
        self.python,self.device_id = args.tunnel_python,args.device_id_file
        self.uid = str(uuid.UUID(uid))
        self.shots = []
        self.schema = 'xr2-instruments-screenshot-outer-brackets-v1'

    def collect(self,phone,stage,bundle,count=8):
        app = 'game' if stage=='game' else 'helper'
        if (stage not in ('opening','game','closing') or not 1<=count<=8
                or (bundle != GAME if app=='game' else not is_timeline_helper(bundle))):
            raise ValueError('unexpected foreground app, stage or count')
        def verify():
            active = http(phone+'/wda/video',timeout=2)['value']
            if (not active or str(uuid.UUID(active['uuid'])) != self.uid
                    or http(phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId'] != bundle):
                raise RuntimeError('foreground or native recording changed during the Instruments burst')
        verify()
        target=self.folder/('instrument-images-'+stage)
        cmd=[self.python,str(Path(__file__).with_name('dvt_burst.py')),'--rsd',*map(str,self.rsd),
             '--device-id-file',self.device_id,'--out',str(target),'--count',str(count)]
        done=subprocess.run(cmd,capture_output=True,text=True,timeout=16)
        (self.folder/('instrument-'+stage+'.log')).write_text(done.stderr)
        done.check_returncode()
        verify()
        raw=json.loads(done.stdout.strip().splitlines()[-1])
        if not 1<=len(raw)<=count:
            raise ValueError('unexpected screenshot burst length')
        last=self.shots[-1]['end_uptime_s'] if self.shots else 0
        stage_rows=[]
        for i,row in enumerate(raw):
            name=f'{i:02d}.image'
            if row['path']!=name or file_hash(target/name)!=row['sha256']:
                raise ValueError('raw device screenshot path or content changed')
            lo,hi=row['before'],row['after']
            times=[]
            for t in (lo,hi):
                if any(type(t[k]) is not int or t[k]<=0 for k in ('ticks','numer','denom')):
                    raise ValueError('invalid raw Mach clock')
                times.append(t['ticks']*t['numer']/t['denom']/1e9)
            if (not all(math.isfinite(t) for t in times) or not 0<times[0]<times[1]
                    or times[0]<last or lo['numer']!=hi['numer'] or lo['denom']!=hi['denom']):
                raise ValueError('invalid device interval or changed timebase')
            last=times[1]
            stage_rows.append(dict(row,path=str((target/name).relative_to(self.folder)),app=app,
                                   stage=stage,start_uptime_s=times[0],end_uptime_s=times[1]))
        self.shots.extend(stage_rows)
        save(self.folder/'instruments-frame-witnesses.json',dict(schema=self.schema,run=self.run,
             recording_uuid=self.uid,clock='device-mach-absolute',capture='Instruments.takeScreenshot',
             shots=self.shots))

    timing = Witnesses.timing


def compare(folder, max_time_us=5000):
    import cv2
    import numpy as np
    from trueskate_ai.collection.native_video import native_frames
    from xr2_timed_paths.acquisition_clock import load,marker_id
    manifest=load(folder/'instruments-frame-witnesses.json')
    wire=load(folder/'marker-bookends.json')
    if str(uuid.UUID(manifest['recording_uuid']))!=str(uuid.UUID(wire['recording_uuid'])) or manifest['run']!=wire['run']:
        raise ValueError('different native record or marker process')
    report,(pts,_,opening,closing,_)=fit_bookends(folder,max_time_us)
    frames=np.stack([f.reformat(width=48,height=96,format='rgb24',interpolation='AREA').to_ndarray()
                     for _,f in native_frames(folder/'native.mp4')])
    summaries=[]
    matched=[]
    for row in manifest['shots']:
        stage=row['stage']
        path=(folder/row['path']).resolve()
        if not path.is_relative_to(folder.resolve()) or file_hash(path)!=row['sha256']:
            raise ValueError('instrument screenshot changed')
        img=cv2.imread(str(path))
        if img is None:
            raise ValueError('invalid Instruments screenshot pixels')
        lo,hi=row['start_uptime_s'],row['end_uptime_s']
        result=dict(stage=stage,width_ms=1000*(hi-lo))
        if stage=='game':
            query=cv2.cvtColor(cv2.resize(img,(48,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            frame=image_matches(frames,query)
            if frame is not None and opening[-1][0]<frame<closing[0][0]:
                matched.append((frame,lo,hi))
                result['unique_game_frame']=frame
        else:
            query=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(200,432),interpolation=cv2.INTER_AREA)
            code=marker_id(query)
            spans={(f[3],f[4]) for f in (opening if stage=='opening' else closing) if f[2]==code}
            result.update(marker_code=code,spans=len(spans),
                          overlaps=any(a<=hi and lo<b for a,b in spans),
                          contained=any(a<=lo<=hi<b for a,b in spans))
        summaries.append(result)
    edges,regions=clock_regions(pts,matched,report['marker_fit'],max_time_us)
    return dict(marker_fit=report['marker_fit'],comparisons=summaries,unique_game_images=len(matched),
                adjacent_game_transitions=edges,candidate_regions=regions,
                interpretation='Mach samples surround separate screenshot service calls. The outer '
                               'interval includes Wi-Fi transit. Diagnostic only.')
