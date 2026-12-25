"""Locate gameplay from the rig's foreground evidence, independently of image-pair fitting."""
import json
import math
import uuid

import cv2
import numpy as np

from ..acquisition_clock import digest, load
from ..clock_envelope import fit, phone_exchanges


def _bt709_screenshot(path):
    """Match tagged 8-bit sRGB samples to the movie's full-range BT.709 Y' plane."""
    from PIL import Image
    with Image.open(path) as image:
        if (image.format!='PNG' or image.mode!='RGB' or image.info.get('srgb') not in range(4)
                or 'icc_profile' in image.info or 'transparency' in image.info or image.n_frames!=1
                or image.getexif().get(274,1)!=1):
            raise ValueError('expected an upright, tagged sRGB game screenshot')
        with path.open('rb') as src:
            header=src.read(26)
        if header[12:16]!=b'IHDR' or header[24:26]!=bytes((8,2)):
            raise ValueError('expected 8-bit RGB PNG')
        rgb=np.asarray(image,dtype=np.uint32)
    # Fixed coefficients from ITU-R BT.709, rounded to the nearest byte.
    # No fitted shift, contrast normalization or choice between conversions.
    return ((2126*rgb[:,:,0]+7152*rgb[:,:,1]+722*rgb[:,:,2]+5000)//10000).astype(np.uint8)


def _shot_cells(path, expected_sha, begin, end, *, bt709=False):
    if digest(path) != expected_sha or not (math.isfinite(begin+end) and begin < end):
        raise ValueError('game screenshot content or request interval differs')
    gray = _bt709_screenshot(path) if bt709 else cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or abs(gray.shape[0]/gray.shape[1]-896/414)>.02:
        raise ValueError('invalid game screenshot')
    h,w = gray.shape
    xs = (w*(.08+.84*(np.arange(80)+.5)/80)).astype(int)
    ys = (h*(.18+.70*(np.arange(128)+.5)/128)).astype(int)
    return ((gray[np.ix_(ys,xs)].reshape(32,4,20,4).sum(axis=(1,3))+8)//16).ravel()


def _shot_seen(path, expected_sha, host_times, grids, begin, end, *, bt709=False):
    cells=_shot_cells(path,expected_sha,begin,end,bt709=bt709)
    # At request entry, the previously presented image can still be on screen.
    # This extra refresh is only for identifying the scene, never for timing a label.
    selected = grids[(host_times[:,1]>=begin-.020)&(host_times[:,0]<=end)]
    if not len(selected) or np.min(np.abs(selected.astype(float)-cells).mean(axis=1))>4:
        raise ValueError('authenticated game screenshot was not seen in the same native recording')


class CandidateScopeCache:
    """Per-proof reuse only: unchanged inputs and exactly the same pixel distances."""
    def __init__(self, folder,run,uid,grids,*,bt709=False):
        self.identity=(folder,run,uid)
        self.bt709=bt709
        self.grids=grids
        self.files={}
        self.distances={}
        self.shot_cells={}
        self.collect_only=False
        self.pending_indices=set()
        self.clock=None
        self.coast_verified=False

    def watch(self,path):
        if path not in self.files:
            self.files[path]=digest(path)

    def verify_unchanged(self):
        if any(digest(path)!=expected for path,expected in self.files.items()):
            raise ValueError('foreground scope evidence changed during phase search')

    def shot_seen(self,path,expected_sha,host_times,begin,end):
        self.watch(path)
        key=(path,expected_sha,begin,end)
        mask=(host_times[:,1]>=begin-.020)&(host_times[:,0]<=end)
        if hasattr(self.grids,'prefetch'):
            if key not in self.shot_cells:
                self.shot_cells[key]=_shot_cells(path,expected_sha,begin,end,bt709=self.bt709)
            if not np.any(mask):
                raise ValueError('authenticated game screenshot was not seen in the same native recording')
            if self.collect_only:
                # This prepass only determines requested native indices. Its
                # provisional scope result is discarded; it never qualifies
                # a candidate without a subsequent actual pixel comparison.
                self.pending_indices.update(map(int,np.flatnonzero(mask)))
                return
            selected=self.grids[mask]
            if np.min(np.abs(selected.astype(float)-self.shot_cells[key]).mean(axis=1))>4:
                raise ValueError('authenticated game screenshot was not seen in the same native recording')
            return
        if key not in self.distances:
            cells=_shot_cells(path,expected_sha,begin,end,bt709=self.bt709)
            # Each row uses the same subtraction, abs and mean as _shot_seen.
            # The original selected-row reduction is a subset of these rows.
            self.distances[key]=np.abs(self.grids.astype(float)-cells).mean(axis=1)
        selected=self.distances[key][mask]
        if not len(selected) or np.min(selected)>4:
            raise ValueError('authenticated game screenshot was not seen in the same native recording')


def game_frame_bounds(folder, run, uid, pts, grids, native_model, *, coast_anchors=None, stock_anchors=None, anchor_profile=None, candidate_cache=None,bt709=False):
    from record_pico_kickflips import GAME
    exchanges = folder/'phone-clock.jsonl'
    if candidate_cache is not None:
        if (candidate_cache.identity!=(folder,run,uid) or candidate_cache.grids is not grids
                or candidate_cache.bt709!=bt709):
            raise ValueError('candidate scope cache belongs to another recording')
        candidate_cache.watch(exchanges)
    clock=candidate_cache.clock if candidate_cache is not None else None
    if clock is None:
        replies = list(map(json.loads,exchanges.read_text().splitlines()))
        if (not replies or any(r.get('run')!=run for r in replies)
                or {r['stage'] for r in replies if not r.get('timeout')}!={'opening','closing'}):
            raise ValueError('game scene scope requires both same-run phone clock exchanges')
        clock = fit(phone_exchanges(exchanges))
        if clock.metrics['heldout_centerline_max_violation_ms']>.01:
            raise ValueError('game scene clock failed held-out exchanges')
        if candidate_cache is not None:
            candidate_cache.clock=clock
    phone_times = native_model['phone_origin_s']+(pts-native_model['native_origin_s'])*native_model['phone_seconds_per_video_second']
    pad = native_model['heldout_max_absolute_ms']/1000
    if candidate_cache is not None and hasattr(clock,'bounds_many'):
        host_times=np.column_stack((clock.bounds_many(phone_times-pad)[:,0],
                                    clock.bounds_many(phone_times+pad)[:,1]))
    else:
        host_times = np.array([(clock.bounds(t-pad)[0],clock.bounds(t+pad)[1]) for t in phone_times])
    coast = folder/'game-coast.json'
    if coast.is_file():
        if stock_anchors is not None:
            raise ValueError('raw stock fallback cannot use diagnostic coast evidence')
        if candidate_cache is not None:
            candidate_cache.watch(coast)
        evidence = load(coast)
        if (evidence['run']!=run or uuid.UUID(evidence['recording_uuid'])!=uuid.UUID(uid)
                or evidence['game']!=GAME):
            raise ValueError('game coast belongs to a different recording, helper or app')
        from .game_coast import verify_diagnostic_pushes
        if candidate_cache is None or not candidate_cache.coast_verified:
            if candidate_cache is not None and 'diagnostic_pushes' in evidence:
                for i,row in enumerate(evidence['diagnostic_pushes'],1):
                    for name in ('push-intent.json','push-response.json','before-push.png'):
                        candidate_cache.watch(folder/f'coast-push-{i:02d}'/name)
                    if 'guard_checks_host_s' in row:
                        candidate_cache.watch(folder/f'coast-push-{i:02d}'/'post-guard.json')
                for name in ('push-intent.json','push-response.json','before-dispatch.png'):
                    candidate_cache.watch(folder/name)
            verify_diagnostic_pushes(folder,evidence)
            if candidate_cache is not None:
                candidate_cache.coast_verified=True
        shots = []
        for phase in ('opening','closing'):
            row=evidence[phase]
            if row['image']!=f'game-coast-{phase}.png':
                raise ValueError('unexpected game screenshot path')
            shots.append((folder/row['image'],row['sha256'],row['host_begin_s'],row['host_end_s']))
        start,end = shots[0][3],shots[1][2]
        times=np.asarray([start,*evidence['checks'],end])
        if (not evidence['checks'] or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
                or max(np.diff(times))>2.6):
            raise ValueError('continuous foreground-game checks are missing')
    else:
        if coast_anchors is not None:
            raise ValueError('raw layout fallback requires authenticated diagnostic game coast')
        if candidate_cache is not None:
            candidate_cache.watch(folder/'events.jsonl')
            candidate_cache.watch(folder/'scene.json')
        events = list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()))
        def one(kind):
            rows=[r for r in events if r['event']==kind and (kind!='dispatch-scene' or r.get('verified') is True)]
            if len(rows)!=1:
                raise ValueError('missing same-recording game scope evidence for '+kind)
            return rows[0]
        start_recording=one('start-confirmed')
        if uuid.UUID(start_recording['uuid'])!=uuid.UUID(uid):
            raise ValueError('game event recording identity mismatch')
        proof=one('dispatch-scene')
        shot=folder/'before-dispatch.png'
        if proof['screenshot']!=shot.name:
            raise ValueError('unexpected dispatch screenshot')
        reference=load(folder/'scene.json')['before_dispatch']['park']
        shots=[(shot,reference['screenshot_sha256'],proof['request_start_host_s'],proof['reply_end_host_s'])]
        start,end=one('player-started')['host_s'],one('board-disarmed')['host_s']
        if start < shots[0][3] or start_recording['host_s'] > shots[0][2]:
            raise ValueError('game scope is outside the guarded dispatch')
        if stock_anchors is not None:
            # Opening marks.opening() waits for True Skate foreground and a
            # settling delay. Neither the previous pre-switch push nor helper
            # transitions may provide a raw stock anchor. Only the known
            # guarded reset/dispatch operations may intervene before disarm.
            ready,reentry,settled,foreground=(one(kind) for kind in ('opening-helper-ready',
                'game-reentry-begin','game-activation-settled','game-reentry-foreground'))
            if any(uuid.UUID(row['recording_uuid'])!=uuid.UUID(uid) for row in (ready,reentry,foreground)):
                raise ValueError('raw stock re-entry recording identity mismatch')
            bracket=[start_recording['host_s'],ready['host_s'],reentry['host_s'],settled['host_s'],
                     foreground['host_s'],shots[0][2],shots[0][3],start,end]
            if not np.isfinite(bracket).all() or not all(a<b for a,b in zip(bracket,bracket[1:])):
                raise ValueError('raw stock re-entry or dispatch bracket is out of order')
            opening_begin=foreground['host_s']
            permitted={'cadence-reset-intent','cadence-reset-acknowledged','cadence-reset-reply-lost','cadence-reset-not-needed',
                       'dispatch-scene','player-started','board-disarmed'}
            # Require event ordering as emitted by the collector, not merely
            # timestamps sorted after the fact. An intervening switch, failure
            # or new activation cannot be silently ignored.
            observed=[]
            for row in events[events.index(foreground)+1:events.index(one('board-disarmed'))+1]:
                if (row['event'] not in permitted or
                        ('recording_uuid' in row and uuid.UUID(row['recording_uuid'])!=uuid.UUID(uid))):
                    raise ValueError('unexpected intervening event in raw stock foreground bracket')
                observed.append(row['host_s'])
            if (not observed or observed[-1]!=end or not np.isfinite(observed).all()
                    or not all(a<b for a,b in zip([opening_begin,*observed],observed))):
                raise ValueError('raw stock foreground events are out of order')
    if not math.isfinite(start+end) or not start < end:
        raise ValueError('invalid foreground game interval')
    for path,sha,begin,finish in shots:
        if candidate_cache is None:
            _shot_seen(path,sha,host_times,grids,begin,finish,bt709=bt709)
        else:
            candidate_cache.shot_seen(path,sha,host_times,begin,finish)
    if coast_anchors is not None or stock_anchors is not None:
        # Raw moving anchors must have both complete uncertainty intervals
        # within the acknowledged gameplay bracket. The diagnostic opening
        # screenshot was itself foreground-bracketed; stock starts after the
        # acknowledged re-entry, never at the earlier pre-switch push. Neither
        # option can widen the normal label/game interval below.
        anchors=coast_anchors if coast_anchors is not None else stock_anchors
        kind='diagnostic' if coast_anchors is not None else 'stock'
        if anchor_profile=='single-hold-bookends':
            if stock_anchors is None or len(anchors)!=1:
                raise ValueError('single held swap with independent bookends requires stock scope')
        elif anchor_profile=='marker-confirmed':
            # Helper marker bookends chose the phase; two separate holds confirm it.
            if (stock_anchors is None or len(anchors)<2 or len({a['game_index'] for a in anchors})!=len(anchors)
                    or len({a['native_frame'] for a in anchors})!=len(anchors)):
                raise ValueError('marker-confirmed phase requires two distinct stock hold anchors')
        elif anchor_profile=='equal-elapsed-pair':
            if (len(anchors)!=2 or len({a['refreshes'] for a in anchors})!=1
                    or len({a['game_index'] for a in anchors})!=2
                    or len({a['native_frame'] for a in anchors})!=2):
                raise ValueError(f'raw {kind} match lacks unique equal-duration elapsed pair')
        elif anchor_profile=='irregular-spacing':
            from ..frame_witness.cadence_pixels import irregular_anchor_pattern
            if not irregular_anchor_pattern(anchors):
                raise ValueError('raw stock match lacks distinctive irregular anchor pattern')
        elif anchor_profile is not None or len({row['refreshes'] for row in anchors})<2:
            raise ValueError(f'raw {kind} match lacks distinct refresh-duration anchors')
        if coast_anchors is not None:
            opening_begin=shots[0][2]
        for anchor in anchors:
            k=anchor['native_frame']
            if (type(k) is not int or not 0<=k<len(pts)-1
                    or any(host_times[i,0]<opening_begin or host_times[i,1]>end
                           or phone_times[i]-pad<clock.support[0] or phone_times[i]+pad>clock.support[1]
                           for i in (k,k+1))):
                raise ValueError(f'raw display anchor endpoints exceed authenticated {kind} foreground bracket')
    inside = np.flatnonzero((host_times[:,0]>=start)&(host_times[:,1]<=end)&
                            (phone_times-pad>=clock.support[0])&(phone_times+pad<=clock.support[1]))
    if len(inside)<3:
        raise ValueError('no verified foreground game frames inside measured phone clock support')
    return int(inside[0]),int(inside[-1])
