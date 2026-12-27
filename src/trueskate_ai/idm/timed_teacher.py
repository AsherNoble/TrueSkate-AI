"""Three-track inverse model queried on a 2 ms grid between native frames."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .timed_contacts import STEP_US, SPIN_XY


class WeightedGroupNorm(nn.Module):
    """GroupNorm with explicit channel groups and per-channel statistic weights.

    A grown teacher duplicates channels; weighting each copy by 1/copies keeps
    every group's mean and variance exactly those of the narrower model. With
    contiguous equal groups and uniform weights it equals ``nn.GroupNorm``.
    """
    def __init__(self, groups, channels, eps=1e-5):
        super().__init__()
        self.groups, self.eps = groups, eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        size = channels//groups
        self.register_buffer("group", torch.arange(channels).div(max(1,size),rounding_mode="floor").clamp(max=groups-1))
        self.register_buffer("stat_weight", torch.full((channels,), 1/max(1,size)))

    def forward(self, x):
        mix = F.one_hot(self.group,self.groups).to(x.dtype).T*self.stat_weight.to(x.dtype)  # (G,C)
        mean = (x.mean((2,3))@mix.T)[:,self.group,None,None]
        centred = x-mean
        var = ((centred*centred).mean((2,3))@mix.T)[:,self.group,None,None]
        return centred*torch.rsqrt(var+self.eps)*self.weight[:,None,None]+self.bias[:,None,None]


def temporal_block(channels):
    return nn.Sequential(nn.Conv1d(channels,channels,5,padding=2), nn.SiLU(),
                         nn.Conv1d(channels,channels,5,padding=4,dilation=2))


def architecture(config):
    """Model shape from a checkpoint config; v1/v2 configs carry only ``width``."""
    return dict(width=int(config["width"]), extra_temporal=int(config.get("extra_temporal",0)),
                weighted_norm=bool(config.get("weighted_norm",False)))


class TimedTeacher(nn.Module):
    def __init__(self, width=24, extra_temporal=0, weighted_norm=False):
        super().__init__()
        self.width = width
        norm = WeightedGroupNorm if weighted_norm else nn.GroupNorm
        self.encoder = nn.Sequential(
            nn.Conv2d(6, width, 5, stride=2, padding=2), norm(1,width), nn.SiLU(),
            nn.Conv2d(width, 2*width, 3, stride=2, padding=1), norm(2,2*width), nn.SiLU(),
            nn.Conv2d(2*width, 3*width, 3, stride=2, padding=1), norm(3,3*width), nn.SiLU(),
            nn.AdaptiveAvgPool2d((8,4)), nn.Flatten(), nn.Linear(3*width*32,4*width), nn.SiLU())
        self.temporal = temporal_block(4*width)
        # Residual blocks added by growth (timed_growth.py); none in v1/v2.
        self.temporal_extra = nn.ModuleList(temporal_block(4*width) for _ in range(extra_temporal))
        self.query = nn.Sequential(nn.Linear(8*width+2,4*width), nn.SiLU())
        self.occupancy = nn.Linear(4*width,3)
        self.edges = nn.Linear(4*width,6)
        self.offset = nn.Linear(4*width,6)
        self.board_xy = nn.Linear(4*width,4)
        self.board_edge_xy = nn.Linear(4*width,8)
        self.moves = nn.Linear(4*width,4)
        self.move_offset = nn.Linear(4*width,4)
        self.move_xy = nn.Linear(4*width,8)

    @classmethod
    def from_config(cls, config):
        return cls(**architecture(config))

    def forward(self, video, frame_s, query_s):
        b, t, _, h, w = video.shape
        x = video.float()/255
        diff = torch.cat((torch.zeros_like(x[:,:1]),torch.abs(x[:,1:] - x[:,:-1])), dim=1)
        feat = self.encoder(torch.cat([x,diff],dim=2).reshape(b*t,6,h,w)).reshape(b,t,-1)
        feat = feat + self.temporal(feat.transpose(1,2)).transpose(1,2)
        for block in self.temporal_extra:
            feat = feat + block(feat.transpose(1,2)).transpose(1,2)
        right = torch.searchsorted(frame_s.contiguous(), query_s.contiguous()).clamp(1,t-1)
        left = right-1
        rows = torch.arange(b,device=x.device)[:,None]
        dt = frame_s[rows,right]-frame_s[rows,left]
        frac = ((query_s-frame_s[rows,left])/dt).clamp(0,1)
        ctx = self.query(torch.cat([feat[rows,left],feat[rows,right],frac[...,None],dt[...,None]],-1))
        n = query_s.shape[1]
        return dict(level=self.occupancy(ctx), edges=self.edges(ctx).reshape(b,n,3,2),
                    offsets=self.offset(ctx).sigmoid().reshape(b,n,3,2), xy=self.board_xy(ctx).sigmoid().reshape(b,n,2,2),
                    edge_xy=self.board_edge_xy(ctx).sigmoid().reshape(b,n,2,2,2),
                    moves=self.moves(ctx).reshape(b,n,2,2),move_offsets=self.move_offset(ctx).sigmoid().reshape(b,n,2,2),
                    move_xy=self.move_xy(ctx).sigmoid().reshape(b,n,2,2,2))


def _bin_loss(pred, target, index, swap, onoff_weight=1.):
    """Loss of one window split over its query bins; the bins sum to the window's loss."""
    order = [1,0,2] if swap else [0,1,2]
    known = target["known"][index][:,order]
    levels = target["level"][index][:,order]
    edges = target["edges"][index][:,order]
    def masked(value, mask):
        # Swapping tracks inside a bin leaves mask.sum() unchanged, so bins with
        # different finger assignments still add up to one correctly scaled loss.
        mask = mask.expand_as(value)
        return (value*mask).flatten(1).sum(1)/mask.sum().clamp(min=1)
    event_weight = torch.tensor(24.,device=edges.device)
    occupancy_known=known & target["level_known"][index][:,order]
    # Contact on/off: occupancy plus touch-down/lift edges (``onoff_weight`` scales both).
    loss = onoff_weight*masked(F.binary_cross_entropy_with_logits(pred["level"][index],levels,reduction="none"),occupancy_known)
    loss += onoff_weight*masked(F.binary_cross_entropy_with_logits(pred["edges"][index],target["soft_edges"][index][:,order],
                   reduction="none",pos_weight=event_weight),known[...,None])
    position_in_cell=pred["offsets"][index]
    outside=F.relu(target["edge_lower"][index][:,order]-position_in_cell)+F.relu(position_in_cell-target["edge_upper"][index][:,order])
    loss += masked(outside,known[...,None] & edges.bool())
    board = order[:2]
    xy=pred["xy"][index]
    outside_xy=F.relu(target["xy_lower"][index][:,board]-xy)+F.relu(xy-target["xy_upper"][index][:,board])
    pos_err = F.smooth_l1_loss(outside_xy/.03,torch.zeros_like(xy),reduction="none")
    loss += masked(pos_err,(occupancy_known[:,:2] & levels[:,:2].bool())[...,None])
    end_err = F.smooth_l1_loss(pred["edge_xy"][index]/.03,target["edge_xy"][index][:,board]/.03,reduction="none")
    loss += masked(end_err,(known[:,:2,None] & edges[:,:2].bool())[...,None])
    if "moves" not in pred:  # the video network reads paths from positions alone
        return loss
    moves=target["moves"][index][:,board]
    move_known=known[:,:2,None] & target["move_known"][index][:,board]
    move_mask=known[:,:2,None] & target["move_identified"][index][:,board]
    loss+=masked(F.binary_cross_entropy_with_logits(pred["moves"][index],moves,reduction="none"),move_known)
    move_position=pred["move_offsets"][index]
    outside_move=(F.relu(target["move_lower"][index][:,board]-move_position)
                  +F.relu(move_position-target["move_upper"][index][:,board]))
    loss+=masked(outside_move,move_mask)
    move_error=F.smooth_l1_loss(pred["move_xy"][index]/.03,target["move_xy"][index][:,board]/.03,reduction="none")
    return loss+masked(move_error,move_mask[...,None])


def loss_function(pred, target, onoff_weight=1.):
    """Window loss. A known finger must be right; an undefined one may be either.

    With finger labels, every group of overlapping touches is judged on its own.
    Without them (v1-v3 bundles), one flag still covers the whole window.
    """
    losses = []
    for i, role in enumerate(target["roles"]):
        same = _bin_loss(pred,target,i,False,onoff_weight)
        if "finger_span" in target:
            span, free = target["finger_span"][i], target["finger_free"][i]
            other = _bin_loss(pred,target,i,True,onoff_weight)
            zero = same.new_zeros(int(span.max())+1)
            per_span = [zero.index_add(0,span,torch.where(free,bins,same)) for bins in (same,other)]
            losses.append(torch.minimum(*per_span).sum())
        elif role.any():
            losses.append(same.sum())
        else:
            # Anatomy-free examples supervise consistent tracks across a window.
            losses.append(torch.minimum(same.sum(),_bin_loss(pred,target,i,True,onoff_weight).sum()))
    return torch.stack(losses).mean()


def decode(pred, query_us, path="held", path_step=.01):
    """Recover event times, held positions, and between-query pulses from one sequence.

    ``path="held"`` reads a board contact's path from the per-bin held-position
    head, adding a sample at a bin whenever it has moved ``path_step`` from the
    last sample. Up to v2 the move head never saw a positive target (every
    measured sample's clock interval spans more than one 2 ms bin, so
    ``query_targets`` masked it), so ``path="moves"`` yields almost no paths
    from a trained model; it remains for exact target round trips.
    """
    if path not in ("held", "moves"):
        raise ValueError("unknown path decoding")
    q = np.asarray(query_us, dtype=np.int64)
    contacts = []
    if len(q) < 2:
        return contacts
    for k in range(3):
        occupied = pred["level"][:,k] > 0
        changes = np.diff(np.r_[False, occupied, False].astype(int))
        spans = list(zip(np.flatnonzero(changes==1), np.flatnonzero(changes==-1)))
        events = []
        for kind in range(2):
            score = pred["edges"][:,k,kind]
            # One prediction for a peak wider than a single query.
            peaks = np.where((score>0)&(score>=np.r_[-np.inf,score[:-1]])&(score>np.r_[score[1:],-np.inf]))[0]
            events.append({int(i): int(q[i])+min(STEP_US-1,round(float(pred["offsets"][i,k,kind])*STEP_US)) for i in peaks})
        def near(kind, start, stop):
            candidates = [i for i in range(start,stop) if i in events[kind]]
            return max(candidates,key=lambda i: pred["edges"][i,k,kind]) if candidates else None
        def save(down, up, first, stop, d_idx, u_idx):
            if up <= down:
                return
            xy = SPIN_XY if k==2 else pred["edge_xy"][d_idx,k,0] if d_idx is not None else pred["xy"][first,k]
            pts = [[int(down),*map(float,xy)]]
            if k<2:
                # USB completion phase can move two consecutive changed positions
                # into one video-clock bin. Preserve each timestamp independently.
                moves=[]
                if path=="held":
                    last=np.asarray(xy,float)
                    for i in range(first,min(len(q),stop)):
                        t=int(q[i])
                        if down<t<up and np.linalg.norm(pred["xy"][i,k]-last)>=path_step:
                            last=np.asarray(pred["xy"][i,k],float)
                            moves.append((t,last))
                for i in (range(max(0,first-1),min(len(q),stop+1)) if path=="moves" else ()):
                    for lane in np.flatnonzero(pred["moves"][i,k]>0):
                        t=int(q[i])+min(STEP_US-1,round(float(pred["move_offsets"][i,k,lane])*STEP_US))
                        if down<t<up:
                            moves.append((t,pred["move_xy"][i,k,lane]))
                for t,xy in sorted(moves,key=lambda row:row[0]):
                    if t>pts[-1][0]:
                        pts.append([t,*map(float,xy)])
            lift = SPIN_XY if k==2 else pred["edge_xy"][u_idx,k,1] if u_idx is not None else pts[-1][1:]
            contacts.append(dict(track=k,down_us=int(down),up_us=int(up),samples=pts,lift_xy=list(map(float,lift))))
        used = set()
        for a,b in spans:
            d = near(0,a-1,a+1)
            u = near(1,b-1,b+1)
            if (a==0 and d is None) or (b==len(q) and u is None):
                continue  # uncovered source boundary
            down = events[0][d] if d is not None else int(q[a])
            up = events[1][u] if u is not None else int(q[b])
            save(down,up,a,b,d,u)
            used.update(i for i in (d,u) if i is not None)
        for i in events[0].keys() & events[1].keys() - used:
            if not occupied[i]:
                save(events[0][i],events[1][i],i,i,i,i)
    # A one-step dip can put a touch-down before the lift it follows; one finger cannot do both.
    kept, lifted = [], {}
    for c in sorted(contacts,key=lambda c:(c["down_us"],c["track"])):
        down = max(c["down_us"],lifted.get(c["track"],-1)+1)
        if down != c["down_us"]:
            if c["up_us"] <= down:
                continue
            c = dict(c,down_us=down,samples=[[down,*c["samples"][0][1:]],*(s for s in c["samples"][1:] if s[0]>down)])
        lifted[c["track"]] = c["up_us"]
        kept.append(c)
    return sorted(kept,key=lambda c:(c["down_us"],c["track"]))
