"""Scene-conditioned mixture: one latent candidate explains the WHOLE episode."""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from trueskate_ai.model2.frame_encoder import FrameEncoder
from trueskate_ai.sim.timed_waypoints import TimedWaypoints
from .sequence import Gesture, Sequence
from .observation import FRAME_COUNT, HEIGHT, WIDTH

CHECKPOINT_SCHEMA = "scene_policy_v2"
ACTION_CHECKPOINT_SCHEMA = "scene_policy_v3"
PLAN_CHECKPOINT_SCHEMA = "scene_policy_v4"


@dataclass(frozen=True)
class Config:
    max_gestures: int
    max_segments: int
    candidates: int = 8
    width: int = 128
    layers: int = 2
    coordinate_scale: float = .02
    timing_scale_s: float = .05
    timing_mode: str = "onset_interval"
    action_gate: bool = False
    timed_plan: bool = False

    def __post_init__(self):
        if self.timed_plan and (self.action_gate or self.timing_mode != "onset_interval"):
            raise ValueError("timed plans use joint counts and onset intervals without an action gate")
        if self.max_gestures < 1 or not 1 <= self.max_segments <= 14:
            raise ValueError("positive corpus capacity; timed paths support at most 14 segments")
        if self.candidates != 8 or (self.width, self.layers) not in ((128, 2), (64, 1)):
            raise ValueError("use the approved eight-head architecture or its latency fallback")
        if self.coordinate_scale <= 0 or self.timing_scale_s <= 0:
            raise ValueError("positive likelihood scales required")
        if self.timing_mode not in ("onset_interval", "end_gap"):
            raise ValueError("unknown timing parameterization")


class Policy(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, k, g, s = cfg.width, cfg.candidates, cfg.max_gestures, cfg.max_segments
        self.frame_encoder = FrameEncoder(3, d)
        self.position = nn.Parameter(torch.randn(1, FRAME_COUNT+1, d)*.02)
        self.query = nn.Parameter(torch.randn(1, 1, d)*.02)
        layer = nn.TransformerEncoderLayer(d, 4, d*4, dropout=.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.mixture = nn.Linear(d, k)
        self.count = nn.Linear(d, k*(g+int(cfg.timed_plan)))
        self.delay = nn.Linear(d, k) if cfg.timed_plan else None
        self.segments = nn.Linear(d, k*g*s)
        self.moving = nn.Linear(d, k*g*s)
        self.coordinates = nn.Linear(d, k*g*(s+1)*2)
        self.duration = nn.Linear(d, k*g*s)
        self.gaps = nn.Linear(d, k*max(0, g-1)) if g > 1 else None
        self.action_gate = nn.Linear(d, 1) if cfg.action_gate else None
        nn.init.constant_(self.duration.bias, -2.3)  # ~96 ms; train in seconds

    def forward(self, frames):
        if frames.shape[1:] != (FRAME_COUNT, 3, HEIGHT, WIDTH):
            raise ValueError("expected six RGB frames at 207×448")
        b = len(frames)
        k, g, s = self.cfg.candidates, self.cfg.max_gestures, self.cfg.max_segments
        tokens = self.frame_encoder(frames.flatten(0, 1)).reshape(b, FRAME_COUNT, -1)
        tokens = torch.cat((tokens, self.query.expand(b, -1, -1)), 1)+self.position
        scene = self.readout(self.encoder(tokens)[:, -1])
        return self.predict_scene(scene)

    def predict_scene(self, scene):
        """Same heads on cached frozen scene features; checkpoint layout is unchanged."""
        if scene.ndim!=2 or scene.shape[1]!=self.cfg.width:
            raise ValueError('invalid cached scene features')
        b=len(scene)
        k,g,s=self.cfg.candidates,self.cfg.max_gestures,self.cfg.max_segments
        gaps = self.gaps(scene).reshape(b, k, g-1) if g > 1 else scene.new_empty(b, k, 0)
        if self.cfg.timing_mode == "onset_interval":
            gaps = F.softplus(gaps)
        prediction = dict(mixture=self.mixture(scene), count=self.count(scene).reshape(b, k, g+int(self.cfg.timed_plan)),
                          segments=self.segments(scene).reshape(b, k, g, s),
                          moving=self.moving(scene).reshape(b, k, g, s),
                          coordinates=self.coordinates(scene).reshape(b, k, g, s+1, 2).sigmoid(),
                          duration=F.softplus(self.duration(scene).reshape(b, k, g, s))+.001,
                          gaps=gaps)
        if self.delay is not None:
            prediction["delay"] = self.delay(scene).sigmoid()*.5
        if self.action_gate is not None:
            # One scene-level logit, separate from the per-candidate sequence outputs.
            prediction["act_logit"] = self.action_gate(scene).squeeze(-1)
        return prediction


def encode(sequence, cfg):
    """Padded native-unit targets. Motion is discrete so holds remain exact repeats."""
    from .plan import Plan
    plan = sequence if isinstance(sequence, Plan) else None
    if cfg.timed_plan and plan is None:
        raise ValueError("timed policy requires a complete plan target")
    sequence = plan.sequence if plan is not None else sequence
    gestures = sequence.gestures if sequence is not None else ()
    g, s = cfg.max_gestures, cfg.max_segments
    if len(gestures) > g:
        raise ValueError("sequence exceeds checkpoint gesture capacity; never truncate")
    target = dict(count=np.array(len(gestures)-(0 if cfg.timed_plan else 1), dtype=np.int64),
                  segments=np.zeros(g, np.int64), moving=np.zeros((g, s), np.float32),
                  coordinates=np.zeros((g, s+1, 2), np.float32), duration=np.zeros((g, s), np.float32),
                  gaps=np.zeros(max(0, g-1), np.float32), gesture_mask=np.zeros(g, bool),
                  segment_mask=np.zeros((g, s), bool), coordinate_mask=np.zeros((g, s+1), bool))
    if cfg.timed_plan:
        target["delay"] = np.array(plan.delay_ms/1000, np.float32)
    for i, gesture in enumerate(gestures):
        path = gesture.path
        n = len(path.points)-1
        if n > s:
            raise ValueError("path exceeds checkpoint segment capacity; never simplify")
        target["segments"][i] = n-1
        target["gesture_mask"][i] = True
        target["segment_mask"][i, :n] = True
        target["coordinates"][i, :n+1] = path.points
        moving = [a != b for a, b in zip(path.points, path.points[1:])]
        target["moving"][i, :n] = moving
        target["coordinate_mask"][i, :n+1] = [True, *moving]
        target["duration"][i, :n] = np.diff(path.times_ms)/1000
        if i:
            prev = sequence.gestures[i-1]
            interval = gesture.onset_ms-prev.onset_ms
            target["gaps"][i-1] = (interval if cfg.timing_mode == "onset_interval" else
                                    interval-prev.path.times_ms[-1])/1000
    return {key: torch.from_numpy(value) for key, value in target.items()}


@torch.no_grad()
def initialize_from_sequences(model, sequences):
    """Seed complete candidates from training episodes, without names or validation.

    Deterministic farthest-first selection covers different whole trajectories and
    structures. Each head begins as one intact episode; the joint objective still
    trains every parameter normally. This is initialization, not a replay lookup.
    """
    from .sequence import compile_sequence
    sequences = list(sequences)
    if not sequences:
        raise ValueError("nonempty training sequences required")
    cfg = model.cfg
    if cfg.timed_plan:
        from .plan import compile_plan
        compile_sequence = compile_plan
        if not any(p.sequence is None for p in sequences) or not any(p.sequence is not None for p in sequences):
            raise ValueError("pause-only and gesture-bearing training plans required")
    count_classes = cfg.max_gestures+int(cfg.timed_plan)
    targets, vectors = [], []
    for sequence in sequences:
        compile_sequence(sequence)
        target = encode(sequence, cfg)
        targets.append(target)
        vectors.append(torch.cat((
            target["coordinates"].flatten()/cfg.coordinate_scale,
            target["duration"].flatten()/cfg.timing_scale_s,
            target["gaps"].flatten()/cfg.timing_scale_s,
            F.one_hot(target["count"], count_classes).float()*10,
            (F.one_hot(target["segments"], cfg.max_segments)*target["gesture_mask"][:, None]).flatten().float()*10,
            target["moving"].flatten()*10,
            *([target["delay"].reshape(1)/cfg.timing_scale_s] if cfg.timed_plan else []),
        )))
    vectors = torch.stack(vectors)
    initial = next(i for i,p in enumerate(sequences) if p.sequence is not None) if cfg.timed_plan else 0
    selected, nearest = [initial], torch.full((len(targets),), float("inf"))
    eligible = [i for i,p in enumerate(sequences) if p.sequence is not None] if cfg.timed_plan else list(range(len(targets)))
    while len(selected) < min(cfg.candidates-int(cfg.timed_plan), len(eligible)):
        nearest = torch.minimum(nearest, (vectors-vectors[selected[-1]]).square().sum(-1))
        nearest[[i for i in range(len(targets)) if i not in eligible or i in selected]] = -1
        selected.append(int(nearest.argmax()))
    selected = [selected[i % len(selected)] for i in range(cfg.candidates-int(cfg.timed_plan))]
    if cfg.timed_plan:
        selected.insert(0, next(i for i,p in enumerate(sequences) if p.sequence is None))
    chosen = {key: torch.stack([targets[i][key] for i in selected]) for key in targets[0]}

    def bias(layer, value):
        layer.weight.zero_()
        layer.bias.copy_(value.flatten().to(layer.bias))

    def inverse_softplus(value):
        value = value.clamp_min(1e-8)
        return value+torch.log(-torch.expm1(-value))

    bias(model.mixture, torch.zeros(cfg.candidates))
    bias(model.count, F.one_hot(chosen["count"], count_classes).float()*8-4)
    bias(model.segments, F.one_hot(chosen["segments"], cfg.max_segments).float()*8-4)
    bias(model.moving, chosen["moving"]*8-4)
    bias(model.coordinates, torch.logit(chosen["coordinates"].clamp(1e-6, 1-1e-6)))
    bias(model.duration, inverse_softplus(chosen["duration"]-.001))
    if model.delay is not None:
        bias(model.delay, torch.logit((chosen["delay"]/.5).clamp(1e-6, 1-1e-6)))
    if model.gaps is not None:
        bias(model.gaps, inverse_softplus(chosen["gaps"]) if cfg.timing_mode == "onset_interval" else chosen["gaps"])
    return selected


def component_log_prob(pred, target, cfg):
    """Sum all masked terms BEFORE mixing candidates; padding contributes nothing."""
    k = cfg.candidates
    def category(logits, labels):
        return logits.log_softmax(-1).gather(-1, labels[:, None, ..., None].expand(
            -1, k, *labels.shape[1:], 1)).squeeze(-1)
    result = category(pred["count"], target["count"])
    gm, sm, cm = (target[name][:, None] for name in ("gesture_mask", "segment_mask", "coordinate_mask"))
    result = result+(category(pred["segments"], target["segments"])*gm).sum(-1)
    motion = -F.binary_cross_entropy_with_logits(pred["moving"], target["moving"][:, None].expand_as(
        pred["moving"]), reduction="none")
    result = result+(motion*sm).sum((-1, -2))
    for key, scale, mask in (("coordinates", cfg.coordinate_scale, cm[..., None]),
                             ("duration", cfg.timing_scale_s, sm),
                             ("gaps", cfg.timing_scale_s, gm[..., 1:])):
        # Constants matter: candidates predict different discrete sequence structures.
        term = -.5*((pred[key]-target[key][:, None])/scale).square()-math.log(scale*math.sqrt(2*math.pi))
        result = result+(term*mask).flatten(2).sum(-1)
    if cfg.timed_plan:
        term = -.5*((pred["delay"]-target["delay"][:, None])/cfg.timing_scale_s).square()-math.log(cfg.timing_scale_s*math.sqrt(2*math.pi))
        result = result+term*gm[..., 0]
    return result


def joint_loss(pred, target, cfg):
    # WAIT observations train the scene-level gate, but do not describe a sequence.
    # Keep their padded/reference targets entirely out of the sequence likelihood.
    if "act" in target and not cfg.timed_plan:
        active = target["act"].reshape(-1) >= .5
        if not bool(active.any()):
            return pred["mixture"].sum()*0
        if not bool(active.all()):
            indices = active.nonzero(as_tuple=False).flatten()
            pred = {key: value.index_select(0, indices) for key, value in pred.items()}
            target = {key: (value.index_select(0, indices)
                            if torch.is_tensor(value) and value.ndim and value.shape[0] == len(active)
                            else value)
                      for key, value in target.items()}
    return -torch.logsumexp(pred["mixture"].log_softmax(-1)+component_log_prob(pred, target, cfg), -1).mean()


def action_gate_loss(pred, target):
    """Binary cross-entropy for the separate scene-level ACT/WAIT decision."""
    if "act_logit" not in pred or "act" not in target:
        raise ValueError("action-gated prediction and ACT/WAIT targets are required")
    logits = pred["act_logit"].reshape(-1)
    labels = target["act"].to(device=logits.device, dtype=logits.dtype).reshape(-1)
    if logits.shape != labels.shape or not bool(torch.isfinite(labels).all()) or bool(((labels < 0) | (labels > 1)).any()):
        raise ValueError("ACT/WAIT targets must be finite values in [0, 1]")
    return F.binary_cross_entropy_with_logits(logits, labels)


def decode_candidate(pred, cfg, candidate, batch=0):
    """Use only one candidate's structure and coordinates; reject invalid output downstream."""
    def array(key):
        return pred[key][batch, candidate].detach().cpu().numpy()
    if not all(np.isfinite(array(key)).all() for key in pred if key not in ("mixture", "act_logit")):
        raise ValueError("nonfinite candidate output")
    n = int(array("count").argmax())+(0 if cfg.timed_plan else 1)
    if cfg.timed_plan and n == 0:
        from .plan import Plan, HORIZON_MS
        return Plan(HORIZON_MS)
    segments, moving = array("segments").argmax(-1)+1, array("moving") >= 0
    xy, durations, gaps = array("coordinates"), array("duration"), array("gaps")
    gestures, onset = [], 0
    for i in range(n):
        count = int(segments[i])
        points = [tuple(float(v) for v in xy[i, 0])]
        for j in range(count):
            points.append(tuple(float(v) for v in xy[i, j+1]) if moving[i, j] else points[-1])
        # Do not rescue zero-duration, nonfinite, or unordered predictions by clipping.
        times = [0, *np.rint(np.cumsum(durations[i, :count])*1000).astype(int).tolist()]
        if i:
            onset += round(float(gaps[i-1])*1000)
            if cfg.timing_mode == "end_gap":
                onset += gestures[-1].path.times_ms[-1]
        gestures.append(Gesture(onset, TimedWaypoints(tuple(points), tuple(times))))
    sequence = Sequence(tuple(gestures))
    if cfg.timed_plan:
        from .plan import Plan
        return Plan(round(float(array("delay"))*1000), sequence)
    return sequence


def sample(pred, cfg, generator=None):
    probabilities = pred["mixture"].softmax(-1)
    selected = int(torch.multinomial(probabilities[0].cpu(), 1, generator=generator))
    return selected, probabilities[0].detach().cpu().tolist(), decode_candidate(pred, cfg, selected)


def sample_action(pred, cfg, generator=None, *, threshold=.5):
    """Return the ACT/WAIT decision separately from the sampled sequence candidate.

    WAIT rows return no candidate or sequence. For ACT, the existing mixture
    sampler supplies one complete sequence; the gate is never treated as a head.
    """
    if not cfg.action_gate or "act_logit" not in pred:
        raise ValueError("sample_action requires an action-gated policy")
    if not 0 <= threshold <= 1:
        raise ValueError("action threshold must be in [0, 1]")
    probability = float(pred["act_logit"][0].sigmoid().detach().cpu())
    if not math.isfinite(probability): raise ValueError("nonfinite ACT probability")
    if probability <= threshold:
        return dict(act=False, act_probability=probability, candidate=None,
                    candidate_probabilities=None, sequence=None)
    candidate, probabilities, sequence = sample(pred, cfg, generator)
    return dict(act=True, act_probability=probability, candidate=candidate,
                candidate_probabilities=probabilities, sequence=sequence)


def save_checkpoint(path, model, *, epoch, validation, provenance):
    config = asdict(model.cfg)
    schema = PLAN_CHECKPOINT_SCHEMA if model.cfg.timed_plan else ACTION_CHECKPOINT_SCHEMA if model.cfg.action_gate else CHECKPOINT_SCHEMA
    if not model.cfg.timed_plan:
        config.pop("timed_plan", None)
    if not model.cfg.action_gate:
        # Keep the serialized v2 config byte-for-byte in its old shape.
        config.pop("action_gate", None)
    torch.save(dict(schema=schema, config=config, model=model.state_dict(),
                    epoch=epoch, validation=validation, provenance=provenance,
                    observation=dict(frames=FRAME_COUNT, hz=30, width=WIDTH, height=HEIGHT)), path)


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    schema = data.get("schema")
    if schema not in ("scene_policy_v1", CHECKPOINT_SCHEMA, ACTION_CHECKPOINT_SCHEMA, PLAN_CHECKPOINT_SCHEMA):
        raise ValueError("not a scene policy checkpoint; old Model 2 requires its legacy runner")
    if data.get("observation") != dict(frames=FRAME_COUNT, hz=30, width=WIDTH, height=HEIGHT):
        raise ValueError("checkpoint observation contract differs")
    config = dict(data["config"])
    if schema == "scene_policy_v1":
        if config.get("action_gate", False):
            raise ValueError("v1 checkpoint cannot declare an action gate")
        config["timing_mode"] = "end_gap"
    elif "timing_mode" not in config:
        raise ValueError("scene policy checkpoint must declare its timing parameterization")
    if schema == PLAN_CHECKPOINT_SCHEMA:
        if config.get("timed_plan") is not True or config.get("action_gate", False):
            raise ValueError("v4 requires unified timed plans without an action gate")
    elif config.get("timed_plan", False):
        raise ValueError("legacy checkpoints cannot declare timed plans")
    if schema == ACTION_CHECKPOINT_SCHEMA:
        if config.get("action_gate") is not True:
            raise ValueError("v3 checkpoint must declare an action gate")
    elif config.get("action_gate", False):
        raise ValueError("v1/v2 checkpoint cannot declare an action gate")
    model = Policy(Config(**config))
    model.load_state_dict(data["model"])
    return model.to(device).eval(), data
