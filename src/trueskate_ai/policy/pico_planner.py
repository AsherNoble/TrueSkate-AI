"""CPU learned planner with receipt inputs and an ACK-confirmed fixed prefix.

No Timeline lookup, clipping, serial I/O or implicit neutral fallback. The caller
must keep coordinator.receive/poll running while this synchronous inference runs.
The existing BLE player is deliberately unchanged.
"""
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .pico_coordinator import PicoCoordinator, PolicyInput


@dataclass(frozen=True)
class Prediction:
    states: tuple[tuple[float, ...], ...]
    probabilities: tuple[tuple[float, ...], ...]


class ReceiptPlanner:
    """One CPU planning checkpoint, cache and sampler per coordinator session.

    Uses the existing flow player's shifted-noise default, without using prior
    forecasts as model own-history or as a committed prefix. No checkpoint edit.
    """
    def __init__(self, model, coordinator: PicoCoordinator, *, max_chunks: int, seed: int,
                 threshold=.5):
        if (model.cfg.chunk != coordinator.history_frames or
                not 1 <= max_chunks <= coordinator.max_decisions or
                max_chunks > model.position.num_embeddings or
                not hasattr(model, 'generate')):
            raise ValueError('checkpoint shape/context incompatible with coordinator')
        if not 0 <= threshold <= 1:
            raise ValueError('invalid threshold')
        if any(parameter.device.type != 'cpu' for parameter in model.parameters()):
            raise ValueError('this integration candidate supports CPU inference only')
        self.model, self.coordinator = model.eval(), coordinator
        self.max_chunks, self.threshold = max_chunks, threshold
        self.sampler = torch.Generator().manual_seed(seed)
        self.cache, self._count, self._previous = [], 0, None
        self._last_input = None

    @torch.inference_mode()
    def predict(self, inputs: PolicyInput, rgb_frames) -> Prediction:
        if inputs is not self.coordinator.active_input or inputs is self._last_input:
            raise ValueError('inference requires the current unused reserved input')
        if self._count >= self.max_chunks:
            raise ValueError('trained context exhausted; fresh session required')
        # A failed forward can already have changed the KV cache. Never retry
        # that input against partially advanced context; the caller must stop.
        self._last_input = inputs
        frames = tuple(rgb_frames)
        if len(frames) != self.model.cfg.chunk:
            raise ValueError('exact checkpoint frame chunk required')
        if any(not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
               frame.ndim != 3 or frame.shape[2] != 3 or not all(frame.shape[:2]) for frame in frames):
            raise ValueError('RGB uint8 image arrays required')
        # Same INTER_AREA preprocessing as the existing live player, using cfg size.
        height, width = self.model.cfg.image_hw
        pixels = np.stack([cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                           for frame in frames])
        image = (torch.from_numpy(pixels).permute(0,3,1,2).float()/255)[None,None]
        own = torch.tensor(inputs.own_states, dtype=torch.float32)
        prefix = torch.tensor(inputs.committed_prefix, dtype=torch.float32).reshape(-1,7)
        token = self.model.tokens(image, own[None,None])
        if hasattr(self.model, 'condition'):
            token = self.model.condition(token)
        context = self.model.readout_step(token[0,0], self.cache)
        if getattr(self.model.cfg, 'flow', 0):
            first_tick = inputs.observations[-1].policy_index+self.coordinator.lag_frames+1
            noise = None
            if self._previous is not None:
                previous_tick, previous_noise = self._previous
                skip = first_tick-previous_tick
                if 0 <= skip < len(previous_noise):
                    noise = previous_noise[skip:]
            keep = []
            states, probabilities = self.model._flow_generate(context,
                torch.cat([own[-1][None], prefix])[None], self.threshold,
                self.sampler, 12, keep=keep, noise=noise)
            self._previous = (first_tick, keep[0]['noise'])
        else:
            states, probabilities = self.model.generate(context, own[-1], prefix,
                self.threshold, sample=self.sampler, max_steps=12)
        self._count += 1
        return Prediction(tuple(tuple(float(v) for v in row) for row in states.tolist()),
                          tuple(tuple(float(v) for v in row) for row in probabilities.tolist()))
