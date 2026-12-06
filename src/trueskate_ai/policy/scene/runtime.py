"""CPU execution optimizations; portable training/checkpoint architecture is unchanged."""
import torch
from .observation import FRAME_COUNT, HEIGHT, WIDTH


def prepare_cpu_inference(model):
    """Fuse only the fixed-resolution visual encoder before acquiring live frames.

    Four threads and channels-last convolution were measured on the execution host.
    This mutates the runtime copy; always save checkpoints before applying it.
    """
    if next(model.parameters()).device.type != "cpu":
        return model
    model.eval()
    torch.set_num_threads(4)
    model.frame_encoder.to(memory_format=torch.channels_last)
    example = torch.zeros(FRAME_COUNT, 3, HEIGHT, WIDTH)
    with torch.inference_mode():
        encoder = torch.jit.trace(model.frame_encoder, example)
        model.frame_encoder = torch.jit.optimize_for_inference(torch.jit.freeze(encoder.eval()))
    return model
