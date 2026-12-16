"""Token layout shared by the two networks."""

import torch
from torch import nn
from torch.nn import functional as F


class DeckNetwork(nn.Module):
    """Keep public IDs stable while omitting permanently impossible parameters."""

    def __init__(self, size, width, layout, *, cls=False):
        super().__init__()
        self.pad_idx = size
        if cls:
            self.cls_idx = size + 1
        # Legacy weights use full vocabulary dimensions on both sides.
        inputs, outputs = layout if layout is not None else (range(size), range(size))
        self.output_size = len(outputs)
        input_ids = output_ids = None
        if len(inputs) < size:
            # Compact IDs preserve order, with PAD and optional CLS at the end.
            input_ids = torch.full((size + 1 + int(cls),), len(inputs), dtype=torch.long)
            input_ids[inputs] = torch.arange(len(inputs))
            if cls:
                input_ids[-1] = len(inputs) + 1
        if list(outputs) != list(range(len(outputs))):
            output_ids = torch.tensor(outputs, dtype=torch.long)
        # Derived from the saved mapping and mode. Never load a second copy.
        self.register_buffer("input_ids", input_ids, persistent=False)
        self.register_buffer("output_ids", output_ids, persistent=False)
        self.embed = nn.Embedding(len(inputs) + 1 + int(cls), width, padding_idx=len(inputs))

    def compact(self, x):
        return x if self.input_ids is None else self.input_ids[x]

    def expand(self, logits):
        if self.output_size == self.pad_idx:
            return logits
        if self.output_ids is None:
            return F.pad(logits, (0, self.pad_idx - self.output_size))
        return logits.new_zeros((len(logits), self.pad_idx)).index_copy_(1, self.output_ids, logits)
