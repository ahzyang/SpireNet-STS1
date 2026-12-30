"""Optional caches for the two frozen S49 inference replicas, never the learner.

Install after restoring FP32 weights and before graph capture. The teacher stays
fixed. The actor changes only on the publication stream, where refresh() follows
snapshot() before the actor stream can read the updated tensors.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .model import Catalog


def _bf16_inference(device):
    return (not torch.is_grad_enabled() and torch.is_autocast_enabled(device)
            and torch.get_autocast_dtype(device) == torch.bfloat16)


class _CachedLinear(nn.Linear):
    def __init__(self, original):
        # Keep original Parameter objects, registration order and RNG state.
        # flat_parameters() may later rebind their underlying FP32 storage.
        nn.Module.__init__(self)
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.weight = original.weight
        self.register_parameter("bias", original.bias)
        self.register_buffer("_w", self.weight.bfloat16(), persistent=False)
        self.register_buffer("_b", self.bias.bfloat16() if self.bias is not None else None,
                             persistent=False)
        self.train(original.training)

    def forward(self, x):
        if _bf16_inference(x.device.type):
            return F.linear(x, self._w, self._b)
        return super().forward(x)


class _FixedCatalog(Catalog):
    def __init__(self, original):
        nn.Module.__init__(self)
        self.register_buffer("facts", original.facts, persistent=False)
        self.id = original.id
        self.prior = original.prior
        self.register_buffer("_table", original(), persistent=False)
        self.train(original.training)

    def forward(self):
        if _bf16_inference(self.facts.device.type):
            return self._table
        return super().forward()


def _install_linear_cache(net):
    for name, layer in list(net.named_modules()):
        if type(layer) is nn.Linear:
            net.set_submodule(name, _CachedLinear(layer))


@torch.no_grad()
def prepare(teacher, acting, *, teacher_cache=False, bf16_cache=False):
    """Install both independent trials without changing checkpoint keys."""
    if not (teacher_cache or bf16_cache):
        return
    nets = (teacher, acting) if bf16_cache else (teacher,)
    for net in nets:
        if any(p.requires_grad or p.dtype != torch.float32 for p in net.parameters()):
            raise ValueError("Expected a frozen FP32 inference replica")
        if any(isinstance(m, (_FixedCatalog, _CachedLinear)) for m in net.modules()):
            raise ValueError("Frozen cache already installed")
    if bf16_cache:
        _install_linear_cache(teacher)
        _install_linear_cache(acting)
    if teacher_cache:
        device = next(teacher.parameters()).device.type
        with torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
            for key in ("cards", "relics", "potions"):
                setattr(teacher, key, _FixedCatalog(getattr(teacher, key)))


@torch.no_grad()
def refresh(acting):
    """Update the existing BF16 buffers in-place so graph addresses stay valid."""
    for layer in acting.modules():
        if isinstance(layer, _CachedLinear):
            layer._w.copy_(layer.weight)
            if layer._b is not None:
                layer._b.copy_(layer.bias)


def teacher_outputs(teacher, x, legal, layout):
    """Exactly the two fields consumed by s36.kick_terms, no auxiliary heads."""
    output = teacher(x, legal, layout, actor_only=True)
    return dict(logits=output["logits"], value=output["value_logits"].softmax(-1) @ teacher.centers)
