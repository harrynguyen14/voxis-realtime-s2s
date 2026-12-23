"""W8A8 quantization-aware training for nn.Linear, shared by T-Mimi and the small LM.

Scheme from T-Mimi (arXiv 2601.20094, §3.3 / §4.1.1): int8 per-channel symmetric weights,
int8 dynamic per-token activations, fake-quantized in training with a straight-through gradient.
Layers whose name `keep` matches stay full precision (T-Mimi: last 2 transformer layers + head).
"""
import torch
from torch import nn


def fake_quant(x: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 fake-quant, one scale per row (last dim reduced), straight-through gradient."""
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127
    q = (x / scale).round().clamp(-127, 127) * scale
    return x + (q - x).detach()


class QATLinear(nn.Linear):
    quant_act = True

    def forward(self, x):
        return nn.functional.linear(fake_quant(x) if self.quant_act else x, fake_quant(self.weight), self.bias)


def apply_w8a8_qat(model: nn.Module, keep=lambda name: False, quant_act: bool = True) -> list[str]:
    """Turn every plain nn.Linear not matched by `keep` into a QATLinear, in place.

    Swaps the class only, so parameters, state_dict keys and isinstance(nn.Linear) checks stay the same.
    quant_act=False gives weight-only W8 (e.g. w8a16 on the Hexagon NPU). Returns the swapped names.
    """
    swapped = []
    for name, m in model.named_modules():
        if type(m) is nn.Linear and not keep(name):
            m.__class__ = QATLinear
            m.quant_act = quant_act
            swapped.append(name)
    return swapped


def export_int8(model: nn.Module) -> dict:
    """State dict with each QATLinear weight stored as int8 + fp32 per-row scale; the rest unchanged."""
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, QATLinear):
            w = m.weight.detach().float()
            scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127
            out[f"{name}.weight_int8"] = (w / scale).round().clamp(-127, 127).to(torch.int8)
            out[f"{name}.weight_scale"] = scale
    skip = {k.replace("_int8", "") for k in out if k.endswith("_int8")}
    out.update({k: v for k, v in model.state_dict().items() if k not in skip})
    return out


if __name__ == "__main__":  # self-check: python qat.py
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
    names = apply_w8a8_qat(net, keep=lambda n: n == "2")
    assert names == ["0"] and type(net[2]) is nn.Linear and isinstance(net[0], nn.Linear)
    x = torch.randn(4, 16)
    net(x).sum().backward()
    assert net[0].weight.grad is not None and net[0].weight.grad.abs().sum() > 0
    w = net[0].weight.detach()
    assert (fake_quant(w) - w).abs().max() <= w.abs().amax(-1, keepdim=True).max() / 254 + 1e-6
    sd = export_int8(net)
    assert sd["0.weight_int8"].dtype == torch.int8 and "0.weight" not in sd and "2.weight" in sd
    print("qat ok")
