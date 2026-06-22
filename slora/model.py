import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Optional


class LoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.A = nn.Parameter(torch.zeros(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        nn.init.zeros_(self.B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scaling * (x @ self.A.T @ self.B.T)


class SLoRALinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        base_rank: int = 8,
        base_alpha: float = 16.0,
        stack_rank: int = 4,
        stack_alpha: float = 16.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.base_rank = base_rank
        self.base_alpha = base_alpha
        self.stack_rank = stack_rank
        self.stack_alpha = stack_alpha

        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.linear.weight.requires_grad_(False)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(False)

        self.base_adapter: Optional[LoRAAdapter] = None
        self.stack_adapters: nn.ModuleDict = nn.ModuleDict()
        self._active_task: int = -1
        self._task_count: int = 0

    def add_base_adapter(self) -> None:
        if self.base_adapter is not None:
            raise ValueError("Base adapter already exists")
        self.base_adapter = LoRAAdapter(
            self.in_features, self.out_features, self.base_rank, self.base_alpha
        ).to(device=self.linear.weight.device, dtype=self.linear.weight.dtype)

    def add_stack_adapter(self) -> int:
        task_id = self._task_count
        self._task_count += 1
        adapter = LoRAAdapter(
            self.in_features, self.out_features, self.stack_rank, self.stack_alpha
        ).to(device=self.linear.weight.device, dtype=self.linear.weight.dtype)
        self.stack_adapters[str(task_id)] = adapter
        return task_id

    def set_active_task(self, task_id: int) -> None:
        self._active_task = task_id

    def freeze_all(self) -> None:
        if self.base_adapter is not None:
            for p in self.base_adapter.parameters():
                p.requires_grad_(False)
        for adapter in self.stack_adapters.values():
            for p in adapter.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)

        if self.base_adapter is not None:
            out = out + self.base_adapter(x)

        if self._active_task >= 0:
            for task_id_str, adapter in self.stack_adapters.items():
                task_id = int(task_id_str)
                if task_id < self._active_task:
                    out = out + adapter(x)

        return out


def apply_slora_to_model(
    model: nn.Module,
    base_rank: int = 8,
    base_alpha: float = 16.0,
    stack_rank: int = 4,
    stack_alpha: float = 16.0,
    include_patterns: Optional[list[str]] = None,
) -> nn.Module:
    if include_patterns is None:
        include_patterns = []

    replacements: OrderedDict[str, nn.Module] = OrderedDict()

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if isinstance(module, SLoRALinear):
            continue
        if include_patterns and not any(p in name for p in include_patterns):
            continue
        slora = SLoRALinear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            base_rank=base_rank,
            base_alpha=base_alpha,
            stack_rank=stack_rank,
            stack_alpha=stack_alpha,
        ).to(module.weight.device)
        slora.linear.weight.data.copy_(module.weight.data)
        if module.bias is not None:
            slora.linear.bias.data.copy_(module.bias.data)
        replacements[name] = slora

    for name, slora_module in replacements.items():
        parent_name, _, child_name = name.rpartition(".")
        if parent_name:
            parent = model.get_submodule(parent_name)
        else:
            parent = model
        setattr(parent, child_name, slora_module)

    return model


def set_slora_task(model: nn.Module, task_id: int) -> None:
    for module in model.modules():
        if isinstance(module, SLoRALinear):
            module.set_active_task(task_id)


def slora_trainable_params(model: nn.Module):
    for name, param in model.named_parameters():
        if param.requires_grad:
            yield name, param
