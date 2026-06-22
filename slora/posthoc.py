"""
Post-hoc SLoRA: Apply SLoRA OUTSIDE the transformer residual path.

For transformer models, applying SLoRA to internal Linear layers (Q/K/V/O)
fails because residual connections + LayerNorm/RMSNorm dilute the adapter
corrections by ~1000x. The post-hoc approach places a single SLoRA layer
between the frozen model's pooled output and the classifier head, giving
the adapter direct, undiluted influence.

This is the working approach for BERT and Llama NLP experiments.
"""

import torch
import torch.nn as nn
from .model import SLoRALinear


class PostHocSLoRAModel(nn.Module):
    """
    Wraps a frozen base model with a post-hoc SLoRA adaptation layer.

    Architecture:
        frozen_model(x) -> pool -> SLoRA(d, d) -> task_classifier -> logits

    SLoRA sits outside all residual paths. No dilution.
    """

    def __init__(
        self,
        base_model: nn.Module,
        hidden_size: int,
        base_rank: int = 64,
        base_alpha: float = 128.0,
        stack_rank: int = 32,
        stack_alpha: float = 64.0,
    ):
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        self.hidden_size = hidden_size
        self.slora = SLoRALinear(
            hidden_size, hidden_size, bias=False,
            base_rank=base_rank, base_alpha=base_alpha,
            stack_rank=stack_rank, stack_alpha=stack_alpha,
        )
        self._active_task: int = -1

    def set_active_task(self, task_id: int) -> None:
        self._active_task = task_id
        self.slora.set_active_task(task_id)

    def add_base_adapter(self) -> None:
        self.slora.add_base_adapter()

    def add_stack_adapter(self) -> int:
        return self.slora.add_stack_adapter()

    def freeze_all(self) -> None:
        self.slora.freeze_all()

    def forward_base(self, **kwargs):
        """
        Run frozen base model and return pooled representation.
        Override for model-specific pooling logic.
        """
        raise NotImplementedError("Subclasses must implement forward_base")

    def forward(self, **kwargs):
        pooled = self.forward_base(**kwargs)
        adapted = self.slora(pooled)
        return adapted


class BERTPostHocModel(PostHocSLoRAModel):
    """Post-hoc SLoRA for BERT: pooler_output -> SLoRA -> classifier."""

    def forward_base(self, **kwargs):
        out = self.base_model(**kwargs)
        return out.last_hidden_state.mean(dim=1)


class LlamaPostHocModel(PostHocSLoRAModel):
    """Post-hoc SLoRA for Llama: mean pool last hidden -> SLoRA -> classifier."""

    def forward_base(self, **kwargs):
        out = self.base_model(
            input_ids=kwargs["input_ids"],
            attention_mask=kwargs["attention_mask"],
            output_hidden_states=True,
        )
        h = out.hidden_states[-1]
        mask = kwargs["attention_mask"].unsqueeze(-1).expand(h.size()).float()
        return (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
