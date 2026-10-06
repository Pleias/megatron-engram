"""Sparse training of the Engram tables.

A step touches only the rows looked up in that step: about tokens x heads rows,
a tiny fraction of the 1B+ rows. With sparse gradients the update, the
data-parallel synchronisation and the optimizer state all scale with the rows
touched, not with the table size.

The update rules, for the coalesced rows r and their gradients g (fp32):

- sgd:             W[r] -= lr * g
- sparse_adam:     Adam ("lazy"): moments are updated only for rows in r; the bias
                   correction uses the global step, like torch.optim.SparseAdam.
- rowwise_adagrad: one accumulator per row, s[r] += mean(g^2); W[r] -= lr * g / sqrt(s[r]).
                   Rows seen often take small steps, rare rows keep large ones. This is
                   the standard optimizer for large recommender embedding tables.

Plain SGD has no normalisation: the step of a row scales with how often its n-gram
occurs, which is why it needs a very large learning rate for rare rows and then
over-updates frequent ones.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist


def allocate_state(kind: str, table: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Optimizer state for one table, created with the model so checkpoints can load it."""
    if kind == "sgd":
        return {}
    if kind == "sparse_adam":
        return {
            "exp_avg": torch.zeros_like(table),
            "exp_avg_sq": torch.zeros_like(table),
            "step": torch.zeros(1, dtype=torch.float32, device=table.device),
        }
    if kind == "rowwise_adagrad":
        return {"sum": torch.zeros(table.shape[0], dtype=torch.float32, device=table.device)}
    raise ValueError(f"unknown sparse table optimizer {kind!r}")


def average_sparse_grad(
    grad: torch.Tensor, group: Optional[dist.ProcessGroup] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Coalesce a sparse row gradient and average it over the data-parallel group.

    Every rank touched different rows, so ranks exchange only their (row, value)
    pairs: an all-gather padded to the largest count, then a sum over duplicate rows.
    Returns (rows [n], values [n, dim]) with unique rows, identical on all ranks.
    """
    grad = grad.coalesce()
    rows, values = grad.indices()[0], grad.values()
    world = dist.get_world_size(group) if dist.is_available() and dist.is_initialized() else 1
    if world == 1:
        return rows, values

    count = torch.tensor([rows.numel()], device=rows.device)
    counts = torch.empty(world, dtype=count.dtype, device=rows.device)
    dist.all_gather_into_tensor(counts, count, group=group)
    counts = counts.tolist()
    width = max(counts)
    padded_rows = torch.zeros(width, dtype=rows.dtype, device=rows.device)
    padded_values = torch.zeros(width, values.shape[1], dtype=values.dtype, device=values.device)
    padded_rows[: rows.numel()] = rows
    padded_values[: rows.numel()] = values
    all_rows = torch.empty(world * width, dtype=rows.dtype, device=rows.device)
    all_values = torch.empty(world * width, values.shape[1], dtype=values.dtype, device=values.device)
    dist.all_gather_into_tensor(all_rows, padded_rows, group=group)
    dist.all_gather_into_tensor(all_values, padded_values, group=group)

    keep = torch.cat([torch.arange(width, device=rows.device) < n for n in counts])
    merged = torch.sparse_coo_tensor(
        all_rows[keep].unsqueeze(0), all_values[keep] / world, grad.shape, check_invariants=False
    ).coalesce()
    return merged.indices()[0], merged.values()


class SparseTableOptimizer:
    """Updates a set of sparse tables after each optimizer step of the host framework.

    `tables` are fp32 leaf tensors with requires_grad=True; `states` their state dicts
    from `allocate_state`. Call `step(lr_scale)` once per training step, after the
    backward passes of all micro-batches; it consumes and clears the table gradients.
    """

    def __init__(
        self,
        tables: List[torch.Tensor],
        states: List[Dict[str, torch.Tensor]],
        kind: str,
        lr: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        grad_clip: float = 0.0,
        group: Optional[dist.ProcessGroup] = None,
    ):
        assert kind in ("sgd", "sparse_adam", "rowwise_adagrad"), kind
        self.tables, self.states = tables, states
        self.kind, self.lr, self.betas, self.eps = kind, lr, betas, eps
        self.grad_clip, self.group = grad_clip, group
        self.last_grad_norm = 0.0
        self.last_rows = 0

    def zero_grad(self) -> None:
        for t in self.tables:
            t.grad = None

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        grads = []
        for t in self.tables:
            grads.append(None if t.grad is None else average_sparse_grad(t.grad, self.group))
        self.zero_grad()

        present = [g for g in grads if g is not None]
        if not present:
            return
        norm = torch.stack([v.float().square().sum() for _, v in present]).sum().sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("non-finite Engram table gradient")
        self.last_grad_norm = float(norm)
        self.last_rows = sum(r.numel() for r, _ in present)
        scale = 1.0
        if self.grad_clip > 0 and self.last_grad_norm > self.grad_clip:
            scale = self.grad_clip / (self.last_grad_norm + 1e-6)

        lr = self.lr * lr_scale
        for table, state, grad in zip(self.tables, self.states, grads):
            if grad is None:
                continue
            rows, g = grad
            g = g.float() * scale
            if self.kind == "sgd":
                table.index_add_(0, rows, g, alpha=-lr)
            elif self.kind == "sparse_adam":
                b1, b2 = self.betas
                state["step"] += 1
                t = float(state["step"])
                m = state["exp_avg"].index_select(0, rows).mul_(b1).add_(g, alpha=1 - b1)
                v = state["exp_avg_sq"].index_select(0, rows).mul_(b2).addcmul_(g, g, value=1 - b2)
                state["exp_avg"].index_copy_(0, rows, m)
                state["exp_avg_sq"].index_copy_(0, rows, v)
                denom = (v / (1 - b2**t)).sqrt_().add_(self.eps)
                table.index_add_(0, rows, (m / (1 - b1**t)) / denom, alpha=-lr)
            else:  # rowwise_adagrad
                s = state["sum"].index_select(0, rows).add_(g.square().mean(dim=1))
                state["sum"].index_copy_(0, rows, s)
                table.index_add_(0, rows, g / (s.sqrt() + self.eps).unsqueeze(1), alpha=-lr)
