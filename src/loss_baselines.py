import torch


def masked_feature_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked MSE over feature vectors, averaged over valid tokens only."""

    if pred.shape != target.shape:
        raise ValueError(f"pred and target must share the same shape, got {pred.shape} vs {target.shape}.")

    valid_mask = mask.to(device=pred.device).bool()
    while valid_mask.dim() < pred.dim():
        valid_mask = valid_mask.unsqueeze(-1)
    valid_mask = valid_mask.expand_as(pred)

    sq_error = (pred.to(torch.float32) - target.to(torch.float32)).pow(2)
    token_error = (sq_error * valid_mask.to(sq_error.dtype)).sum(dim=-1)
    token_mask = valid_mask[..., 0].to(token_error.dtype)
    return token_error.sum() / token_mask.sum().clamp_min(1.0)
