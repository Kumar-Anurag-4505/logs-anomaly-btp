from typing import Union
import torch


def pool_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    strategy: str = "mean",
) -> torch.Tensor:
    """
    Applies attention-mask-aware token pooling over transformer hidden states.

    Args:
        hidden_states: Tensor of shape [batch_size, sequence_length, hidden_dim]
        attention_mask: Tensor of shape [batch_size, sequence_length] (1 for valid, 0 for padding)
        strategy: Pooling strategy ("mean", "max", "cls", "last_token")

    Returns:
        Tensor of shape [batch_size, hidden_dim]
    """
    strategy = strategy.lower().strip()

    if strategy == "mean":
        # Expand mask: [batch_size, sequence_length, hidden_dim]
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        )
        sum_embeddings = torch.sum(hidden_states * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    elif strategy == "max":
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        )
        # Set padding tokens to large negative value before max reduction
        hidden_states_masked = hidden_states.clone()
        hidden_states_masked[input_mask_expanded == 0] = -1e9
        return torch.max(hidden_states_masked, dim=1).values

    elif strategy == "cls":
        # First token [CLS]
        return hidden_states[:, 0, :]

    elif strategy == "last_token":
        # Find index of last valid token (1 in attention_mask)
        sequence_lengths = attention_mask.sum(dim=1).long() - 1
        sequence_lengths = torch.clamp(sequence_lengths, min=0)
        batch_size = hidden_states.size(0)
        batch_indices = torch.arange(batch_size, device=hidden_states.device)
        return hidden_states[batch_indices, sequence_lengths, :]

    else:
        supported = ["mean", "max", "cls", "last_token"]
        raise ValueError(
            f"Unsupported pooling strategy '{strategy}'. Supported strategies: {supported}"
        )
