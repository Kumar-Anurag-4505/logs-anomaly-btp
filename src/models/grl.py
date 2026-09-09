import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer (GRL) autograd function.
    In the forward pass, it acts as an identity operator.
    In the backward pass, it multiplies the gradients by -lambda.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_val: float) -> torch.Tensor:
        ctx.lambda_val = lambda_val
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Multiply reversed gradient by lambda
        return grad_output.neg() * ctx.lambda_val, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer module wrapping GradientReversalFunction.
    Supports dynamic updating of lambda during training.
    """

    def __init__(self, lambda_val: float = 1.0):
        super().__init__()
        self.lambda_val = float(lambda_val)

    def set_lambda(self, lambda_val: float) -> None:
        self.lambda_val = float(lambda_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_val)
