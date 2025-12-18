"""CNN model architectures and ONNX export."""
import torch
import torch.nn as nn
from pathlib import Path

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class SimpleCNN(nn.Module):
    """Simple CNN for forensic detection."""

    def __init__(self, num_classes: int = 1, input_channels: int = 3):
        """Initialize model.

        Args:
            num_classes: Number of output classes
            input_channels: Input channels (3 for RGB)
        """
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Output tensor (B, num_classes)
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


def export_to_onnx(
    model: nn.Module,
    output_path: Path,
    input_size: tuple = (1, 3, 224, 224)
) -> None:
    """Export PyTorch model to ONNX.

    Args:
        model: PyTorch model
        output_path: Output ONNX file path
        input_size: Input tensor size (B, C, H, W)
    """
    import os
    # Disable dynamo to use legacy ONNX export
    os.environ["TORCH_ONNX_USE_DYNAMO"] = "0"
    
    model.eval()
    dummy_input = torch.randn(*input_size)

    # Use traced model for more reliable export
    traced = torch.jit.trace(model, dummy_input)
    
    # Export with legacy API
    torch.onnx.export(
        traced,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        },
        opset_version=12,
        do_constant_folding=True,
        export_params=True
    )
    logger.info(f"Exported model to ONNX: {output_path}")

