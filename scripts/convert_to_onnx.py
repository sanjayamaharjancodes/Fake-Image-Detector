#!/usr/bin/env python3
"""Convert PyTorch models to ONNX with validation."""
import hashlib
import sys
from pathlib import Path

import onnx
import torch

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def convert_pytorch_to_onnx(
    model_path: Path,
    output_path: Path,
    input_size: tuple = (1, 3, 224, 224)
) -> bool:
    """Convert PyTorch model to ONNX with validation.

    Args:
        model_path: Path to PyTorch .pth file
        output_path: Output ONNX file path
        input_size: Input tensor size (B, C, H, W)

    Returns:
        True if successful

    Raises:
        Exception: If conversion or validation fails
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load model
    from backend.training.model_builder import SimpleCNN
    model = SimpleCNN(num_classes=1, input_channels=3)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(*input_size)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        },
        opset_version=11
    )

    # Validate ONNX model (FAIL-FAST)
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    # Test inference
    import onnxruntime as ort
    session = ort.InferenceSession(str(output_path))
    test_input = dummy_input.numpy().astype("float32")
    outputs = session.run(None, {"input": test_input})
    
    if not outputs or len(outputs) == 0:
        raise ValueError("ONNX model inference failed - no outputs")

    # Verify output shape
    output = outputs[0]
    if output.shape[0] != input_size[0]:
        raise ValueError(f"Output batch size mismatch: {output.shape[0]} != {input_size[0]}")

    logger.info(f"Successfully converted and validated ONNX model: {output_path}")
    return True


def generate_sha256(model_path: Path) -> str:
    """Generate SHA256 hash of model file.

    Args:
        model_path: Path to model file

    Returns:
        SHA256 hash hex string
    """
    sha256_hash = hashlib.sha256()
    with open(model_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: convert_to_onnx.py <input.pth> <output.onnx>")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    try:
        success = convert_pytorch_to_onnx(input_path, output_path)
        if success:
            # Generate hash
            hash_value = generate_sha256(output_path)
            hash_file = output_path.parent / "sha256.txt"
            hash_file.write_text(hash_value)
            logger.info(f"Generated SHA256: {hash_value}")
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Conversion failed: {e}")
        sys.exit(1)

