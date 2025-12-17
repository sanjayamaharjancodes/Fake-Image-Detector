"""Metadata generation for synthetic attacks."""
import json
from pathlib import Path
from typing import Dict, List, Optional


def save_attack_metadata(
    image_path: Path,
    metadata: List[Dict],
    output_path: Optional[Path] = None
) -> Path:
    """Save attack metadata to JSON file.

    Args:
        image_path: Path to attacked image
        metadata: List of attack metadata dictionaries
        output_path: Optional output path (defaults to image_path with .json extension)

    Returns:
        Path to saved metadata file
    """
    if output_path is None:
        output_path = image_path.with_suffix(".json")

    metadata_dict = {
        "image": str(image_path),
        "attacks": metadata,
        "num_attacks": len(metadata)
    }

    with open(output_path, "w") as f:
        json.dump(metadata_dict, f, indent=2)

    return output_path

