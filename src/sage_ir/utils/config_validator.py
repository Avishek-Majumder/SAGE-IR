import yaml
import csv
import os
from typing import Dict, Any, List

def validate_dataset_registry(yaml_path: str) -> bool:
    """Validates that the dataset registry contains required fields."""
    if not os.path.exists(yaml_path):
        return False
    with open(yaml_path, 'r') as f:
        registry = yaml.safe_load(f)
    if not registry or 'datasets' not in registry:
        return False
        
    for ds_name, details in registry['datasets'].items():
        if 'source' not in details or 'type' not in details:
            return False
    return True

def validate_experiment_registry(csv_path: str) -> bool:
    """Validates that the experiment registry CSV contains required headers."""
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if not headers:
            return False
        required = ['experiment_id', 'description', 'status']
        if not all(req in headers for req in required):
            return False
    return True
