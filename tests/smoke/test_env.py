import os
import torch
import numpy as np
import random
from sage_ir.utils.seed import set_deterministic_seed
from sage_ir.utils.logger import get_logger
from sage_ir.utils.config_validator import validate_dataset_registry, validate_experiment_registry

def test_deterministic_seed():
    set_deterministic_seed(42)
    val1 = random.random()
    t1 = torch.rand(1).item()
    
    set_deterministic_seed(42)
    val2 = random.random()
    t2 = torch.rand(1).item()
    
    assert val1 == val2
    assert t1 == t2

def test_logger():
    logger = get_logger("test")
    assert logger is not None
    assert logger.name == "test"

def test_registry_validation():
    # Construct absolute paths assuming tests are run from the project root
    dataset_yaml = os.path.join('docs', 'dataset_registry.yaml')
    experiment_csv = os.path.join('docs', 'experiment_registry.csv')
    
    if os.path.exists(dataset_yaml):
        assert validate_dataset_registry(dataset_yaml) == True
    
    if os.path.exists(experiment_csv):
        assert validate_experiment_registry(experiment_csv) == True
