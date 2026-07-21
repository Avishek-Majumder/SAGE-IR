import sys
from pathlib import Path

def test_sage_ir_import():
    # Ensure src is in path for tests
    src_path = Path(__file__).parent.parent.parent / "src"
    sys.path.insert(0, str(src_path))
    
    import sage_ir
    assert sage_ir.__version__ == "0.1.0"

def test_sage_ir_models_import():
    src_path = Path(__file__).parent.parent.parent / "src"
    sys.path.insert(0, str(src_path))

    import sage_ir.models.sage_ir  # noqa: F401 -- import itself is the assertion
    # If it imports without error, the test passes
