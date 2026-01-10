import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from file_handler import FileHandler4D, create_file_handler

def test_file_handler_creation():
    handler = create_file_handler()
    assert handler is not None
    print("✓ File handler creation test passed")

def test_load_json():
    handler = create_file_handler()
    test_data = {
        'vertices': [[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 0.0]],
        'edges': [(0, 1)],
        'type': 'test'
    }
    import json
    test_file = 'test_shape.json'
    with open(test_file, 'w') as f:
        json.dump(test_data, f)
    
    loaded = handler.load_json(test_file)
    assert len(loaded['vertices']) == 2
    assert len(loaded['edges']) == 1
    
    os.remove(test_file)
    print("✓ JSON load test passed")

def test_save_json():
    handler = create_file_handler()
    shape = {
        'vertices': [np.array([1.0, 2.0, 3.0, 0.0]), np.array([4.0, 5.0, 6.0, 0.0])],
        'edges': [(0, 1)],
        'type': 'test'
    }
    test_file = 'test_output.json'
    handler.save_file(shape, test_file, 'json')
    
    assert os.path.exists(test_file)
    os.remove(test_file)
    print("✓ JSON save test passed")

def run_all_tests():
    print("Running File Handler tests...")
    test_file_handler_creation()
    test_load_json()
    test_save_json()
    print("All File Handler tests passed!")

if __name__ == "__main__":
    run_all_tests()
