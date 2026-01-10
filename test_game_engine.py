import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from game_engine import GameEngine4D, create_game_engine, GameLibrary

def test_game_engine_creation():
    engine = create_game_engine(use_physics=True)
    assert engine is not None
    print("✓ Game engine creation test passed")

def test_add_game_object():
    engine = create_game_engine()
    success = engine.add_game_object(
        'obj1',
        np.array([0.0, 0.0, 0.0, 0.0]),
        'tesseract',
        1.0
    )
    assert success == True
    assert 'obj1' in engine.game_objects
    print("✓ Add game object test passed")

def test_update_game_engine():
    engine = create_game_engine(use_physics=True)
    engine.add_game_object('obj1', np.array([0.0, 0.0, 0.0, 0.0]), 'tesseract')
    engine.update(0.016)
    assert engine.time > 0
    print("✓ Update game engine test passed")

def test_render():
    engine = create_game_engine()
    engine.add_game_object('obj1', np.array([0.0, 0.0, 0.0, 0.0]), 'tesseract')
    canvas = engine.render('4d')
    assert canvas is not None
    assert canvas.shape == (1080, 1920, 3)
    print("✓ Render test passed")

def test_game_library():
    library = GameLibrary()
    def test_game(engine):
        engine.add_game_object('test', np.array([0, 0, 0, 0]))
    library.register_game('test_game', test_game)
    assert 'test_game' in library.list_games()
    
    engine = create_game_engine()
    library.create_game('test_game', engine)
    assert 'test' in engine.game_objects
    print("✓ Game library test passed")

def run_all_tests():
    print("Running Game Engine tests...")
    test_game_engine_creation()
    test_add_game_object()
    test_update_game_engine()
    test_render()
    test_game_library()
    print("All Game Engine tests passed!")

if __name__ == "__main__":
    run_all_tests()
