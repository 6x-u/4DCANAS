import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rendering_2d_3d import Renderer2D

def test_renderer_2d_points():
    renderer = Renderer2D(800, 600)
    points = [
        np.array([0.0, 0.0]),
        np.array([0.5, 0.5]),
        np.array([-0.5, -0.5]),
        np.array([0.0, 0.8]),
        np.array([0.8, 0.0])
    ]
    colors = [1.0, 0.8, 0.6, 0.9, 0.7]
    canvas = renderer.render_points_2d(points, colors)
    assert canvas.shape == (600, 800, 3)
    print("✓ 2D Points rendering test passed")

def test_renderer_2d_lines():
    renderer = Renderer2D(800, 600)
    points = [
        np.array([-0.5, -0.5]),
        np.array([0.5, -0.5]),
        np.array([0.5, 0.5]),
        np.array([-0.5, 0.5])
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    canvas = renderer.render_lines_2d(points, edges)
    assert canvas.shape == (600, 800, 3)
    print("✓ 2D Lines rendering test passed")

def test_renderer_2d_circle():
    renderer = Renderer2D(800, 600)
    center = np.array([0.0, 0.0])
    canvas = renderer.render_circle_2d(center, 0.3)
    assert canvas.shape == (600, 800, 3)
    print("✓ 2D Circle rendering test passed")

def run_all_tests():
    print("Running 2D rendering tests...")
    test_renderer_2d_points()
    test_renderer_2d_lines()
    test_renderer_2d_circle()
    print("All 2D tests passed!")

if __name__ == "__main__":
    run_all_tests()
