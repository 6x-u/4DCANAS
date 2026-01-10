import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rendering_2d_3d import Renderer3D
from core import Point3D

def test_renderer_3d_points():
    renderer = Renderer3D(1920, 1080)
    renderer.set_camera(
        np.array([0.0, 0.0, 5.0]),
        np.array([0.0, 0.0, 0.0])
    )
    points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([-1.0, -1.0, -1.0])
    ]
    canvas = renderer.render_points_3d(points)
    assert canvas.shape == (1080, 1920, 3)
    print("✓ 3D Points rendering test passed")

def test_renderer_3d_lines():
    renderer = Renderer3D(1920, 1080)
    renderer.set_camera(
        np.array([3.0, 3.0, 3.0]),
        np.array([0.0, 0.0, 0.0])
    )
    points = [
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, -1.0]),
        np.array([-1.0, 1.0, -1.0]),
        np.array([-1.0, -1.0, 1.0]),
        np.array([1.0, -1.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([-1.0, 1.0, 1.0])
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    canvas = renderer.render_lines_3d(points, edges)
    assert canvas.shape == (1080, 1920, 3)
    print("✓ 3D Lines rendering test passed")

def test_renderer_3d_wireframe():
    renderer = Renderer3D(1920, 1080)
    renderer.set_camera(
        np.array([2.0, 2.0, 2.0]),
        np.array([0.0, 0.0, 0.0])
    )
    vertices = [
        np.array([0.0, 1.0, 0.0]),
        np.array([-0.866, -0.5, 0.0]),
        np.array([0.866, -0.5, 0.0]),
        np.array([0.0, 0.0, 1.414])
    ]
    faces = [
        [0, 1, 2],
        [0, 1, 3],
        [1, 2, 3],
        [2, 0, 3]
    ]
    canvas = renderer.render_wireframe_3d(vertices, faces)
    assert canvas.shape == (1080, 1920, 3)
    print("✓ 3D Wireframe rendering test passed")

def test_projection_3d_to_2d():
    renderer = Renderer3D(1920, 1080)
    renderer.set_camera(
        np.array([0.0, 0.0, 5.0]),
        np.array([0.0, 0.0, 0.0])
    )
    point = np.array([1.0, 1.0, 0.0])
    projected = renderer.project_3d_to_2d(point)
    assert projected is not None
    assert len(projected) == 2
    print("✓ 3D to 2D projection test passed")

def run_all_tests():
    print("Running 3D rendering tests...")
    test_renderer_3d_points()
    test_renderer_3d_lines()
    test_renderer_3d_wireframe()
    test_projection_3d_to_2d()
    print("All 3D tests passed!")

if __name__ == "__main__":
    run_all_tests()
