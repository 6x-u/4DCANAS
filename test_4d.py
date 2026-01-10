import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import Point4D, Vector4D, Tesseract, Rotation4D
from visualization import AdvancedVisualizer4D, ProjectionEngine
from ai import AutoGenerator4D, DeepAnalyzer4D
from rendering_2d_3d import Renderer4D

def test_point4d():
    p1 = Point4D(1.0, 2.0, 3.0, 4.0)
    p2 = Point4D(5.0, 6.0, 7.0, 8.0)
    distance = p1.distance_to(p2)
    assert abs(distance - np.sqrt(64)) < 1e-6
    p3 = p1 + p2
    assert abs(p3.x - 6.0) < 1e-6
    print("✓ Point4D test passed")

def test_vector4d():
    v1 = Vector4D(1.0, 0.0, 0.0, 0.0)
    v2 = Vector4D(0.0, 1.0, 0.0, 0.0)
    dot_product = v1.dot(v2)
    assert abs(dot_product) < 1e-6
    magnitude = v1.magnitude()
    assert abs(magnitude - 1.0) < 1e-6
    print("✓ Vector4D test passed")

def test_tesseract():
    tesseract = Tesseract(size=2.0)
    assert len(tesseract.vertices) == 16
    assert len(tesseract.edges) == 32
    tesseract.rotate([0.1, 0.2, 0.15, 0.05])
    projected, edges = tesseract.get_3d_projection()
    assert len(projected) == 16
    print("✓ Tesseract test passed")

def test_rotation4d():
    rotation = Rotation4D([np.pi/4, 0, 0, 0])
    point = Point4D(1.0, 0.0, 0.0, 0.0)
    rotated = rotation.apply(point)
    assert rotated is not None
    print("✓ Rotation4D test passed")

def test_projection_engine():
    engine = ProjectionEngine()
    point_4d = np.array([1.0, 1.0, 1.0, 1.0])
    projected_ortho = engine.orthogonal_projection_4d_to_3d(point_4d)
    projected_persp = engine.perspective_projection_4d_to_3d(point_4d)
    assert len(projected_ortho) == 3
    assert len(projected_persp) == 3
    print("✓ ProjectionEngine test passed")

def test_auto_generator():
    generator = AutoGenerator4D()
    shape = generator.generate_shape("tesseract")
    assert 'vertices' in shape
    assert 'edges' in shape
    assert len(shape['vertices']) > 0
    print("✓ AutoGenerator4D test passed")

def test_deep_analyzer():
    analyzer = DeepAnalyzer4D()
    vertices = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0]
    ])
    analysis = analyzer.analyze_shape(vertices)
    assert 'geometric_properties' in analysis
    assert 'symmetry_analysis' in analysis
    print("✓ DeepAnalyzer4D test passed")

def test_renderer_4d():
    renderer = Renderer4D(1920, 1080)
    vertices_4d = [
        np.array([-1.0, -1.0, -1.0, -1.0]),
        np.array([1.0, -1.0, -1.0, -1.0]),
        np.array([-1.0, 1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, -1.0, -1.0])
    ]
    edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    canvas = renderer.render_4d(vertices_4d, edges)
    assert canvas.shape == (1080, 1920, 3)
    print("✓ Renderer4D test passed")

def run_all_tests():
    print("Running 4D tests...")
    test_point4d()
    test_vector4d()
    test_tesseract()
    test_rotation4d()
    test_projection_engine()
    test_auto_generator()
    test_deep_analyzer()
    test_renderer_4d()
    print("All 4D tests passed!")

if __name__ == "__main__":
    run_all_tests()
