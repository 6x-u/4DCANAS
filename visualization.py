import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from typing import List, Tuple, Optional, Dict, Any, Callable
from .core import Point4D, Point3D, Tesseract

class ProjectionEngine:
    @staticmethod
    def orthogonal_projection_4d_to_3d(point_4d: np.ndarray) -> np.ndarray:
        return point_4d[:3] if len(point_4d) >= 3 else np.array([point_4d[0], point_4d[1], 0])
    
    @staticmethod
    def perspective_projection_4d_to_3d(point_4d: np.ndarray, distance: float = 5.0) -> np.ndarray:
        if len(point_4d) < 4:
            return point_4d[:3] if len(point_4d) >= 3 else np.array([point_4d[0], point_4d[1], 0])
        w = point_4d[3]
        scale = distance / (distance + w) if abs(distance + w) > 1e-10 else 1.0
        return point_4d[:3] * scale
    
    @staticmethod
    def stereographic_projection(point_4d: np.ndarray, pole: float = 1.0) -> np.ndarray:
        if len(point_4d) < 4:
            return point_4d[:3] if len(point_4d) >= 3 else np.array([point_4d[0], point_4d[1], 0])
        if abs(point_4d[3] - pole) < 1e-10:
            return point_4d[:3] * 1e6
        scale = 2.0 / (pole - point_4d[3]) if abs(pole - point_4d[3]) > 1e-10 else 1.0
        return point_4d[:3] * scale
    
    @staticmethod
    def slicing_projection_4d_to_3d(point_4d: np.ndarray, w_slice: float = 0.0, tolerance: float = 0.1) -> Optional[np.ndarray]:
        if len(point_4d) < 4:
            return None
        if abs(point_4d[3] - w_slice) < tolerance:
            return point_4d[:3]
        return None
    
    @staticmethod
    def fisheye_projection_4d_to_3d(point_4d: np.ndarray, distance: float = 2.0) -> np.ndarray:
        if len(point_4d) < 4:
            return point_4d[:3] if len(point_4d) >= 3 else np.array([point_4d[0], point_4d[1], 0])
        r = np.linalg.norm(point_4d)
        if r == 0:
            return np.zeros(3)
        w = point_4d[3]
        theta = np.arctan2(r, w) if abs(w) > 1e-10 else np.pi / 2
        r_2d = np.sin(theta) * distance
        xyz = point_4d[:3]
        xyz_norm = np.linalg.norm(xyz)
        if xyz_norm > 1e-10:
            return (xyz / xyz_norm) * r_2d
        return np.zeros(3)

class Visualizer4D:
    def __init__(self):
        self.figures = []
        self.projection_engine = ProjectionEngine()
    
    def visualize(self, tesseract: Tesseract, perspective: float = 1.0):
        raise NotImplementedError("Subclass must implement visualize method")

class AdvancedVisualizer4D(Visualizer4D):
    def __init__(self, figsize: Tuple[int, int] = (14, 10), high_quality: bool = True):
        super().__init__()
        self.figsize = figsize
        self.high_quality = high_quality
        self.colormap = cm.viridis
    
    def visualize_with_lighting(self, vertices_4d: List[np.ndarray],
                               edges: List[Tuple[int, int]],
                               light_position: Optional[np.ndarray] = None,
                               ambient_light: float = 0.3) -> plt.Figure:
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        light_pos = light_position if light_position is not None else np.array([2, 2, 2])
        vertices_3d = np.array([self.projection_engine.perspective_projection_4d_to_3d(v) for v in vertices_4d])
        vertex_colors = []
        for v in vertices_3d:
            to_light = light_pos - v
            distance = np.linalg.norm(to_light)
            intensity = ambient_light + (1 - ambient_light) / (1 + distance)
            vertex_colors.append(intensity)
        vertex_colors = np.array(vertex_colors)
        scatter = ax.scatter(vertices_3d[:, 0], vertices_3d[:, 1], vertices_3d[:, 2],
                            c=vertex_colors, cmap=self.colormap, s=100, 
                            alpha=0.8, edgecolors='black', linewidth=1)
        for edge in edges:
            p1, p2 = vertices_3d[edge[0]], vertices_3d[edge[1]]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                   'b-', alpha=0.4, linewidth=1.5)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('4D Object with Advanced Lighting')
        plt.colorbar(scatter, ax=ax, label='Light Intensity')
        self.figures.append(fig)
        return fig
    
    def multi_projection_view(self, vertices_4d: List[np.ndarray],
                             edges: List[Tuple[int, int]]) -> plt.Figure:
        fig = plt.figure(figsize=(16, 12))
        projections = [
            ('Orthogonal', self.projection_engine.orthogonal_projection_4d_to_3d),
            ('Perspective', self.projection_engine.perspective_projection_4d_to_3d),
            ('Stereographic', self.projection_engine.stereographic_projection),
            ('Fisheye', self.projection_engine.fisheye_projection_4d_to_3d),
        ]
        for idx, (name, projection_func) in enumerate(projections[:4], 1):
            ax = fig.add_subplot(2, 2, idx, projection='3d')
            vertices_proj = np.array([projection_func(v) for v in vertices_4d])
            ax.scatter(vertices_proj[:, 0], vertices_proj[:, 1], vertices_proj[:, 2],
                      c='red', s=80, alpha=0.7)
            for edge in edges:
                p1, p2 = vertices_proj[edge[0]], vertices_proj[edge[1]]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                       'b-', alpha=0.5)
            ax.set_title(f'{name} Projection')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
        self.figures.append(fig)
        return fig
    
    def time_evolution_animation(self, shape_generator: Callable,
                                time_steps: int = 100,
                                interval: int = 50) -> FuncAnimation:
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        def update(frame):
            ax.clear()
            t = frame / time_steps
            vertices_4d, edges = shape_generator(t)
            vertices_3d = np.array([self.projection_engine.perspective_projection_4d_to_3d(v) for v in vertices_4d])
            w_values = np.array([v[3] if len(v) >= 4 else 0 for v in vertices_4d])
            w_min, w_max = w_values.min(), w_values.max()
            normalized_w = (w_values - w_min) / (w_max - w_min + 1e-10) if (w_max - w_min) > 1e-10 else np.zeros_like(w_values)
            ax.scatter(vertices_3d[:, 0], vertices_3d[:, 1], vertices_3d[:, 2],
                      c=normalized_w, cmap='plasma', s=100, alpha=0.8)
            for edge in edges:
                p1, p2 = vertices_3d[edge[0]], vertices_3d[edge[1]]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                       'b-', alpha=0.4)
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.set_zlim(-2, 2)
            ax.set_title(f'4D Evolution (t={t:.2f})')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
        anim = FuncAnimation(fig, update, frames=time_steps, interval=interval, repeat=True)
        self.figures.append(fig)
        return anim
    
    def heatmap_4d_field(self, field_function: Callable,
                        x_range: Tuple[float, float] = (-2, 2),
                        y_range: Tuple[float, float] = (-2, 2),
                        z_range: Tuple[float, float] = (-2, 2),
                        w_slice: float = 0.0,
                        resolution: int = 50) -> plt.Figure:
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111)
        x = np.linspace(*x_range, resolution)
        y = np.linspace(*y_range, resolution)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        for i in range(resolution):
            for j in range(resolution):
                point = np.array([X[i, j], Y[i, j], z_range[0], w_slice])
                try:
                    Z[i, j] = float(field_function(point))
                except:
                    Z[i, j] = 0.0
        contour = ax.contourf(X, Y, Z, levels=30, cmap='viridis')
        ax.contour(X, Y, Z, levels=15, colors='black', alpha=0.3, linewidths=0.5)
        plt.colorbar(contour, ax=ax, label='Field Value')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(f'4D Field Heatmap (z={z_range[0]}, w={w_slice})')
        self.figures.append(fig)
        return fig

class Renderer4D:
    def __init__(self, width: int = 1920, height: int = 1080):
        self.width = width
        self.height = height
        self.projection_engine = ProjectionEngine()
    
    def render_frame(self, vertices_4d: List[np.ndarray], edges: List[Tuple[int, int]],
                    rotation_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        if rotation_matrix is not None:
            rotated = [rotation_matrix @ v if len(v) == 4 else v for v in vertices_4d]
        else:
            rotated = vertices_4d
        projected = np.array([self.projection_engine.perspective_projection_4d_to_3d(v) for v in rotated])
        return projected

class AnimationEngine4D:
    def __init__(self):
        self.frames = []
        self.projection_engine = ProjectionEngine()
    
    def create_animation(self, shape_generator: Callable, num_frames: int = 100) -> List[np.ndarray]:
        frames = []
        for i in range(num_frames):
            t = i / num_frames
            vertices_4d, edges = shape_generator(t)
            projected = np.array([self.projection_engine.perspective_projection_4d_to_3d(v) for v in vertices_4d])
            frames.append(projected)
        self.frames = frames
        return frames

class RealTimeRenderer4D:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.projection_engine = ProjectionEngine()
        self.rotation_state = np.zeros(6)
    
    def update_rotation(self, delta_angles: np.ndarray):
        self.rotation_state += delta_angles
    
    def render(self, vertices_4d: List[np.ndarray], edges: List[Tuple[int, int]]) -> np.ndarray:
        from .core import Rotation4D
        rotation = Rotation4D(self.rotation_state)
        rotated = [rotation.matrix @ v if len(v) == 4 else v for v in vertices_4d]
        projected = np.array([self.projection_engine.perspective_projection_4d_to_3d(v) for v in rotated])
        return projected
