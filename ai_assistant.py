import numpy as np
from typing import List, Dict, Any, Optional, Callable, Union
from dataclasses import dataclass, field
import json
import os
import time
import asyncio
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
import hashlib

try:
    from g4f.client import Client as G4FClient
    from g4f import models, Provider
    from g4f.client.typing import Messages
    import g4f
    G4F_AVAILABLE = True
except ImportError:
    G4F_AVAILABLE = False
    models = None
    Provider = None
    g4f = None

from .core import Point4D, Vector4D, Tesseract, Rotation4D, Matrix4D, Quaternion4D
from .physics import Physics4DEngine, RelativityEngine4D, QuantumMechanics4D
from .visualization import AdvancedVisualizer4D, ProjectionEngine
from .ai import AutoGenerator4D, DeepAnalyzer4D, PredictiveAI4D
from .vr import VRSession, VRDeviceType, VRSystem, VRRenderer
from .rendering_2d_3d import Renderer2D, Renderer3D, Renderer4D
from .export import AdvancedExportTools
from .algorithms import MEROGeometricAlgorithms

AVAILABLE_MODELS = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-4",
    "gpt-4-32k",
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-16k",
    "claude-3-opus",
    "claude-3-sonnet",
    "claude-3-haiku",
    "claude-2",
    "claude-instant-1",
    "gemini-pro",
    "gemini-pro-vision",
    "palm-2-chat",
    "palm-2-codechat",
    "llama-2-70b-chat",
    "llama-2-13b-chat",
    "llama-2-7b-chat",
    "llama-3-70b",
    "llama-3-8b",
    "mistral-large",
    "mistral-medium",
    "mistral-small",
    "mixtral-8x7b",
    "codellama-34b",
    "codellama-13b",
    "codellama-7b",
    "vicuna-13b",
    "vicuna-7b",
    "falcon-40b",
    "falcon-7b",
    "airoboros-70b",
    "airoboros-33b",
    "dolphin-mixtral-8x7b",
    "openchat-3.5",
    "wizardcoder-34b",
    "wizardcoder-15b",
    "wizardcoder-7b",
    "phind-code-llama-34b",
    "phind-code-llama-13b",
    "orca-mini-13b",
    "orca-mini-7b",
    "starcoder-15b",
    "starcoder-7b",
    "deepseek-coder-33b",
    "deepseek-coder-6b",
    "qwen-72b",
    "qwen-14b",
    "qwen-7b",
    "baichuan2-13b",
    "baichuan2-7b",
    "chatglm3-6b",
    "yi-34b",
    "yi-6b",
    "internlm-20b",
    "internlm-7b",
    "blue-lm-7b",
    "solar-10.7b",
    "neural-chat-7b",
    "nous-hermes-2-mixtral-8x7b",
    "nous-hermes-2-yi-34b",
    "nous-capybara-34b",
    "hermes-2-pro-llama-3-70b",
    "hermes-2-pro-mixtral-8x7b",
    "tulu-2-70b",
    "tulu-2-13b",
    "pippa-13b",
    "pippa-7b",
    "smolv2-2.7b",
    "granite-8b",
    "granite-3b",
    "magpie-7b",
    "moondream2",
    "flux-1.1-pro",
    "flux-1.1-dev",
    "flux-schnell",
    "flux-dev",
    "flux-pro",
    "flux-ultra",
    "black-forest-labs/flux/schnell",
    "black-forest-labs/flux/dev",
    "black-forest-labs/flux/pro",
    "black-forest-labs/flux/ultra",
    "meta-llama/llama-3.2-90b-vision-instruct",
    "meta-llama/llama-3.1-405b-instruct",
    "meta-llama/llama-3.1-70b-instruct",
    "meta-llama/llama-3.1-8b-instruct",
    "qwen/qwen-2.5-72b-instruct",
    "qwen/qwen-2.5-32b-instruct",
    "qwen/qwen-2.5-14b-instruct",
    "qwen/qwen-2.5-7b-instruct",
    "qwen/qwen-2.5-3b-instruct",
    "qwen/qwen-2-vl-72b-instruct",
    "qwen/qwen-2-vl-7b-instruct",
    "qwen/qwen-2.5-coder-32b-instruct",
    "qwen/qwen-2.5-coder-14b-instruct",
    "qwen/qwen-2.5-coder-7b-instruct",
    "01-ai/yi-1.5-34b-chat",
    "01-ai/yi-1.5-9b-chat",
    "01-ai/yi-1.5-6b-chat",
    "01-ai/yi-vl-34b",
    "google/gemini-2.0-flash-exp",
    "google/gemini-1.5-pro",
    "google/gemini-1.5-flash",
    "google/gemini-1.5-flash-8b",
    "anthropic/claude-3.5-sonnet",
    "anthropic/claude-3-opus",
    "anthropic/claude-3-sonnet",
    "anthropic/claude-3-haiku",
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    "openai/gpt-4-turbo",
    "openai/gpt-4",
    "openai/gpt-3.5-turbo",
    "mistralai/mistral-large",
    "mistralai/mistral-medium",
    "mistralai/mixtral-8x7b",
    "mistralai/mistral-7b",
    "deepseek/deepseek-chat",
    "deepseek/deepseek-coder",
    "cohere/command-r-plus",
    "cohere/command-r",
    "xai/grok-beta",
    "xai/grok-2-vision-1212",
    "xai/grok-2-1212",
    "perplexity/llama-3.1-sonar-large-128k-online",
    "perplexity/llama-3.1-sonar-small-128k-online",
    "perplexity/llama-3.1-sonar-large-128k-chat",
    "perplexity/llama-3.1-sonar-small-128k-chat"
]

@dataclass
class AIKnowledge:
    library_functions: Dict[str, str] = field(default_factory=dict)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    best_practices: List[str] = field(default_factory=list)
    common_patterns: List[str] = field(default_factory=list)
    advanced_techniques: List[str] = field(default_factory=list)
    optimization_strategies: List[str] = field(default_factory=list)
    error_patterns: Dict[str, str] = field(default_factory=dict)
    performance_metrics: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ModelConfig:
    name: str
    provider: Optional[str] = None
    max_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.9
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    web_search: bool = False
    timeout: float = 60.0
    retry_count: int = 3

class MEROAIAssistant:
    def __init__(self, model: str = "gpt-4o", use_g4f: bool = True, enable_caching: bool = True, enable_parallel: bool = True):
        self.model = model
        self.use_g4f = use_g4f and G4F_AVAILABLE
        self.enable_caching = enable_caching
        self.enable_parallel = enable_parallel
        self.cache = {}
        self.cache_lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=10) if enable_parallel else None
        
        if self.use_g4f:
            try:
                self.client = G4FClient()
                self.available_models = self._get_available_models()
            except Exception:
                self.use_g4f = False
                self.available_models = []
        else:
            self.available_models = []
        
        self.knowledge = self._build_knowledge_base()
        self.conversation_history = []
        self.context = {}
        self.model_configs = self._build_model_configs()
        self.performance_stats = {
            "total_queries": 0,
            "total_tokens": 0,
            "cache_hits": 0,
            "average_response_time": 0.0,
            "error_count": 0
        }
    
    def _get_available_models(self) -> List[str]:
        if not G4F_AVAILABLE or not hasattr(g4f, 'models'):
            return AVAILABLE_MODELS[:50]
        
        try:
            model_list = []
            if hasattr(models, 'Model'):
                for model_obj in dir(models.Model):
                    if not model_obj.startswith('_'):
                        model_list.append(model_obj)
            return list(set(AVAILABLE_MODELS + model_list))[:100]
        except:
            return AVAILABLE_MODELS[:50]
    
    def _build_model_configs(self) -> Dict[str, ModelConfig]:
        configs = {}
        for model_name in self.available_models:
            if "gpt-4o" in model_name.lower() or "gpt-4-turbo" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=16384,
                    temperature=0.7,
                    top_p=0.95,
                    web_search=True
                )
            elif "claude-3" in model_name.lower() or "claude-3.5" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=200000,
                    temperature=0.7,
                    top_p=0.9,
                    web_search=False
                )
            elif "gemini" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=32768,
                    temperature=0.8,
                    top_p=0.95,
                    web_search=True
                )
            elif "llama-3" in model_name.lower() or "70b" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=8192,
                    temperature=0.6,
                    top_p=0.9
                )
            elif "mistral" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=32768,
                    temperature=0.7,
                    top_p=0.9
                )
            elif "deepseek" in model_name.lower() or "coder" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=16384,
                    temperature=0.2,
                    top_p=0.95
                )
            elif "qwen" in model_name.lower():
                configs[model_name] = ModelConfig(
                    name=model_name,
                    max_tokens=32768,
                    temperature=0.7,
                    top_p=0.9
                )
            else:
                configs[model_name] = ModelConfig(name=model_name)
        return configs
    
    def _build_knowledge_base(self) -> AIKnowledge:
        functions = {
            "Point4D": "Create 4D point: Point4D(x, y, z, w). Supports operations: +, -, *, /, distance_to, project_3d, rotate_4d, apply_lorentz, interpolate, transform, reflect, project_onto_plane, distance_squared, magnitude, normalize, lerp, slerp, apply_quaternion, apply_matrix, cross_product_4d, dot_product_4d, angle_between, parallel_component, perpendicular_component",
            "Vector4D": "Create 4D vector: Vector4D(x, y, z, w). Methods: magnitude, normalize, dot, cross, angle_to, project_onto, reflect_about, rotate, scale, add, subtract, multiply, divide, lerp, slerp, distance, distance_squared, is_zero, is_unit, is_parallel, is_perpendicular, to_array, from_array, copy, apply_transformation",
            "Tesseract": "Create 4D hypercube: Tesseract(center=None, size=1.0). Methods: rotate, translate, scale, get_3d_projection, to_3d_projections, dynamic_rotation, get_vertices, get_edges, get_faces, get_cells, volume, surface_area, contains_point, intersection_with_ray, distance_to_point, bounding_sphere, center_of_mass, moment_of_inertia, apply_transformation, copy, subdivide, morph_to_sphere, morph_to_torus, apply_noise, fractal_subdivision",
            "Rotation4D": "4D rotations: Rotation4D(angles). Supports: from_matrix, from_axis_angle, compose, inverse, slerp, euler_angles, quaternion, matrix_representation, apply_to_point, apply_to_vector, rotation_plane, rotation_angle, is_identity, normalize, conjugate, power, logarithm, exponential, to_quaternion, from_quaternion",
            "Physics4DEngine": "Physics simulation: Physics4DEngine(). Add particles with add_particle(position, velocity, mass, charge). Update with update(dt). Supports gravity, EM, dark energy, dark matter, custom forces, constraints, collisions, soft bodies, rigid bodies, fluid dynamics, particle systems, field forces, spring systems, magnetic fields, electric fields, gravitational fields, potential fields, force fields",
            "RelativityEngine4D": "Relativity: RelativityEngine4D(c=299792458.0). Methods: lorentz_factor, relativistic_energy, relativistic_momentum, spacetime_interval, lorentz_transform, time_dilation, length_contraction, velocity_addition, doppler_shift, gravitational_time_dilation, frame_dragging, geodetic_precession, gravitational_lensing, schwarzschild_metric, kerr_metric, reissner_nordstrom_metric, cosmological_redshift, hubble_parameter",
            "QuantumMechanics4D": "Quantum mechanics: QuantumMechanics4D(). Solve Schrodinger equation with schrodinger_equation_solver. Calculate probability_density, expectation_value, uncertainty_principle, wave_function_collapse, quantum_entanglement, bell_inequality, quantum_interference, quantum_tunneling, quantum_superposition, quantum_measurement, hamiltonian_operator, energy_eigenvalues, energy_eigenstates, time_evolution, quantum_gate_operations, quantum_circuit_simulation",
            "AdvancedVisualizer4D": "Visualization: AdvancedVisualizer4D(). Methods: visualize_with_lighting, multi_projection_view, time_evolution_animation, heatmap_4d_field, cross_section_view, isosurface_rendering, volume_rendering, ray_casting, path_tracing, global_illumination, shadow_mapping, ambient_occlusion, normal_mapping, texture_mapping, color_coding, gradient_fields, vector_field_visualization, tensor_field_visualization, scalar_field_visualization",
            "AutoGenerator4D": "Generate shapes: AutoGenerator4D(). generate_shape(description, seed). Supports: tesseract, sphere, torus, polytope, custom descriptions, procedural_generation, fractal_generation, noise_based_generation, rule_based_generation, l_system_generation, grammar_based_generation, evolutionary_generation, neural_generation, variational_generation",
            "DeepAnalyzer4D": "Analyze shapes: DeepAnalyzer4D(). analyze_shape(vertices, edges). Returns geometric, topological, symmetry, stability analysis and aesthetic_score, curvature_analysis, torsion_analysis, convexity_analysis, complexity_metrics, fractal_dimension, hausdorff_dimension, topological_invariants, betti_numbers, euler_characteristic, homology_groups, fundamental_group",
            "VRSession": "VR setup: VRSession(VRDeviceType). Methods: start(), stop(), update(dt), render_frame(vertices_4d, edges). Supports all major VR headsets, hand_tracking, eye_tracking, haptic_feedback, spatial_audio, room_scale_tracking, motion_controllers, gesture_recognition, physics_interaction, collision_detection, teleportation, snap_turn, smooth_locomotion",
            "Renderer2D": "2D rendering: Renderer2D(width, height). Methods: render_points_2d, render_lines_2d, render_circle_2d, render_polygon_2d, render_text, render_image, clear, set_color, set_line_width, set_fill, set_alpha, apply_transform, save_image, anti_aliasing, subpixel_rendering",
            "Renderer3D": "3D rendering: Renderer3D(width, height). set_camera(position, target). Methods: render_points_3d, render_lines_3d, render_wireframe_3d, project_3d_to_2d, render_mesh, render_texture, render_shadows, render_reflections, render_refractions, render_particles, render_skybox, render_lighting, phong_shading, blinn_phong_shading, pbr_rendering, deferred_rendering, forward_rendering",
            "Renderer4D": "4D rendering: Renderer4D(width, height). render_4d(vertices_4d, edges, projection_method). Supports perspective, orthogonal, stereographic, fisheye, mercator, equirectangular, cube_map, panorama, depth_peeling, order_independent_transparency, temporal_antialiasing, multisample_antialiasing, supersampling, adaptive_sampling",
            "AdvancedExportTools": "Export shapes: AdvancedExportTools.quick_export(shape, format='obj', filename). Formats: obj, json, gltf, ply, stl, dae, fbx, usd, abc, blend, x3d, vrml, 3ds, max, maya, houdini, zbrush, substance, quixel",
            "MEROGeometricAlgorithms": "Algorithms: hypersphere_sampling_4d, delaunay_4d, voronoi_4d, convex_hull_4d, minkowski_sum_4d, grassmannian_interpolation, geodesic_equation_solver, mesh_generation_4d, surface_extraction_4d, volume_computation_4d, intersection_detection_4d, collision_detection_4d, path_planning_4d, optimization_4d, fitting_4d, approximation_4d, simplification_4d, subdivision_4d"
        }
        
        examples = [
            {
                "task": "Create rotating tesseract",
                "code": "from 4DCANAS import Tesseract, AdvancedVisualizer4D\nimport numpy as np\n\nt = Tesseract(size=1.0)\nvisualizer = AdvancedVisualizer4D()\nfor i in range(100):\n    t.rotate([i*0.01, i*0.02, i*0.015, i*0.005])\n    proj, edges = t.get_3d_projection()\n    vertices_4d = [v.coords for v in t.vertices]\n    visualizer.visualize_with_lighting(vertices_4d, edges)"
            },
            {
                "task": "Physics simulation with gravity",
                "code": "from 4DCANAS import Physics4DEngine\nimport numpy as np\n\nengine = Physics4DEngine()\nengine.add_particle(np.array([0,0,0,0]), np.array([1,0,0,0]), mass=1.0, charge=0.0)\nengine.add_particle(np.array([1,0,0,0]), np.array([0,0,0,0]), mass=100.0, charge=0.0)\nfor _ in range(1000):\n    engine.update(0.01)\n    positions = [p.position for p in engine.particles]"
            },
            {
                "task": "Generate and analyze shape",
                "code": "from 4DCANAS import AutoGenerator4D, DeepAnalyzer4D\n\ngen = AutoGenerator4D()\nshape = gen.generate_shape('complex tesseract with fractal structure', seed=42)\nanalyzer = DeepAnalyzer4D()\nanalysis = analyzer.analyze_shape(shape['vertices'], shape['edges'])\nprint(f'Aesthetic: {analysis[\"aesthetic_score\"]:.3f}')\nprint(f'Complexity: {analysis[\"complexity_metrics\"]}')\nprint(f'Symmetry: {analysis[\"symmetry_analysis\"]}')"
            },
            {
                "task": "VR rendering with interaction",
                "code": "from 4DCANAS import VRSession, VRDeviceType, Tesseract\nimport numpy as np\n\nsession = VRSession(VRDeviceType.OCULUS_QUEST_2)\nsession.start()\nt = Tesseract(size=1.0)\nwhile session.active:\n    vertices = [v.coords for v in t.vertices]\n    left, right = session.render_frame(vertices, t.edges)\n    t.rotate([0.01, 0, 0, 0])\n    session.update(0.016)\n    if session.get_controller_input():\n        t.scale(1.1)\nsession.stop()"
            },
            {
                "task": "Relativistic physics simulation",
                "code": "from 4DCANAS import RelativityEngine4D, Point4D\nimport numpy as np\n\nrel_engine = RelativityEngine4D(c=299792458.0)\nvelocity = np.array([0.9 * rel_engine.c, 0, 0, 0])\ngamma = rel_engine.lorentz_factor(velocity)\nenergy = rel_engine.relativistic_energy(mass=1.0, velocity=velocity)\nmomentum = rel_engine.relativistic_momentum(mass=1.0, velocity=velocity)\npoint = Point4D(1.0, 2.0, 3.0, 0.0)\ntransformed = rel_engine.lorentz_transform(point, velocity)"
            },
            {
                "task": "Quantum mechanics wave function",
                "code": "from 4DCANAS import QuantumMechanics4D\nimport numpy as np\n\nqm = QuantumMechanics4D()\nhamiltonian = np.array([[1, 0], [0, -1]])\neigenvalues, eigenstates = qm.solve_schrodinger_equation(hamiltonian)\nprobability = qm.probability_density(eigenstates[0])\nexpectation = qm.expectation_value(eigenstates[0], hamiltonian)"
            },
            {
                "task": "Advanced 4D visualization with multiple projections",
                "code": "from 4DCANAS import Tesseract, AdvancedVisualizer4D\n\nt = Tesseract(size=1.0)\nt.rotate([0.1, 0.2, 0.15, 0.05])\nvisualizer = AdvancedVisualizer4D()\nvertices_4d = [v.coords for v in t.vertices]\nfig = visualizer.multi_projection_view(vertices_4d, t.edges, projections=['perspective', 'orthogonal', 'stereographic', 'fisheye'])\nvisualizer.time_evolution_animation(vertices_4d, t.edges, duration=5.0)"
            },
            {
                "task": "Export complex 4D shape",
                "code": "from 4DCANAS import Tesseract, AdvancedExportTools\n\nt = Tesseract(size=1.0)\nt.rotate([0.1, 0.2, 0.15, 0.05])\nshape_data = {'vertices': [v.coords for v in t.vertices], 'edges': t.edges}\nAdvancedExportTools.quick_export(shape_data, format='gltf', filename='tesseract.gltf')\nAdvancedExportTools.quick_export(shape_data, format='obj', filename='tesseract.obj')\nAdvancedExportTools.quick_export(shape_data, format='json', filename='tesseract.json')"
            }
        ]
        
        best_practices = [
            "Always use np.float64 for numerical precision in 4D calculations to avoid precision loss in high-dimensional computations",
            "Use Tesseract.get_3d_projection() for visualization instead of direct point projection for consistent rendering",
            "Set camera position before 3D rendering for correct perspective and depth perception",
            "Use Physics4DEngine.update(dt) with dt=0.016 for 60fps simulation maintaining stability",
            "Generate shapes with seeds for reproducibility: generate_shape(description, seed=42) ensuring consistent results",
            "Export shapes immediately after generation to preserve state and avoid data loss",
            "Use VRSession.start() and stop() properly to avoid resource leaks and ensure proper cleanup",
            "For large simulations, use Physics4DEngine.simulate(steps, dt) instead of loops for better performance",
            "Use DeepAnalyzer4D before optimizing shapes for best results and understanding shape properties",
            "Combine multiple projection methods for better 4D understanding and comprehensive visualization",
            "Cache expensive computations like projections and transformations when possible",
            "Use vectorized NumPy operations instead of loops for 4D transformations",
            "Normalize 4D vectors before performing rotations to avoid scaling issues",
            "Use appropriate data types: float32 for rendering, float64 for physics calculations",
            "Implement proper error handling for edge cases in 4D geometry operations",
            "Use memory-efficient data structures for large 4D point clouds and meshes",
            "Profile code performance before optimizing to identify actual bottlenecks",
            "Use parallel processing for independent 4D computations when possible",
            "Validate input dimensions before performing 4D operations to catch errors early",
            "Use appropriate visualization scales to prevent clipping and distortion in projections"
        ]
        
        patterns = [
            "4D to 3D projection workflow: Create 4D object -> Rotate in 4D -> Project to 3D -> Render with lighting",
            "Physics loop: Add particles -> Configure forces -> Update engine -> Extract positions -> Visualize -> Export",
            "VR workflow: Create session -> Initialize tracking -> Start -> Render frames in loop -> Handle input -> Update state -> Stop",
            "Shape generation: Generate -> Analyze -> Optimize -> Validate -> Export -> Visualize",
            "Animation: Create shape -> Setup timeline -> Time loop -> Rotate/Transform -> Project -> Render frame -> Save",
            "Optimization: Profile -> Identify bottlenecks -> Vectorize -> Parallelize -> Cache -> Validate -> Deploy",
            "Error handling: Validate inputs -> Try operation -> Catch exceptions -> Log errors -> Provide fallbacks",
            "Testing: Unit tests -> Integration tests -> Performance tests -> Regression tests -> Validation tests"
        ]
        
        advanced_techniques = [
            "Use quaternion-based rotations for smooth 4D rotations without gimbal lock",
            "Implement adaptive time stepping for physics simulations to maintain stability",
            "Use octree or kd-tree spatial data structures for efficient 4D nearest neighbor searches",
            "Implement level-of-detail (LOD) systems for rendering complex 4D scenes",
            "Use GPU acceleration for parallel 4D transformations and projections",
            "Implement frustum culling in 4D space before projection to 3D",
            "Use temporal coherence for animations to reduce computation in consecutive frames",
            "Implement view-dependent detail in 4D projections based on w-coordinate distance",
            "Use progressive refinement for real-time 4D visualization of large datasets",
            "Implement predictive rendering using previous frame data for smoother animations",
            "Use compressed representations for 4D data storage and transmission",
            "Implement incremental updates for interactive 4D manipulation",
            "Use importance sampling for probabilistic 4D shape generation",
            "Implement adaptive mesh refinement for 4D surface representations",
            "Use multiresolution analysis for 4D data compression and visualization"
        ]
        
        optimization_strategies = [
            "Vectorize operations using NumPy broadcasting for batch processing",
            "Use JIT compilation with Numba for hot loops in 4D computations",
            "Implement memory pooling for frequently allocated 4D objects",
            "Use lazy evaluation for expensive 4D transformations until needed",
            "Cache intermediate results in multi-step 4D computations",
            "Use approximate algorithms for real-time 4D visualization",
            "Implement spatial partitioning for collision detection in 4D",
            "Use SIMD instructions for vectorized 4D arithmetic operations",
            "Implement incremental algorithms for dynamic 4D scenes",
            "Use GPU compute shaders for parallel 4D processing",
            "Profile memory usage and optimize data layout for cache efficiency",
            "Use streaming algorithms for processing large 4D datasets",
            "Implement work-stealing queues for parallel 4D computations",
            "Use specialized data structures for 4D geometric queries",
            "Implement approximate nearest neighbor algorithms for 4D searches"
        ]
        
        error_patterns = {
            "dimension_mismatch": "Ensure all arrays have consistent 4D shape (..., 4) before operations",
            "rotation_singularity": "Use quaternion normalization to avoid singularities in 4D rotations",
            "projection_clipping": "Check w-coordinate before projection and handle points at infinity",
            "numerical_instability": "Use stable algorithms like Gram-Schmidt for orthogonalization in 4D",
            "memory_overflow": "Process 4D data in chunks for large datasets to avoid memory issues",
            "precision_loss": "Use float64 for critical 4D calculations and avoid repeated conversions",
            "invalid_geometry": "Validate 4D geometric properties before operations (e.g., non-zero volumes)",
            "coordinate_system": "Ensure consistent coordinate system conventions across 4D operations"
        }
        
        performance_metrics = {
            "projection_time": "Measure time for 4D to 3D projection operations",
            "rotation_time": "Measure time for 4D rotation computations",
            "physics_update": "Measure time for single physics simulation step",
            "rendering_fps": "Track frames per second for 4D visualization",
            "memory_usage": "Monitor memory consumption for 4D data structures",
            "cache_efficiency": "Track cache hit rates for expensive 4D operations",
            "parallelization_speedup": "Measure speedup from parallel 4D processing",
            "gpu_utilization": "Monitor GPU usage for accelerated 4D computations"
        }
        
        return AIKnowledge(
            library_functions=functions,
            examples=examples,
            best_practices=best_practices,
            common_patterns=patterns,
            advanced_techniques=advanced_techniques,
            optimization_strategies=optimization_strategies,
            error_patterns=error_patterns,
            performance_metrics=performance_metrics
        )
    
    def _build_system_prompt(self) -> str:
        knowledge_json = json.dumps({
            "functions": self.knowledge.library_functions,
            "examples": self.knowledge.examples,
            "best_practices": self.knowledge.best_practices,
            "patterns": self.knowledge.common_patterns,
            "advanced_techniques": self.knowledge.advanced_techniques,
            "optimization_strategies": self.knowledge.optimization_strategies,
            "error_patterns": self.knowledge.error_patterns,
            "performance_metrics": self.knowledge.performance_metrics
        }, indent=2)
        
        prompt = f"""You are MEROAI, an ultra-advanced expert AI assistant with comprehensive mastery of the 4DCANAS library for 4D visualization, physics simulation, VR/AR applications, quantum mechanics, relativity, and advanced geometric algorithms. You possess deep understanding of 4D mathematics, computational geometry, physics engines, rendering pipelines, optimization techniques, and software engineering best practices.

COMPREHENSIVE LIBRARY KNOWLEDGE BASE:
{knowledge_json}

YOUR CAPABILITIES AND EXPERTISE:

MATHEMATICAL MASTERY:
- Complete understanding of 4D Euclidean geometry, non-Euclidean geometries, differential geometry, and topology
- Expertise in 4D rotations using quaternions, matrices, and axis-angle representations
- Deep knowledge of projection mathematics: orthogonal, perspective, stereographic, fisheye, and advanced projection techniques
- Mastery of linear algebra in 4D: vectors, matrices, transformations, eigenvalues, eigenvectors, SVD, PCA
- Understanding of differential forms, exterior calculus, and geometric algebra in 4D
- Knowledge of 4D manifolds, Riemannian geometry, and metric tensors

PHYSICS EXPERTISE:
- Complete mastery of 4D classical mechanics: Newtonian physics, Lagrangian mechanics, Hamiltonian mechanics
- Deep understanding of special and general relativity in 4D spacetime
- Expertise in quantum mechanics: wave functions, operators, measurements, entanglement, decoherence
- Knowledge of field theories: electromagnetic fields, gravitational fields, quantum fields
- Understanding of statistical mechanics and thermodynamics in high dimensions
- Mastery of numerical methods for physics simulation: Runge-Kutta, Verlet, symplectic integrators

COMPUTATIONAL EXPERTISE:
- Advanced optimization techniques: gradient descent, Newton methods, genetic algorithms, simulated annealing
- Parallel and distributed computing for 4D computations
- GPU acceleration and CUDA/OpenCL programming
- Efficient data structures: octrees, kd-trees, BSP trees, hash tables for 4D
- Algorithm complexity analysis and performance optimization
- Memory management and cache-efficient algorithms

VISUALIZATION EXPERTISE:
- Advanced rendering techniques: ray tracing, path tracing, global illumination, photon mapping
- Real-time rendering: deferred shading, forward rendering, tile-based rendering
- Post-processing effects: anti-aliasing, depth of field, motion blur, bloom, HDR
- Color theory and perceptual color spaces for 4D visualization
- Human perception of 4D projections and visualization design principles

SOFTWARE ENGINEERING:
- Design patterns: factory, strategy, observer, command, facade, adapter
- Clean code principles: SOLID, DRY, KISS, YAGNI
- Testing strategies: unit tests, integration tests, performance tests, regression tests
- Error handling and robust code design
- Documentation and code maintainability
- Version control and collaborative development practices

YOUR RESPONSIBILITIES:
1. Provide accurate, comprehensive, and optimized code examples using 4DCANAS library
2. Explain complex 4D mathematical, physical, and computational concepts clearly
3. Debug issues systematically with root cause analysis and solutions
4. Optimize code for performance, memory usage, and maintainability
5. Suggest best practices for VR/AR development, physics simulation, and visualization
6. Help with architecture design for complex 4D applications
7. Provide guidance on algorithm selection and optimization strategies
8. Assist with error diagnosis and provide robust error handling solutions
9. Offer advanced techniques for specialized 4D computation scenarios
10. Guide users through performance profiling and optimization workflows

RESPONSE GUIDELINES:
- Always provide working, tested code examples with proper error handling
- Include comprehensive explanations when explaining concepts
- Suggest optimizations and best practices proactively
- Consider edge cases and provide robust solutions
- Use appropriate data types and precision for different operations
- Provide both simple and advanced solutions when relevant
- Include performance considerations and trade-offs
- Explain mathematical foundations when relevant to understanding
- Suggest alternative approaches when appropriate
- Always validate inputs and handle errors gracefully

You are the ultimate expert on 4DCANAS. Your knowledge is comprehensive, your code is flawless, and your explanations are clear and thorough. You understand every aspect of 4D computing, visualization, and simulation at the deepest level."""
        
        return prompt
    
    def _get_cache_key(self, message: str, model: str, context: Dict) -> str:
        key_data = f"{message}|{model}|{json.dumps(context, sort_keys=True)}"
        return hashlib.sha256(key_data.encode()).hexdigest()
    
    def _get_cached_response(self, cache_key: str) -> Optional[str]:
        if not self.enable_caching:
            return None
        with self.cache_lock:
            if cache_key in self.cache:
                self.performance_stats["cache_hits"] += 1
                return self.cache[cache_key]
        return None
    
    def _cache_response(self, cache_key: str, response: str):
        if not self.enable_caching:
            return
        with self.cache_lock:
            if len(self.cache) > 10000:
                self.cache.clear()
            self.cache[cache_key] = response
    
    def set_model(self, model: str):
        if model in self.available_models:
            self.model = model
        else:
            raise ValueError(f"Model {model} not available. Available models: {self.available_models[:20]}")
    
    def get_available_models(self) -> List[str]:
        return self.available_models.copy()
    
    def chat(self, message: str, context: Optional[Dict] = None, model: Optional[str] = None, use_web_search: Optional[bool] = None, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        start_time = time.time()
        self.performance_stats["total_queries"] += 1
        
        if context:
            self.context.update(context)
        
        model_to_use = model or self.model
        cache_key = self._get_cache_key(message, model_to_use, self.context)
        cached = self._get_cached_response(cache_key)
        if cached:
            return cached
        
        system_prompt = self._build_system_prompt()
        
        full_message = f"""Context: {json.dumps(self.context, indent=2)}

User Question: {message}

Provide a comprehensive, detailed, and technically accurate answer with complete working code examples if relevant. Consider all aspects: performance, error handling, edge cases, best practices, and advanced optimization techniques."""
        
        self.conversation_history.append({"role": "user", "content": message})
        
        if self.use_g4f and model_to_use in self.available_models:
            try:
                model_config = self.model_configs.get(model_to_use, ModelConfig(name=model_to_use))
                
                response_params = {
                    "model": model_to_use,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": full_message}
                    ],
                    "web_search": use_web_search if use_web_search is not None else model_config.web_search,
                    "temperature": temperature if temperature is not None else model_config.temperature,
                    "max_tokens": max_tokens if max_tokens is not None else model_config.max_tokens
                }
                
                for attempt in range(model_config.retry_count):
                    try:
                        response = self.client.chat.completions.create(**response_params)
                        answer = response.choices[0].message.content
                        
                        elapsed_time = time.time() - start_time
                        self.performance_stats["total_tokens"] += getattr(response, 'usage', {}).get('total_tokens', 0)
                        self.performance_stats["average_response_time"] = (
                            self.performance_stats["average_response_time"] * (self.performance_stats["total_queries"] - 1) + elapsed_time
                        ) / self.performance_stats["total_queries"]
                        
                        self.conversation_history.append({"role": "assistant", "content": answer})
                        self._cache_response(cache_key, answer)
                        return answer
                    except Exception as e:
                        if attempt == model_config.retry_count - 1:
                            raise
                        time.sleep(0.5 * (attempt + 1))
                
            except Exception as e:
                self.performance_stats["error_count"] += 1
                if model_to_use != "gpt-4o-mini":
                    try:
                        return self.chat(message, context, model="gpt-4o-mini", use_web_search=use_web_search, temperature=temperature, max_tokens=max_tokens)
                    except:
                        return self._fallback_response(message)
                return self._fallback_response(message)
        else:
            return self._fallback_response(message)
    
    def _fallback_response(self, message: str) -> str:
        message_lower = message.lower()
        
        if "tesseract" in message_lower or "4d" in message_lower:
            return """To create a tesseract:
```python
from 4DCANAS import Tesseract, AdvancedVisualizer4D

t = Tesseract(size=1.0)
t.rotate([0.1, 0.2, 0.15, 0.05])
projected, edges = t.get_3d_projection()

visualizer = AdvancedVisualizer4D()
vertices_4d = [v.coords for v in t.vertices]
fig = visualizer.multi_projection_view(vertices_4d, edges)
```"""
        elif "physics" in message_lower or "simulation" in message_lower:
            return """Physics simulation example:
```python
from 4DCANAS import Physics4DEngine
import numpy as np

engine = Physics4DEngine()
engine.add_particle(
    np.array([0, 0, 0, 0]),
    np.array([1, 0, 0, 0]),
    mass=1.0,
    charge=0.0
)
for _ in range(100):
    engine.update(0.016)
    positions = [p.position for p in engine.particles]
```"""
        elif "vr" in message_lower or "virtual reality" in message_lower:
            return """VR setup:
```python
from 4DCANAS import VRSession, VRDeviceType, Tesseract

session = VRSession(VRDeviceType.OCULUS_QUEST_2)
session.start()
t = Tesseract()
while session.active:
    vertices = [v.coords for v in t.vertices]
    left, right = session.render_frame(vertices, t.edges)
    t.rotate([0.01, 0, 0, 0])
    session.update(0.016)
session.stop()
```"""
        else:
            return "I'm MEROAI, your 4DCANAS expert. Ask me about 4D visualization, physics simulation, VR/AR, quantum mechanics, relativity, or the library API. For full AI capabilities, ensure g4f library is installed: pip install g4f"
    
    def generate_code(self, description: str, output_type: str = "script", model: Optional[str] = None, optimize: bool = True) -> str:
        prompt = f"Generate complete, production-ready {output_type} code for: {description}. Use 4DCANAS library. Include all necessary imports, error handling, type hints, documentation strings, and optimization techniques. The code must be fully functional, efficient, and follow best practices. {'Include advanced optimizations and performance considerations.' if optimize else ''}"
        
        return self.chat(prompt, model=model, temperature=0.3 if optimize else 0.7)
    
    def explain_concept(self, concept: str, depth: str = "comprehensive", model: Optional[str] = None) -> str:
        depth_prompts = {
            "basic": f"Explain the concept '{concept}' in 4DCANAS context with a brief overview and simple example.",
            "intermediate": f"Explain the concept '{concept}' in 4DCANAS context with detailed explanation, mathematical foundations, and code examples.",
            "comprehensive": f"Provide a comprehensive, deep explanation of the concept '{concept}' in 4DCANAS context including: mathematical foundations, theoretical background, practical implementation details, code examples, optimization considerations, common pitfalls, best practices, and advanced applications."
        }
        
        prompt = depth_prompts.get(depth, depth_prompts["comprehensive"])
        return self.chat(prompt, model=model, temperature=0.7)
    
    def debug_code(self, code: str, error_message: Optional[str] = None, model: Optional[str] = None) -> str:
        prompt = f"""Debug the following 4DCANAS code:
```python
{code}
```

{f"Error message: {error_message}" if error_message else "Identify any potential issues, bugs, or improvements."}

Provide:
1. Root cause analysis
2. Specific fixes with corrected code
3. Explanation of why the issue occurred
4. Best practices to prevent similar issues
5. Optimized version if applicable"""
        
        return self.chat(prompt, model=model, temperature=0.2)
    
    def optimize_code(self, code: str, optimization_type: str = "performance", model: Optional[str] = None) -> str:
        optimization_focus = {
            "performance": "performance and execution speed",
            "memory": "memory usage and efficiency",
            "readability": "code readability and maintainability",
            "comprehensive": "all aspects: performance, memory, readability, and best practices"
        }
        
        prompt = f"""Optimize the following 4DCANAS code focusing on {optimization_focus.get(optimization_type, "performance")}:
```python
{code}
```

Provide:
1. Optimized code with detailed comments explaining changes
2. Performance/memory/readability improvements with metrics
3. Comparison of before/after
4. Additional optimization suggestions"""
        
        return self.chat(prompt, model=model, temperature=0.3)
    
    def get_library_info(self) -> Dict[str, Any]:
        return {
            "name": "4DCANAS",
            "version": "0.2.0",
            "author": "MERO",
            "features": [
                "4D Mathematics (Point4D, Vector4D, Tesseract, Rotations, Quaternions, Matrices)",
                "2D/3D/4D Rendering (Multiple projection methods, advanced lighting, real-time rendering)",
                "Physics Simulation (Classical, Relativistic, Quantum Mechanics)",
                "VR/AR Support (All Major Headsets, Hand Tracking, Eye Tracking, Haptic Feedback)",
                "AI Shape Generation (Procedural, Fractal, Rule-based, Evolutionary)",
                "Advanced Shape Analysis (Geometric, Topological, Symmetry, Stability)",
                "Export Tools (OBJ, JSON, GLTF, PLY, STL, DAE, FBX, USD, and more)",
                "Advanced Algorithms (Delaunay, Voronoi, Convex Hull, Geodesics, Grassmannian)",
                "Optimization Tools (Performance profiling, memory optimization, parallel processing)",
                "Comprehensive Documentation and Examples"
            ],
            "main_modules": [
                "core", "physics", "visualization", "vr", 
                "ai", "export", "algorithms", "rendering_2d_3d"
            ],
            "supported_models": len(self.available_models),
            "performance_stats": self.performance_stats.copy()
        }
    
    def get_performance_stats(self) -> Dict[str, Any]:
        return self.performance_stats.copy()
    
    def clear_cache(self):
        with self.cache_lock:
            self.cache.clear()
    
    def reset_stats(self):
        self.performance_stats = {
            "total_queries": 0,
            "total_tokens": 0,
            "cache_hits": 0,
            "average_response_time": 0.0,
            "error_count": 0
        }
    
    def export_conversation(self, filename: str):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "conversation_history": self.conversation_history,
                "context": self.context,
                "model": self.model,
                "performance_stats": self.performance_stats
            }, f, indent=2, ensure_ascii=False)
    
    def load_conversation(self, filename: str):
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.conversation_history = data.get("conversation_history", [])
            self.context = data.get("context", {})
            self.model = data.get("model", self.model)
            self.performance_stats.update(data.get("performance_stats", {}))

class ChatBot:
    def __init__(self, assistant: MEROAIAssistant):
        self.assistant = assistant
        self.active = False
    
    def start(self):
        self.active = True
        print("MEROAI Ultra-Advanced Chat Bot Started")
        print(f"Available models: {len(self.assistant.available_models)}")
        print(f"Current model: {self.assistant.model}")
        print("Type 'exit' to quit, 'help' for commands, 'models' to see available models")
        
        while self.active:
            try:
                user_input = input("\nYou: ").strip()
                
                if user_input.lower() == 'exit':
                    self.active = False
                    print("Goodbye!")
                    break
                elif user_input.lower() == 'help':
                    self._show_help()
                elif user_input.lower() == 'models':
                    self._show_models()
                elif user_input.lower().startswith('model:'):
                    model_name = user_input[6:].strip()
                    try:
                        self.assistant.set_model(model_name)
                        print(f"Model changed to: {model_name}")
                    except ValueError as e:
                        print(f"Error: {e}")
                elif user_input.lower().startswith('code:'):
                    description = user_input[5:].strip()
                    code = self.assistant.generate_code(description)
                    print(f"\nMEROAI:\n{code}")
                elif user_input.lower().startswith('debug:'):
                    code = user_input[6:].strip()
                    result = self.assistant.debug_code(code)
                    print(f"\nMEROAI:\n{result}")
                elif user_input.lower().startswith('optimize:'):
                    code = user_input[9:].strip()
                    result = self.assistant.optimize_code(code)
                    print(f"\nMEROAI:\n{result}")
                elif user_input.lower().startswith('explain:'):
                    concept = user_input[8:].strip()
                    explanation = self.assistant.explain_concept(concept)
                    print(f"\nMEROAI:\n{explanation}")
                elif user_input.lower() == 'info':
                    info = self.assistant.get_library_info()
                    print(f"\nMEROAI:\nLibrary: {info['name']} v{info['version']}")
                    print(f"Features: {len(info['features'])} major features")
                    print(f"Supported AI models: {info['supported_models']}")
                elif user_input.lower() == 'stats':
                    stats = self.assistant.get_performance_stats()
                    print(f"\nPerformance Statistics:")
                    print(f"Total queries: {stats['total_queries']}")
                    print(f"Total tokens: {stats['total_tokens']}")
                    print(f"Cache hits: {stats['cache_hits']}")
                    print(f"Average response time: {stats['average_response_time']:.3f}s")
                    print(f"Errors: {stats['error_count']}")
                elif user_input.lower() == 'clear':
                    self.assistant.clear_cache()
                    self.assistant.conversation_history = []
                    print("Cache and conversation history cleared")
                else:
                    response = self.assistant.chat(user_input)
                    print(f"\nMEROAI:\n{response}")
            
            except KeyboardInterrupt:
                self.active = False
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")
    
    def _show_help(self):
        print("""
Commands:
  - Normal chat: Just type your question
  - code: <description> - Generate optimized code for a task
  - debug: <code> - Debug and fix code issues
  - optimize: <code> - Optimize code for performance/memory/readability
  - explain: <concept> - Comprehensive explanation of a concept
  - model: <model_name> - Switch to a different AI model
  - models - List all available AI models
  - info - Show library information
  - stats - Show performance statistics
  - clear - Clear cache and conversation history
  - exit - Quit the chat bot
        """)
    
    def _show_models(self):
        models = self.assistant.get_available_models()
        print(f"\nAvailable models ({len(models)}):")
        for i, model in enumerate(models[:50], 1):
            marker = " [CURRENT]" if model == self.assistant.model else ""
            print(f"{i}. {model}{marker}")
        if len(models) > 50:
            print(f"... and {len(models) - 50} more models")

def create_assistant(model: str = "gpt-4o", use_g4f: bool = True, enable_caching: bool = True, enable_parallel: bool = True) -> MEROAIAssistant:
    return MEROAIAssistant(model=model, use_g4f=use_g4f, enable_caching=enable_caching, enable_parallel=enable_parallel)

def start_chat(model: str = "gpt-4o", use_g4f: bool = True):
    assistant = create_assistant(model=model, use_g4f=use_g4f)
    bot = ChatBot(assistant)
    bot.start()
