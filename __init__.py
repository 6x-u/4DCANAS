__version__ = "0.2.0"
__author__ = "MERO"

from .core import (
    Point4D, Point3D, Vector4D, Rotation4D, Tesseract,
    Matrix4D, Quaternion4D, Hyperplane4D
)

from .physics import (
    Physics4DEngine, RelativityEngine4D, QuantumMechanics4D,
    Particle4D, ForceField4D, SpacetimeCurvature4D,
    ElectromagneticField4D, GravitationalWave4D
)

from .visualization import (
    Visualizer4D, AdvancedVisualizer4D, ProjectionEngine,
    Renderer4D, AnimationEngine4D, RealTimeRenderer4D
)

from .ai import (
    PredictiveAI4D, AutoGenerator4D, DeepAnalyzer4D,
    PatternRecognition4D, NeuralField4D, ShapeOptimizer4D
)

from .export import (
    ExportManager, AdvancedExportTools
)

from .algorithms import (
    MEROGeometricAlgorithms, MEROOptimizationEngine,
    MEROFluidDynamics4D, MERONeuralField
)

from .vr import (
    VRSystem, VRRenderer, ARSystem, VRSession, VRDeviceType, VR4DPhysics
)

from .rendering_2d_3d import (
    Renderer2D, Renderer3D, Renderer4D
)

from .ai_assistant import (
    MEROAIAssistant, ChatBot, create_assistant, start_chat
)

from .game_engine import (
    GameEngine4D, GameObject, GameLibrary, create_game_engine, create_game_library
)

from .file_handler import (
    FileHandler4D, create_file_handler
)

__all__ = [
    "Point4D", "Point3D", "Vector4D", "Rotation4D", "Tesseract",
    "Matrix4D", "Quaternion4D", "Hyperplane4D",
    "Physics4DEngine", "RelativityEngine4D", "QuantumMechanics4D",
    "Particle4D", "ForceField4D", "SpacetimeCurvature4D",
    "ElectromagneticField4D", "GravitationalWave4D",
    "Visualizer4D", "AdvancedVisualizer4D", "ProjectionEngine",
    "Renderer4D", "AnimationEngine4D", "RealTimeRenderer4D",
    "PredictiveAI4D", "AutoGenerator4D", "DeepAnalyzer4D",
    "PatternRecognition4D", "NeuralField4D", "ShapeOptimizer4D",
    "ExportManager", "AdvancedExportTools",
    "MEROGeometricAlgorithms", "MEROOptimizationEngine",
    "MEROFluidDynamics4D", "MERONeuralField",
    "VRSystem", "VRRenderer", "ARSystem", "VRSession", "VRDeviceType", "VR4DPhysics",
    "Renderer2D", "Renderer3D", "Renderer4D",
    "MEROAIAssistant", "ChatBot", "create_assistant", "start_chat",
    "GameEngine4D", "GameObject", "GameLibrary", "create_game_engine", "create_game_library",
    "FileHandler4D", "create_file_handler"
]
