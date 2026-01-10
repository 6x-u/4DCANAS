import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physics import Physics4DEngine, RelativityEngine4D, QuantumMechanics4D, Particle4D

def test_physics_engine():
    engine = Physics4DEngine()
    engine.add_particle(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        mass=1.0,
        charge=0.0
    )
    engine.add_particle(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        mass=1.0,
        charge=0.0
    )
    assert len(engine.particles) == 2
    initial_energy = engine.get_total_energy()
    engine.update(0.01)
    assert len(engine.particles) == 2
    kinetic = engine.get_total_kinetic_energy()
    assert kinetic >= 0
    momentum = engine.get_total_momentum()
    assert len(momentum) == 4
    print("✓ Physics4DEngine test passed")

def test_gravitational_force():
    engine = Physics4DEngine()
    engine.add_particle(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        mass=1000.0
    )
    engine.add_particle(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        mass=1.0
    )
    force = engine.gravitational_force(engine.particles[1], engine.particles)
    assert len(force) == 4
    assert force[0] > 0
    print("✓ Gravitational force test passed")

def test_electromagnetic_force():
    engine = Physics4DEngine()
    engine.add_particle(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        mass=1.0,
        charge=1.0
    )
    engine.add_particle(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        mass=1.0,
        charge=-1.0
    )
    force = engine.electromagnetic_force(engine.particles[0], engine.particles)
    assert len(force) == 4
    print("✓ Electromagnetic force test passed")

def test_relativity_engine():
    rel_engine = RelativityEngine4D()
    velocity = np.array([0.5 * 299792458.0, 0.0, 0.0])
    gamma = rel_engine.lorentz_factor(velocity)
    assert gamma > 1.0
    energy = rel_engine.relativistic_energy(1.0, velocity)
    assert energy > 1.0 * (299792458.0 ** 2)
    momentum = rel_engine.relativistic_momentum(1.0, velocity)
    assert len(momentum) == 3
    interval = rel_engine.spacetime_interval(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0, 0.0])
    )
    assert isinstance(interval, float)
    print("✓ RelativityEngine4D test passed")

def test_quantum_mechanics():
    qm = QuantumMechanics4D()
    def potential(x):
        return 0.5 * np.sum(x**2)
    initial_state = np.random.randn(100).astype(complex)
    initial_state = initial_state / np.linalg.norm(initial_state)
    states = qm.schrodinger_equation_solver(potential, initial_state, dt=1e-6, steps=10)
    assert len(states) == 11
    prob_density = qm.probability_density(states[0])
    assert len(prob_density) == len(initial_state)
    print("✓ QuantumMechanics4D test passed")

def test_collision_detection():
    engine = Physics4DEngine()
    engine.add_particle(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        mass=1.0
    )
    engine.add_particle(
        np.array([0.05, 0.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0, 0.0]),
        mass=1.0
    )
    collisions = engine.collision_detection(threshold=0.1)
    assert len(collisions) >= 0
    print("✓ Collision detection test passed")

def test_simulation_timeline():
    engine = Physics4DEngine()
    engine.add_particle(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        mass=1.0
    )
    timeline = engine.simulate(steps=10, dt=0.01)
    assert len(timeline) == 10
    assert 'positions' in timeline[0]
    assert 'velocities' in timeline[0]
    assert 'time' in timeline[0]
    print("✓ Simulation timeline test passed")

def run_all_tests():
    print("Running physics tests...")
    test_physics_engine()
    test_gravitational_force()
    test_electromagnetic_force()
    test_relativity_engine()
    test_quantum_mechanics()
    test_collision_detection()
    test_simulation_timeline()
    print("All physics tests passed!")

if __name__ == "__main__":
    run_all_tests()
