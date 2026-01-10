import numpy as np
import torch
from typing import List, Callable, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from scipy.integrate import odeint, solve_ivp
from scipy.optimize import minimize
from .core import Point4D, Vector4D

class ForceType(Enum):
    GRAVITY = "gravity"
    ELECTROMAGNETIC = "electromagnetic"
    WEAK_NUCLEAR = "weak_nuclear"
    STRONG_NUCLEAR = "strong_nuclear"
    DARK_ENERGY = "dark_energy"
    DARK_MATTER = "dark_matter"
    CUSTOM = "custom"

@dataclass
class Particle4D:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    mass: float
    charge: float = 0.0
    spin: float = 0.0
    energy: float = 0.0
    angular_momentum: np.ndarray = None
    force_history: List[np.ndarray] = None
    
    def __post_init__(self):
        if self.angular_momentum is None:
            self.angular_momentum = np.zeros(6)
        if self.force_history is None:
            self.force_history = []

class Physics4DEngine:
    def __init__(self, gravity_vector: Optional[np.ndarray] = None, 
                 damping: float = 0.999, use_gpu: bool = False,
                 time_step: float = 0.001, solver: str = 'rk4'):
        self.gravity = gravity_vector if gravity_vector is not None else np.array([0, -9.81, 0, 0], dtype=np.float64)
        self.damping = float(damping)
        self.particles: List[Particle4D] = []
        self.forces: Dict[str, Callable] = {}
        self.time = 0.0
        self.use_gpu = use_gpu
        self.time_step = float(time_step)
        self.solver = solver
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        self.G = 6.67430e-11
        self.k_e = 8.9875517923e9
        self.epsilon_0 = 8.8541878128e-12
        self.mu_0 = 1.25663706212e-6
        self.c = 299792458.0
        self.dark_energy_density = 6.9e-27
        self.dark_matter_density = 2.24e-27
    
    def add_particle(self, position: np.ndarray, velocity: np.ndarray, 
                    mass: float, charge: float = 0.0, spin: float = 0.0):
        particle = Particle4D(
            position=position.astype(np.float64),
            velocity=velocity.astype(np.float64),
            acceleration=np.zeros(4, dtype=np.float64),
            mass=float(mass),
            charge=float(charge),
            spin=float(spin),
            energy=0.5 * mass * np.dot(velocity, velocity)
        )
        self.particles.append(particle)
    
    def add_force(self, name: str, force_function: Callable[[Particle4D, List[Particle4D], float], np.ndarray]):
        self.forces[name] = force_function
    
    def gravitational_force(self, particle: Particle4D, others: List[Particle4D], 
                           G: Optional[float] = None) -> np.ndarray:
        if G is None:
            G = self.G
        force = np.zeros(4, dtype=np.float64)
        for other in others:
            if other is particle:
                continue
            diff = other.position - particle.position
            distance = np.linalg.norm(diff) + 1e-15
            if distance < 1e-10:
                continue
            f_magnitude = G * particle.mass * other.mass / (distance ** 3)
            force += f_magnitude * diff
        return force
    
    def electromagnetic_force(self, particle: Particle4D, others: List[Particle4D],
                             k: Optional[float] = None) -> np.ndarray:
        if particle.charge == 0:
            return np.zeros(4, dtype=np.float64)
        if k is None:
            k = self.k_e
        force = np.zeros(4, dtype=np.float64)
        for other in others:
            if other is particle or other.charge == 0:
                continue
            diff = other.position - particle.position
            distance = np.linalg.norm(diff) + 1e-15
            if distance < 1e-10:
                continue
            f_magnitude = k * particle.charge * other.charge / (distance ** 3)
            force += f_magnitude * diff
        return force
    
    def lorentz_force(self, particle: Particle4D, electric_field: np.ndarray,
                     magnetic_field: np.ndarray) -> np.ndarray:
        if particle.charge == 0:
            return np.zeros(4, dtype=np.float64)
        electric_force = particle.charge * electric_field.astype(np.float64)
        v_3d = particle.velocity[:3]
        B_3d = magnetic_field[:3] if len(magnetic_field) >= 3 else np.array([magnetic_field[0], 0, 0])
        magnetic_force_3d = particle.charge * np.cross(v_3d, B_3d)
        magnetic_force = np.concatenate([magnetic_force_3d, np.array([0.0])])
        return electric_force + magnetic_force
    
    def dark_energy_force(self, particle: Particle4D, others: List[Particle4D],
                         time: float) -> np.ndarray:
        r = np.linalg.norm(particle.position)
        if r < 1e-10:
            return np.zeros(4, dtype=np.float64)
        repulsive_magnitude = self.dark_energy_density * (r ** 2) * particle.mass
        direction = particle.position / r
        return repulsive_magnitude * direction
    
    def dark_matter_force(self, particle: Particle4D, others: List[Particle4D],
                         time: float) -> np.ndarray:
        force = np.zeros(4, dtype=np.float64)
        for other in others:
            if other is particle:
                continue
            diff = other.position - particle.position
            distance = np.linalg.norm(diff) + 1e-15
            if distance < 1e-10:
                continue
            dark_mass = other.mass * self.dark_matter_density
            f_magnitude = self.G * particle.mass * dark_mass / (distance ** 3)
            force += f_magnitude * diff
        return force
    
    def viscous_drag(self, particle: Particle4D, drag_coefficient: float = 0.1) -> np.ndarray:
        return -drag_coefficient * particle.velocity.astype(np.float64)
    
    def spring_force(self, particle: Particle4D, anchor: np.ndarray, 
                    spring_constant: float = 100.0) -> np.ndarray:
        displacement = particle.position - anchor
        return -spring_constant * displacement
    
    def pressure_gradient_force(self, particle: Particle4D, 
                               pressure_field: Callable[[np.ndarray], float],
                               epsilon: float = 1e-6) -> np.ndarray:
        grad = np.zeros(4, dtype=np.float64)
        for i in range(4):
            pos_plus = particle.position.copy()
            pos_minus = particle.position.copy()
            pos_plus[i] += epsilon
            pos_minus[i] -= epsilon
            grad[i] = (pressure_field(pos_plus) - pressure_field(pos_minus)) / (2 * epsilon)
        return -grad * particle.mass
    
    def _rk4_step(self, dt: float):
        def derivatives(y, t):
            n = len(self.particles)
            dy = np.zeros((n, 8))
            positions = y[:, :4]
            velocities = y[:, 4:]
            for i, particle in enumerate(self.particles):
                particle.position = positions[i]
                particle.velocity = velocities[i]
                accel = self._compute_acceleration(particle)
                dy[i, :4] = velocities[i]
                dy[i, 4:] = accel
            return dy
        
        y0 = np.zeros((len(self.particles), 8))
        for i, p in enumerate(self.particles):
            y0[i, :4] = p.position
            y0[i, 4:] = p.velocity
        
        t_span = [0, dt]
        sol = solve_ivp(derivatives, t_span, y0.flatten(), method='RK45', dense_output=True)
        final = sol.y[:, -1].reshape((len(self.particles), 8))
        for i, particle in enumerate(self.particles):
            particle.position = final[i, :4]
            particle.velocity = final[i, 4:]
            particle.velocity *= self.damping
    
    def _compute_acceleration(self, particle: Particle4D) -> np.ndarray:
        total_force = np.zeros(4, dtype=np.float64)
        total_force += self.gravity * particle.mass
        
        grav_force = self.gravitational_force(particle, self.particles)
        total_force += grav_force
        
        em_force = self.electromagnetic_force(particle, self.particles)
        total_force += em_force
        
        dark_e_force = self.dark_energy_force(particle, self.particles, self.time)
        total_force += dark_e_force
        
        dark_m_force = self.dark_matter_force(particle, self.particles, self.time)
        total_force += dark_m_force
        
        for force_name, force_func in self.forces.items():
            try:
                force = force_func(particle, self.particles, self.time)
                if isinstance(force, np.ndarray) and force.shape == (4,):
                    total_force += force
            except:
                pass
        
        if particle.mass > 0:
            acceleration = total_force / particle.mass
        else:
            acceleration = np.zeros(4, dtype=np.float64)
        
        particle.force_history.append(total_force.copy())
        if len(particle.force_history) > 1000:
            particle.force_history.pop(0)
        
        return acceleration
    
    def update(self, dt: Optional[float] = None):
        if dt is None:
            dt = self.time_step
        
        if self.solver == 'rk4':
            self._rk4_step(dt)
        else:
            for particle in self.particles:
                particle.acceleration = self._compute_acceleration(particle)
                particle.velocity += particle.acceleration * dt
                particle.velocity *= self.damping
                particle.position += particle.velocity * dt
                particle.energy = 0.5 * particle.mass * np.dot(particle.velocity, particle.velocity)
                if len(particle.angular_momentum) == 6:
                    r = particle.position[:3]
                    v = particle.velocity[:3]
                    L = np.cross(r, v * particle.mass)
                    particle.angular_momentum[:3] = L
        
        self.time += dt
    
    def simulate(self, steps: int, dt: Optional[float] = None) -> List[Dict[str, Any]]:
        timeline = []
        for step in range(steps):
            self.update(dt)
            timeline.append({
                'positions': [p.position.copy() for p in self.particles],
                'velocities': [p.velocity.copy() for p in self.particles],
                'energies': [p.energy for p in self.particles],
                'time': self.time
            })
        return timeline
    
    def get_total_kinetic_energy(self) -> float:
        total = 0.0
        for particle in self.particles:
            total += 0.5 * particle.mass * np.dot(particle.velocity, particle.velocity)
        return float(total)
    
    def get_total_potential_energy(self) -> float:
        total = 0.0
        for i in range(len(self.particles)):
            for j in range(i + 1, len(self.particles)):
                p1, p2 = self.particles[i], self.particles[j]
                r = np.linalg.norm(p1.position - p2.position)
                if r > 1e-10:
                    total -= self.G * p1.mass * p2.mass / r
                    if p1.charge != 0 and p2.charge != 0:
                        total += self.k_e * p1.charge * p2.charge / r
        return float(total)
    
    def get_total_energy(self) -> float:
        return self.get_total_kinetic_energy() + self.get_total_potential_energy()
    
    def get_total_momentum(self) -> np.ndarray:
        total = np.zeros(4, dtype=np.float64)
        for particle in self.particles:
            total += particle.mass * particle.velocity
        return total
    
    def get_center_of_mass(self) -> np.ndarray:
        total_mass = sum(p.mass for p in self.particles)
        if total_mass == 0:
            return np.zeros(4, dtype=np.float64)
        com = np.zeros(4, dtype=np.float64)
        for particle in self.particles:
            com += particle.mass * particle.position
        return com / total_mass
    
    def get_total_angular_momentum(self) -> np.ndarray:
        total = np.zeros(6, dtype=np.float64)
        for particle in self.particles:
            total += particle.angular_momentum
        return total
    
    def collision_detection(self, threshold: float = 0.01) -> List[Tuple[int, int]]:
        collisions = []
        for i in range(len(self.particles)):
            for j in range(i + 1, len(self.particles)):
                distance = np.linalg.norm(self.particles[i].position - self.particles[j].position)
                if distance < threshold:
                    collisions.append((i, j))
        return collisions
    
    def resolve_collision(self, i: int, j: int, restitution: float = 1.0):
        p1, p2 = self.particles[i], self.particles[j]
        r = p1.position - p2.position
        distance = np.linalg.norm(r)
        if distance < 1e-10:
            return
        normal = r / distance
        relative_velocity = p1.velocity - p2.velocity
        relative_speed = np.dot(relative_velocity, normal)
        if relative_speed > 0:
            return
        total_mass = p1.mass + p2.mass
        impulse = 2 * relative_speed * normal / total_mass
        p1.velocity -= impulse * p2.mass * restitution
        p2.velocity += impulse * p1.mass * restitution


class RelativityEngine4D:
    def __init__(self, c: float = 299792458.0):
        self.c = float(c)
    
    def lorentz_factor(self, velocity: np.ndarray) -> float:
        v_squared = np.dot(velocity[:3], velocity[:3])
        if v_squared >= self.c ** 2:
            return float('inf')
        return float(1.0 / np.sqrt(1.0 - v_squared / (self.c ** 2)))
    
    def relativistic_energy(self, mass: float, velocity: np.ndarray) -> float:
        gamma = self.lorentz_factor(velocity)
        return float(gamma * mass * (self.c ** 2))
    
    def relativistic_momentum(self, mass: float, velocity: np.ndarray) -> np.ndarray:
        gamma = self.lorentz_factor(velocity)
        return gamma * mass * velocity
    
    def four_momentum(self, mass: float, velocity: np.ndarray) -> np.ndarray:
        gamma = self.lorentz_factor(velocity)
        energy = gamma * mass * (self.c ** 2)
        momentum = gamma * mass * velocity
        return np.concatenate([[energy / self.c], momentum])
    
    def spacetime_interval(self, event1: np.ndarray, event2: np.ndarray) -> float:
        dt = event2[0] - event1[0] if len(event2) > 0 else 0
        dx = event2[1] - event1[1] if len(event2) > 1 else 0
        dy = event2[2] - event1[2] if len(event2) > 2 else 0
        dz = event2[3] - event1[3] if len(event2) > 3 else 0
        interval_squared = (self.c * dt) ** 2 - (dx ** 2 + dy ** 2 + dz ** 2)
        if interval_squared >= 0:
            return float(np.sqrt(interval_squared))
        else:
            return float(-np.sqrt(abs(interval_squared)))
    
    def lorentz_transform(self, event: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        gamma = self.lorentz_factor(velocity)
        v_3d = velocity[:3]
        v_norm = np.linalg.norm(v_3d)
        if v_norm < 1e-10:
            return event
        beta = v_3d / self.c
        beta_mag = np.linalg.norm(beta)
        if beta_mag >= 1.0:
            return event
        x_3d = event[1:4] if len(event) > 3 else np.array([event[1], event[2], 0])
        t = event[0] if len(event) > 0 else 0
        beta_dot_x = np.dot(beta, x_3d)
        x_parallel = beta * beta_dot_x / (beta_mag ** 2) if beta_mag > 1e-10 else np.zeros(3)
        x_perp = x_3d - x_parallel
        t_prime = gamma * (t - beta_dot_x / self.c)
        x_prime = x_perp + gamma * (x_parallel - beta * self.c * t)
        return np.concatenate([[t_prime], x_prime, [event[3] if len(event) > 3 else 0]])
    
    def time_dilation(self, proper_time: float, velocity: np.ndarray) -> float:
        gamma = self.lorentz_factor(velocity)
        return float(proper_time * gamma)
    
    def length_contraction(self, proper_length: float, velocity: np.ndarray) -> float:
        gamma = self.lorentz_factor(velocity)
        return float(proper_length / gamma)


class QuantumMechanics4D:
    def __init__(self):
        self.hbar = 1.054571817e-34
        self.m_e = 9.1093837015e-31
        self.e = 1.602176634e-19
    
    def schrodinger_equation_solver(self, potential: Callable[[np.ndarray], float],
                                   initial_state: np.ndarray,
                                   dt: float = 1e-18,
                                   steps: int = 1000) -> List[np.ndarray]:
        states = [initial_state.copy().astype(complex)]
        current_state = initial_state.copy().astype(complex)
        for _ in range(steps):
            kinetic = np.fft.fft(current_state)
            k_vals = np.fft.fftfreq(len(current_state))
            kinetic_energy = (self.hbar ** 2) * (k_vals ** 2) / (2 * self.m_e)
            kinetic_term = np.fft.ifft(kinetic_energy * kinetic)
            potential_grid = np.array([potential(np.array([i * 1e-10, 0, 0, 0])) 
                                      for i in range(len(current_state))])
            potential_term = potential_grid * current_state
            hamiltonian = kinetic_term + potential_term
            phase = np.exp(-1j * hamiltonian * dt / self.hbar)
            current_state = current_state * phase
            norm = np.linalg.norm(current_state)
            if norm > 1e-10:
                current_state = current_state / norm
            states.append(current_state.copy())
        return states
    
    def probability_density(self, wavefunction: np.ndarray) -> np.ndarray:
        return np.abs(wavefunction) ** 2
    
    def expectation_value(self, wavefunction: np.ndarray, observable: np.ndarray) -> complex:
        psi_conj = np.conj(wavefunction)
        return np.dot(psi_conj, observable @ wavefunction)
    
    def uncertainty_principle(self, position_std: float, momentum_std: float) -> float:
        return float(position_std * momentum_std - self.hbar / 2)


class ForceField4D:
    def __init__(self, field_function: Callable[[np.ndarray], np.ndarray]):
        self.field_function = field_function
    
    def evaluate(self, position: np.ndarray) -> np.ndarray:
        return self.field_function(position)
    
    def curl(self, position: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
        curl = np.zeros(6)
        for i in range(4):
            pos_plus = position.copy()
            pos_minus = position.copy()
            pos_plus[i] += epsilon
            pos_minus[i] -= epsilon
            field_plus = self.field_function(pos_plus)
            field_minus = self.field_function(pos_minus)
            df_di = (field_plus - field_minus) / (2 * epsilon)
            for j in range(i + 1, 4):
                curl[i * (4 - i - 1) // 2 + j - i - 1] = df_di[j] - df_di[i] if j > i else 0
        return curl
    
    def divergence(self, position: np.ndarray, epsilon: float = 1e-6) -> float:
        div = 0.0
        for i in range(4):
            pos_plus = position.copy()
            pos_minus = position.copy()
            pos_plus[i] += epsilon
            pos_minus[i] -= epsilon
            field_plus = self.field_function(pos_plus)
            field_minus = self.field_function(pos_minus)
            div += (field_plus[i] - field_minus[i]) / (2 * epsilon)
        return float(div)


class SpacetimeCurvature4D:
    def __init__(self, mass_distribution: Callable[[np.ndarray], float],
                 G: float = 6.67430e-11, c: float = 299792458.0):
        self.mass_distribution = mass_distribution
        self.G = G
        self.c = c
    
    def metric_tensor(self, position: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(position[:3])
        if r < 1e-10:
            return np.eye(4, dtype=np.float64)
        M = self.mass_distribution(position)
        rs = 2 * self.G * M / (self.c ** 2)
        g = np.eye(4, dtype=np.float64)
        g[0, 0] = -(1 - rs / r) if r > rs else -1e-10
        for i in range(1, 4):
            g[i, i] = 1 / (1 - rs / r) if r > rs else 1e10
        return g
    
    def ricci_tensor(self, position: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
        ricci = np.zeros((4, 4), dtype=np.float64)
        metric = self.metric_tensor(position)
        for i in range(4):
            for j in range(4):
                pos_plus_i = position.copy()
                pos_minus_i = position.copy()
                pos_plus_i[i] += epsilon
                pos_minus_i[i] -= epsilon
                metric_plus = self.metric_tensor(pos_plus_i)
                metric_minus = self.metric_tensor(pos_minus_i)
                dg_di = (metric_plus - metric_minus) / (2 * epsilon)
                for k in range(4):
                    pos_plus_k = position.copy()
                    pos_minus_k = position.copy()
                    pos_plus_k[k] += epsilon
                    pos_minus_k[k] -= epsilon
                    metric_plus_k = self.metric_tensor(pos_plus_k)
                    metric_minus_k = self.metric_tensor(pos_minus_k)
                    dg_dk = (metric_plus_k - metric_minus_k) / (2 * epsilon)
                    ricci[i, j] += dg_di[j, k] - dg_dk[i, j]
        return ricci / 2
    
    def einstein_tensor(self, position: np.ndarray) -> np.ndarray:
        ricci = self.ricci_tensor(position)
        metric = self.metric_tensor(position)
        scalar_curvature = np.trace(ricci @ np.linalg.inv(metric))
        return ricci - 0.5 * metric * scalar_curvature


class ElectromagneticField4D:
    def __init__(self, charge_distribution: Callable[[np.ndarray], float],
                 current_distribution: Callable[[np.ndarray], np.ndarray],
                 epsilon_0: float = 8.8541878128e-12,
                 mu_0: float = 1.25663706212e-6):
        self.charge_distribution = charge_distribution
        self.current_distribution = current_distribution
        self.epsilon_0 = epsilon_0
        self.mu_0 = mu_0
        self.c = 1.0 / np.sqrt(epsilon_0 * mu_0)
    
    def electric_field(self, position: np.ndarray, source_positions: List[np.ndarray],
                      source_charges: List[float]) -> np.ndarray:
        E = np.zeros(4, dtype=np.float64)
        for src_pos, q in zip(source_positions, source_charges):
            r = position - src_pos
            r_mag = np.linalg.norm(r)
            if r_mag > 1e-10:
                E += (self.c ** 2 * self.mu_0 * q / (4 * np.pi)) * r / (r_mag ** 3)
        return E
    
    def magnetic_field(self, position: np.ndarray, source_positions: List[np.ndarray],
                      source_currents: List[np.ndarray]) -> np.ndarray:
        B = np.zeros(4, dtype=np.float64)
        for src_pos, J in zip(source_positions, source_currents):
            r = position - src_pos
            r_mag = np.linalg.norm(r)
            if r_mag > 1e-10:
                J_3d = J[:3] if len(J) >= 3 else np.array([J[0], 0, 0])
                r_3d = r[:3]
                B_3d = (self.mu_0 / (4 * np.pi)) * np.cross(J_3d, r_3d) / (r_mag ** 3)
                B[:3] = B_3d
        return B
    
    def field_tensor(self, E: np.ndarray, B: np.ndarray) -> np.ndarray:
        F = np.zeros((4, 4), dtype=np.float64)
        E_3d = E[:3] if len(E) >= 3 else np.array([E[0], 0, 0])
        B_3d = B[:3] if len(B) >= 3 else np.array([B[0], 0, 0])
        F[0, 1:4] = -E_3d / self.c
        F[1:4, 0] = E_3d / self.c
        F[1, 2] = -B_3d[2]
        F[2, 1] = B_3d[2]
        F[1, 3] = B_3d[1]
        F[3, 1] = -B_3d[1]
        F[2, 3] = -B_3d[0]
        F[3, 2] = B_3d[0]
        return F


class GravitationalWave4D:
    def __init__(self, amplitude: float = 1e-21, frequency: float = 100.0,
                 polarization: str = 'plus'):
        self.amplitude = float(amplitude)
        self.frequency = float(frequency)
        self.polarization = polarization
    
    def strain_tensor(self, position: np.ndarray, time: float) -> np.ndarray:
        h = np.zeros((4, 4), dtype=np.float64)
        phase = 2 * np.pi * self.frequency * time
        if self.polarization == 'plus':
            h[0, 0] = self.amplitude * np.cos(phase)
            h[1, 1] = -self.amplitude * np.cos(phase)
        elif self.polarization == 'cross':
            h[0, 1] = self.amplitude * np.cos(phase)
            h[1, 0] = self.amplitude * np.cos(phase)
        return h
    
    def metric_perturbation(self, position: np.ndarray, time: float) -> np.ndarray:
        h = self.strain_tensor(position, time)
        metric = np.eye(4, dtype=np.float64)
        metric[0, 0] = -1.0
        return metric + h
