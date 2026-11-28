"""Vehicle Telemetry Module - Simulates and processes vehicle telemetry data."""
import time
import threading
import random
from typing import Optional, List, Dict, Any, Callable
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field

from config.settings import get_settings
from core.schemas import VehicleSignal, SignalSource


class DrivingScenario(Enum):
    """Predefined driving scenarios for simulation."""
    NORMAL = "normal"
    SUDDEN_BRAKING = "sudden_braking"
    RAPID_ACCELERATION = "rapid_acceleration"
    EXCESSIVE_SPEED = "excessive_speed"
    SHARP_TURNING = "sharp_turning"
    DENSE_TRAFFIC = "dense_traffic"
    HAZARD_APPROACHING = "hazard_approaching"
    FATIGUE_DRIVING = "fatigue_driving"
    DISTRACTED_DRIVING = "distracted_driving"


@dataclass
class TelemetryState:
    """Current telemetry state."""
    speed_kmh: float = 40.0
    acceleration_ms2: float = 0.0
    braking_intensity: float = 0.0
    steering_intensity: float = 0.0
    lateral_accel_ms2: float = 0.0
    gps_lat: Optional[float] = 17.3850  # Hyderabad default
    gps_lon: Optional[float] = 78.4867
    heading_deg: float = 0.0
    scenario: DrivingScenario = DrivingScenario.NORMAL
    scenario_progress: float = 0.0  # 0-1
    traffic_density: float = 0.3
    timestamp: datetime = field(default_factory=datetime.now)


class TelemetrySimulator:
    """Simulates realistic vehicle telemetry for demonstration."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings().telemetry
        self.state = TelemetryState()
        self.running = False
        self.simulation_thread: Optional[threading.Thread] = None
        self.callbacks: List[Callable[[VehicleSignal], None]] = []
        self.lock = threading.Lock()
        self.playback_speed = 1.0  # 1.0 = real-time
        self.manual_override: Optional[Dict[str, Any]] = None

    def start(self) -> None:
        """Start the simulation loop."""
        if self.running:
            return
        self.running = True
        self.simulation_thread = threading.Thread(target=self._simulation_loop, daemon=True)
        self.simulation_thread.start()

    def stop(self) -> None:
        """Stop the simulation loop."""
        self.running = False
        if self.simulation_thread:
            self.simulation_thread.join(timeout=1.0)

    def set_scenario(self, scenario: DrivingScenario) -> None:
        """Set the driving scenario."""
        with self.lock:
            self.state.scenario = scenario
            self.state.scenario_progress = 0.0
            self._reset_state_for_scenario(scenario)

    def _reset_state_for_scenario(self, scenario: DrivingScenario) -> None:
        """Reset state variables for a new scenario."""
        if scenario == DrivingScenario.NORMAL:
            self.state.speed_kmh = self.settings.sim_default_speed_kmh
            self.state.acceleration_ms2 = 0.0
            self.state.braking_intensity = 0.0
            self.state.steering_intensity = 0.1
            self.state.traffic_density = 0.3
        elif scenario == DrivingScenario.SUDDEN_BRAKING:
            self.state.speed_kmh = 60.0
            self.state.acceleration_ms2 = 0.0
            self.state.braking_intensity = 0.0
        elif scenario == DrivingScenario.RAPID_ACCELERATION:
            self.state.speed_kmh = 30.0
            self.state.acceleration_ms2 = 0.0
        elif scenario == DrivingScenario.EXCESSIVE_SPEED:
            self.state.speed_kmh = 90.0
            self.state.acceleration_ms2 = 1.0
        elif scenario == DrivingScenario.SHARP_TURNING:
            self.state.speed_kmh = 45.0
            self.state.steering_intensity = 0.2
        elif scenario == DrivingScenario.DENSE_TRAFFIC:
            self.state.speed_kmh = 25.0
            self.state.traffic_density = 0.85
        elif scenario == DrivingScenario.HAZARD_APPROACHING:
            self.state.speed_kmh = 50.0
            self.state.traffic_density = 0.4
        elif scenario == DrivingScenario.FATIGUE_DRIVING:
            self.state.speed_kmh = 55.0
            self.state.steering_intensity = 0.3  # Weaving
        elif scenario == DrivingScenario.DISTRACTED_DRIVING:
            self.state.speed_kmh = 40.0
            self.state.steering_intensity = 0.25  # Lane drift

    def set_manual_override(self, values: Dict[str, Any]) -> None:
        """Set manual telemetry values (for user control)."""
        with self.lock:
            self.manual_override = values

    def clear_manual_override(self) -> None:
        """Clear manual override, resume simulation."""
        with self.lock:
            self.manual_override = None

    def set_playback_speed(self, speed: float) -> None:
        """Set simulation playback speed multiplier."""
        self.playback_speed = max(0.1, min(10.0, speed))

    def get_current_signal(self) -> VehicleSignal:
        """Get current telemetry as a VehicleSignal."""
        with self.lock:
            return self._create_signal_from_state()

    def register_callback(self, callback: Callable[[VehicleSignal], None]) -> None:
        """Register a callback for telemetry updates."""
        self.callbacks.append(callback)

    def _simulation_loop(self) -> None:
        """Main simulation loop."""
        interval = self.settings.sim_update_interval_ms / 1000.0

        while self.running:
            start_time = time.time()

            with self.lock:
                if self.manual_override:
                    self._apply_manual_override()
                else:
                    self._update_scenario()

                signal = self._create_signal_from_state()

            # Notify callbacks
            for callback in self.callbacks:
                try:
                    callback(signal)
                except Exception:
                    pass  # Ignore callback errors

            # Sleep for remaining interval
            elapsed = time.time() - start_time
            sleep_time = (interval / self.playback_speed) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _apply_manual_override(self) -> None:
        """Apply manual override values to state."""
        if not self.manual_override:
            return

        for key, value in self.manual_override.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)

        # Recalculate derived values
        self._update_derived_values()

    def _update_scenario(self) -> None:
        """Update state based on current scenario."""
        dt = self.settings.sim_update_interval_ms / 1000.0 * self.playback_speed
        scenario = self.state.scenario
        progress = self.state.scenario_progress

        if scenario == DrivingScenario.NORMAL:
            self._simulate_normal_driving(dt)

        elif scenario == DrivingScenario.SUDDEN_BRAKING:
            self._simulate_sudden_braking(dt, progress)

        elif scenario == DrivingScenario.RAPID_ACCELERATION:
            self._simulate_rapid_acceleration(dt, progress)

        elif scenario == DrivingScenario.EXCESSIVE_SPEED:
            self._simulate_excessive_speed(dt, progress)

        elif scenario == DrivingScenario.SHARP_TURNING:
            self._simulate_sharp_turning(dt, progress)

        elif scenario == DrivingScenario.DENSE_TRAFFIC:
            self._simulate_dense_traffic(dt, progress)

        elif scenario == DrivingScenario.HAZARD_APPROACHING:
            self._simulate_hazard_approaching(dt, progress)

        elif scenario == DrivingScenario.FATIGUE_DRIVING:
            self._simulate_fatigue_driving(dt, progress)

        elif scenario == DrivingScenario.DISTRACTED_DRIVING:
            self._simulate_distracted_driving(dt, progress)

        # Update progress
        self.state.scenario_progress = min(1.0, progress + dt / 30.0)  # 30 second scenarios

        # Loop scenario
        if self.state.scenario_progress >= 1.0:
            self.state.scenario_progress = 0.0
            self._reset_state_for_scenario(scenario)

        self._update_derived_values()

    def _simulate_normal_driving(self, dt: float) -> None:
        """Simulate normal urban driving."""
        target_speed = self.settings.sim_default_speed_kmh + random.uniform(-5, 5)
        self._smooth_towards(target_speed, 'speed_kmh', dt, 2.0)

        # Gentle variations
        self.state.acceleration_ms2 = random.uniform(-0.5, 0.5)
        self.state.steering_intensity = random.uniform(0.05, 0.2)
        self.state.braking_intensity = max(0, -self.state.acceleration_ms2 / 5.0) if self.state.acceleration_ms2 < 0 else 0
        self.state.traffic_density = 0.3 + random.uniform(-0.1, 0.1)

    def _simulate_sudden_braking(self, dt: float, progress: float) -> None:
        """Simulate sudden braking event."""
        if progress < 0.3:
            # Approaching
            self._smooth_towards(60, 'speed_kmh', dt, 1.0)
        elif progress < 0.5:
            # Hard brake
            self.state.acceleration_ms2 = -6.0
            self.state.braking_intensity = 0.9
            self.state.speed_kmh = max(0, self.state.speed_kmh - 6.0 * 3.6 * dt)
        else:
            # Stopped or slow
            self._smooth_towards(5, 'speed_kmh', dt, 1.0)
            self.state.acceleration_ms2 = 0.0
            self.state.braking_intensity = 0.0

    def _simulate_rapid_acceleration(self, dt: float, progress: float) -> None:
        """Simulate rapid acceleration."""
        if progress < 0.2:
            self.state.acceleration_ms2 = 4.0
            self.state.speed_kmh += 4.0 * 3.6 * dt
        elif progress < 0.6:
            self.state.acceleration_ms2 = 2.0
            self.state.speed_kmh += 2.0 * 3.6 * dt
        else:
            self._smooth_towards(60, 'speed_kmh', dt, 1.0)
            self.state.acceleration_ms2 = 0.0

    def _simulate_excessive_speed(self, dt: float, progress: float) -> None:
        """Simulate excessive speeding."""
        if progress < 0.5:
            self._smooth_towards(100, 'speed_kmh', dt, 1.5)
            self.state.acceleration_ms2 = 1.5
        else:
            self._smooth_towards(80, 'speed_kmh', dt, 1.0)
            self.state.acceleration_ms2 = 0.0

    def _simulate_sharp_turning(self, dt: float, progress: float) -> None:
        """Simulate sharp turning."""
        if progress < 0.2:
            self._smooth_towards(45, 'speed_kmh', dt, 1.0)
        elif progress < 0.6:
            self.state.steering_intensity = 0.8
            self.state.lateral_accel_ms2 = 3.5
            self.state.speed_kmh = max(30, self.state.speed_kmh - 0.5 * 3.6 * dt)
        else:
            self._smooth_towards(50, 'speed_kmh', dt, 1.0)
            self.state.steering_intensity = 0.1
            self.state.lateral_accel_ms2 = 0.0

    def _simulate_dense_traffic(self, dt: float) -> None:
        """Simulate dense traffic with stop-and-go."""
        # Random stop-and-go
        if random.random() < 0.05:
            self.state.braking_intensity = random.uniform(0.5, 0.8)
            self.state.acceleration_ms2 = -random.uniform(2, 4)
        elif random.random() < 0.1:
            self.state.acceleration_ms2 = random.uniform(1, 2.5)
            self.state.braking_intensity = 0.0

        self.state.speed_kmh = max(0, min(40, self.state.speed_kmh + self.state.acceleration_ms2 * 3.6 * dt))
        self.state.traffic_density = 0.85 + random.uniform(-0.05, 0.05)

    def _simulate_hazard_approaching(self, dt: float, progress: float) -> None:
        """Simulate approaching a hazard."""
        if progress < 0.4:
            self._smooth_towards(50, 'speed_kmh', dt, 1.0)
        elif progress < 0.7:
            # React to hazard - brake
            self.state.acceleration_ms2 = -3.0
            self.state.braking_intensity = 0.6
            self.state.speed_kmh = max(10, self.state.speed_kmh - 3.0 * 3.6 * dt)
        else:
            # Passed hazard
            self._smooth_towards(50, 'speed_kmh', dt, 1.0)
            self.state.acceleration_ms2 = 0.0
            self.state.braking_intensity = 0.0

    def _simulate_fatigue_driving(self, dt: float, progress: float) -> None:
        """Simulate fatigue-impaired driving (weaving, speed variation)."""
        self._smooth_towards(55, 'speed_kmh', dt, 1.0)

        # Weaving steering
        weave = math.sin(time.time() * 0.5) * 0.4
        self.state.steering_intensity = 0.3 + abs(weave)
        self.state.lateral_accel_ms2 = weave * 2.0

        # Speed variation
        self.state.acceleration_ms2 = math.sin(time.time() * 0.3) * 0.5

    def _simulate_distracted_driving(self, dt: float, progress: float) -> None:
        """Simulate distracted driving (lane drift, delayed reactions)."""
        self._smooth_towards(40, 'speed_kmh', dt, 1.0)

        # Gradual lane drift
        drift = (progress - 0.5) * 0.5
        self.state.steering_intensity = 0.2 + abs(drift)
        self.state.lateral_accel_ms2 = drift * 1.5

        # Delayed speed changes
        if random.random() < 0.02:
            self.state.acceleration_ms2 = random.uniform(-1, 1)

    def _smooth_towards(self, target: float, attr: str, dt: float, rate: float) -> None:
        """Smoothly interpolate attribute towards target."""
        current = getattr(self.state, attr)
        diff = target - current
        change = diff * rate * dt
        # Limit maximum change per step
        max_change = abs(target * 0.1) * dt * 10
        change = max(-max_change, min(max_change, change))
        setattr(self.state, attr, current + change)

    def _update_derived_values(self) -> None:
        """Update derived telemetry values."""
        # Braking intensity from negative acceleration
        if self.state.acceleration_ms2 < -1.0:
            self.state.braking_intensity = min(1.0, abs(self.state.acceleration_ms2) / 8.0)
        elif self.state.braking_intensity > 0:
            self.state.braking_intensity = max(0, self.state.braking_intensity - 0.1)

        # Lateral acceleration from steering
        if self.state.steering_intensity > 0.1:
            self.state.lateral_accel_ms2 = self.state.steering_intensity * 4.0 * (self.state.speed_kmh / 50.0)
        else:
            self.state.lateral_accel_ms2 = 0.0

        # Update heading based on steering
        if self.state.steering_intensity > 0.05:
            turn_rate = self.state.steering_intensity * 10.0  # deg/s
            self.state.heading_deg = (self.state.heading_deg + turn_rate * dt) % 360

        # Update GPS (very rough simulation)
        if self.state.gps_lat and self.state.gps_lon:
            # Move roughly 0.0001 degrees per km/h per second
            lat_change = math.cos(math.radians(self.state.heading_deg)) * self.state.speed_kmh * 0.0000028
            lon_change = math.sin(math.radians(self.state.heading_deg)) * self.state.speed_kmh * 0.0000028
            self.state.gps_lat += lat_change * dt
            self.state.gps_lon += lon_change * dt

        self.state.timestamp = datetime.now()

    def _create_signal_from_state(self) -> VehicleSignal:
        """Create VehicleSignal from current state."""
        settings = self.settings

        # Determine risk flags
        is_speeding = self.state.speed_kmh > settings.safe_speed_urban_kmh
        is_hard_braking = self.state.braking_intensity > 0.7 or self.state.acceleration_ms2 < settings.hard_braking_threshold
        is_hard_acceleration = self.state.acceleration_ms2 > settings.hard_acceleration_threshold
        is_sharp_turn = self.state.lateral_accel_ms2 > settings.sharp_turn_threshold

        return VehicleSignal(
            speed_kmh=round(self.state.speed_kmh, 1),
            acceleration_ms2=round(self.state.acceleration_ms2, 2),
            braking_intensity=round(self.state.braking_intensity, 2),
            steering_intensity=round(self.state.steering_intensity, 2),
            lateral_accel_ms2=round(self.state.lateral_accel_ms2, 2),
            gps_lat=self.state.gps_lat,
            gps_lon=self.state.gps_lon,
            heading_deg=round(self.state.heading_deg, 1),
            timestamp=self.state.timestamp,
            source=SignalSource.TELEMETRY,
            confidence=1.0,
            is_speeding=is_speeding,
            is_hard_braking=is_hard_braking,
            is_hard_acceleration=is_hard_acceleration,
            is_sharp_turn=is_sharp_turn,
        )


# Import math for simulations
import math


def create_telemetry_simulator() -> TelemetrySimulator:
    """Create a TelemetrySimulator instance."""
    return TelemetrySimulator()