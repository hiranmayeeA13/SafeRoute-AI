"""Utility validators and helpers."""
from typing import Any, Dict, List, Optional
from datetime import datetime
import re


def validate_email(email: str) -> bool:
    """Validate email format."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def validate_gps(lat: float, lon: float) -> bool:
    """Validate GPS coordinates."""
    return -90 <= lat <= 90 and -180 <= lon <= 180


def validate_speed(speed: float) -> bool:
    """Validate speed is reasonable."""
    return 0 <= speed <= 300


def validate_percentage(value: float) -> bool:
    """Validate value is between 0 and 1."""
    return 0 <= value <= 1


def validate_score(score: float) -> bool:
    """Validate risk/safety score is 0-100."""
    return 0 <= score <= 100


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value to range."""
    return max(min_val, min(max_val, value))


def safe_divide(num: float, denom: float, default: float = 0.0) -> float:
    """Safe division with default for zero denominator."""
    return num / denom if denom != 0 else default


def format_duration(seconds: float) -> str:
    """Format duration in human-readable form."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        mins = seconds / 60
        return f"{mins:.1f}min"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def format_speed(kmh: float) -> str:
    """Format speed with units."""
    return f"{kmh:.0f} km/h"


def format_distance(km: float) -> str:
    """Format distance with units."""
    if km < 1:
        return f"{km * 1000:.0f} m"
    return f"{km:.1f} km"


def format_timestamp(dt: datetime) -> str:
    """Format timestamp for display."""
    return dt.strftime("%H:%M:%S")


def format_date(dt: datetime) -> str:
    """Format date for display."""
    return dt.strftime("%Y-%m-%d")


def parse_scenario_step(step_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Parse and validate a scenario step dictionary."""
    required = ['step_number', 'name', 'description', 'duration_seconds']
    for field in required:
        if field not in step_dict:
            raise ValueError(f"Missing required field: {field}")

    # Set defaults
    step_dict.setdefault('expected_risk_level', 'Moderate')
    step_dict.setdefault('telemetry_overrides', {})
    step_dict.setdefault('hazard_injection', None)
    step_dict.setdefault('driver_state', None)

    return step_dict


def calculate_ema(current: float, previous: Optional[float], alpha: float) -> float:
    """Calculate Exponential Moving Average."""
    if previous is None:
        return current
    return alpha * current + (1 - alpha) * previous


def moving_average(values: List[float], window: int) -> List[float]:
    """Calculate simple moving average."""
    if not values or window <= 0:
        return []

    result = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        window_values = values[start:i+1]
        result.append(sum(window_values) / len(window_values))
    return result


def percentile(values: List[float], p: float) -> float:
    """Calculate percentile (0-100)."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def generate_id(prefix: str = "") -> str:
    """Generate a short unique ID."""
    import uuid
    return f"{prefix}{uuid.uuid4().hex[:8]}"


class ValidationError(Exception):
    """Custom validation error."""
    def __init__(self, message: str, field: str = "", value: Any = None):
        self.field = field
        self.value = value
        super().__init__(message)