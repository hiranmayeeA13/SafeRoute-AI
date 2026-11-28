"""Safety alert deduplication, prioritization, and snapshot association."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple

from backend.corrective_interventions import generate_grounded_reasoning, get_corrective_intervention
from backend.rash_driving_detection import BehaviorSignal


SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}


class SafetyAlertAggregator:
    """Deduplicates multi-frame behavioral signals into timestamped, actionable safety alerts."""

    def __init__(self, cooldown_sec: float = 6.0):
        self.cooldown_sec = cooldown_sec
        self._last_emitted: Dict[Tuple[int, str], float] = {}
        self.alerts: List[Dict[str, Any]] = []

    def ingest_signals(
        self,
        signals: List[BehaviorSignal],
        snapshot_lookup: Optional[Dict[Tuple[int, str], str]] = None,
    ) -> List[BehaviorSignal]:
        """Filter signals through per-(track_id, event_type) cooldown and return newly accepted signals."""
        accepted: List[BehaviorSignal] = []
        for sig in signals:
            key = (sig.track_id, sig.event_type)
            cooldown = 12.0 if "Road Obstruction" in sig.event_type else self.cooldown_sec
            prev_t = self._last_emitted.get(key)
            if prev_t is not None and (sig.timestamp_sec - prev_t) < cooldown:
                continue

            self._last_emitted[key] = sig.timestamp_sec
            accepted.append(sig)

            corrective = get_corrective_intervention(sig.event_type)
            reasoning = generate_grounded_reasoning(sig.event_type, sig.severity, sig.evidence, corrective)
            snapshot_url = snapshot_lookup.get(key) if snapshot_lookup else None

            self.alerts.append(
                {
                    "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                    "event_type": sig.event_type,
                    "severity": sig.severity,
                    "timestamp_sec": round(sig.timestamp_sec, 2),
                    "frame_index": sig.frame_index,
                    "track_id": sig.track_id if sig.track_id > 0 else None,
                    "object_class": sig.object_class,
                    "evidence": sig.evidence,
                    "corrective_action": corrective,
                    "reasoning": reasoning,
                    "confidence": sig.confidence,
                    "snapshot_url": snapshot_url,
                    "metadata": sig.metrics,
                }
            )
        return accepted

    def attach_snapshot(self, alert_index: int, snapshot_url: str) -> None:
        if 0 <= alert_index < len(self.alerts):
            self.alerts[alert_index]["snapshot_url"] = snapshot_url

    def get_prioritized_alerts(self) -> List[Dict[str, Any]]:
        return sorted(
            self.alerts,
            key=lambda a: (a["timestamp_sec"], -SEVERITY_RANK.get(a["severity"], 1)),
        )
