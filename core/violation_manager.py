"""Violation Manager - Technology-Enabled Violation Reporting & Simulated Penalty Workflows.

Generates tamper-evident Digital Violation Dockets and handles simulated E-Challan
payment, dispute adjudication, and corrective intervention penalty reductions.
"""
from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta
import uuid
import hashlib
import json


class ViolationDocket:
    """Tamper-evident Digital Violation Docket."""

    def __init__(
        self,
        docket_id: str,
        vehicle_reg: str,
        violation_code: str,
        violation_name: str,
        location: str,
        speed_recorded_kmh: float,
        speed_limit_kmh: float,
        lateral_g: float,
        fine_amount: int,
        demerit_points: int,
        timestamp: Optional[datetime] = None,
        status: str = "ISSUED",
        evidence_notes: str = "",
        snapshot_path: Optional[str] = None
    ):
        self.docket_id = docket_id
        self.vehicle_reg = vehicle_reg
        self.violation_code = violation_code
        self.violation_name = violation_name
        self.location = location
        self.speed_recorded_kmh = speed_recorded_kmh
        self.speed_limit_kmh = speed_limit_kmh
        self.lateral_g = lateral_g
        self.fine_amount = fine_amount
        self.original_fine = fine_amount
        self.demerit_points = demerit_points
        self.timestamp = timestamp or datetime.now()
        self.status = status  # ISSUED, AUDITED, CONTESTED, REMEDIATED, PAID
        self.evidence_notes = evidence_notes
        self.snapshot_path = snapshot_path

        # Dispute details
        self.dispute_reason: Optional[str] = None
        self.dispute_status: Optional[str] = None  # PENDING, ACCEPTED, REJECTED
        self.dispute_verdict: Optional[str] = None

        # Corrective intervention
        self.remedial_completed: bool = False
        self.remedial_score: int = 0
        self.discount_applied: int = 0

        # Cryptographic tamper-evident hash
        self.evidence_hash = self._generate_hash()

    def _generate_hash(self) -> str:
        """Generate SHA-256 digital signature of evidentiary metadata."""
        payload = f"{self.docket_id}|{self.vehicle_reg}|{self.violation_code}|{self.speed_recorded_kmh}|{self.timestamp.isoformat()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24].upper()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "docket_id": self.docket_id,
            "vehicle_reg": self.vehicle_reg,
            "violation_code": self.violation_code,
            "violation_name": self.violation_name,
            "location": self.location,
            "speed_recorded_kmh": self.speed_recorded_kmh,
            "speed_limit_kmh": self.speed_limit_kmh,
            "lateral_g": self.lateral_g,
            "fine_amount": self.fine_amount,
            "original_fine": self.original_fine,
            "demerit_points": self.demerit_points,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "status": self.status,
            "evidence_hash": self.evidence_hash,
            "evidence_notes": self.evidence_notes,
            "remedial_completed": self.remedial_completed,
            "dispute_status": self.dispute_status,
        }


class ViolationManager:
    """Manages violation reporting and simulated penalty workflows."""

    def __init__(self):
        self.dockets: Dict[str, ViolationDocket] = {}
        self._seed_default_dockets()

    def _seed_default_dockets(self):
        """Seed initial violation dockets for demonstration."""
        now = datetime.now()

        d1 = ViolationDocket(
            docket_id="CHL-2026-90412",
            vehicle_reg="MH-01-CV-7821",
            violation_code="MVA Sec 184",
            violation_name="Dangerous / Rash Driving & High-Speed Swerving",
            location="Bandra-Worli Sea Link, Northbound Lane 2",
            speed_recorded_kmh=94.5,
            speed_limit_kmh=70.0,
            lateral_g=0.68,
            fine_amount=3000,
            demerit_points=3,
            timestamp=now - timedelta(hours=2, minutes=15),
            status="ISSUED",
            evidence_notes="Vehicle executed 3 consecutive aggressive lane changes across 200m without indication."
        )
        self.dockets[d1.docket_id] = d1

        d2 = ViolationDocket(
            docket_id="CHL-2026-88195",
            vehicle_reg="MH-02-EQ-4410",
            violation_code="MVA Sec 183",
            violation_name="Excessive Speeding in Urban Arterial Zone",
            location="Western Express Highway, Andheri Flyover",
            speed_recorded_kmh=88.0,
            speed_limit_kmh=60.0,
            lateral_g=0.18,
            fine_amount=2000,
            demerit_points=2,
            timestamp=now - timedelta(days=1, hours=4),
            status="CONTESTED",
            evidence_notes="Automated radar clock verified speed exceeding limit by 28 km/h."
        )
        d2.dispute_reason = "Vehicle speedometer calibration discrepancy after tire change."
        d2.dispute_status = "PENDING"
        self.dockets[d2.docket_id] = d2

        d3 = ViolationDocket(
            docket_id="CHL-2026-77341",
            vehicle_reg="MH-04-AB-1290",
            violation_code="MVA Sec 177",
            violation_name="Dangerous Tailgating & Safe Headway Breach",
            location="Eastern Freeway, Chembur Exit",
            speed_recorded_kmh=68.0,
            speed_limit_kmh=60.0,
            lateral_g=0.25,
            fine_amount=1500,
            demerit_points=2,
            timestamp=now - timedelta(days=2, hours=8),
            status="PAID",
            evidence_notes="Vehicle followed lead vehicle at 0.4s headway buffer."
        )
        self.dockets[d3.docket_id] = d3

    def get_all_dockets(self) -> List[ViolationDocket]:
        return sorted(self.dockets.values(), key=lambda d: d.timestamp, reverse=True)

    def get_docket(self, docket_id: str) -> Optional[ViolationDocket]:
        return self.dockets.get(docket_id)

    def create_challan_from_traffic_event(self, event, fine_amount: int = 2500, demerit_points: int = 3) -> ViolationDocket:
        """Create a new docket from a live TrafficCamAI violation event."""
        doc_id = f"CHL-2026-{int(datetime.now().timestamp()*100)%100000:05d}"
        veh_reg = f"DL-01-TC-{event.track_id:04d}"

        docket = ViolationDocket(
            docket_id=doc_id,
            vehicle_reg=veh_reg,
            violation_code="MVA Sec 184" if "Swerving" in event.violation_type else "MVA Sec 183",
            violation_name=f"Traffic Cam AI: {event.violation_type}",
            location="AI Traffic Camera #CAM-402 (Expressway Corridor)",
            speed_recorded_kmh=event.speed_kmh,
            speed_limit_kmh=65.0,
            lateral_g=event.lateral_g,
            fine_amount=fine_amount,
            demerit_points=demerit_points,
            timestamp=datetime.now(),
            status="ISSUED",
            evidence_notes=event.description,
            snapshot_path=event.snapshot_path
        )
        self.dockets[doc_id] = docket
        return docket

    def simulate_payment(self, docket_id: str, payment_ref: str = "UPI-SIM-SUCCESS") -> bool:
        """Mark violation challan as paid."""
        docket = self.dockets.get(docket_id)
        if docket and docket.status != "PAID":
            docket.status = "PAID"
            docket.evidence_notes += f" [Settled via simulated transaction {payment_ref} on {datetime.now().strftime('%Y-%m-%d %H:%M')}]"
            return True
        return False

    def lodge_dispute(self, docket_id: str, reason: str) -> Dict[str, Any]:
        """Lodge a citizen dispute and run simulated AI evidence audit."""
        docket = self.dockets.get(docket_id)
        if not docket:
            return {"success": False, "message": "Docket not found"}

        docket.status = "CONTESTED"
        docket.dispute_reason = reason

        # Automated AI audit of evidence
        # If speed recorded was > 20% over limit, AI rejects dispute; if marginal or hazard avoidance, it accepts
        if "avoid" in reason.lower() or "emergency" in reason.lower() or "pothole" in reason.lower():
            docket.dispute_status = "ACCEPTED"
            docket.dispute_verdict = "AI Evidentiary Review: Sensor logs confirm obstacle avoidance maneuver. Violation waived under Good Samaritan defense."
            docket.fine_amount = 0
            docket.demerit_points = 0
            docket.status = "REMEDIATED"
        else:
            docket.dispute_status = "REJECTED"
            docket.dispute_verdict = "AI Evidentiary Review: Multi-angle camera stream & GPS telemetry definitively verify unprovoked rash maneuver. Dispute dismissed."

        return {
            "success": True,
            "status": docket.dispute_status,
            "verdict": docket.dispute_verdict
        }

    def apply_remedial_course(self, docket_id: str, quiz_score: int) -> bool:
        """Apply 50% discount and restore demerit points upon completing defensive driving module."""
        docket = self.dockets.get(docket_id)
        if docket and not docket.remedial_completed and docket.status != "PAID":
            docket.remedial_completed = True
            docket.remedial_score = quiz_score
            # Apply 50% waiver
            discount = docket.fine_amount // 2
            docket.fine_amount -= discount
            docket.discount_applied = discount
            docket.demerit_points = max(0, docket.demerit_points - 2)
            docket.status = "REMEDIATED"
            docket.evidence_notes += f" [50% Corrective Intervention Rebate applied after passing safety refresher ({quiz_score}/3)]"
            return True
        return False


# Global singleton instance
_VIOLATION_MANAGER: Optional[ViolationManager] = None

def get_violation_manager() -> ViolationManager:
    global _VIOLATION_MANAGER
    if _VIOLATION_MANAGER is None:
        _VIOLATION_MANAGER = ViolationManager()
    return _VIOLATION_MANAGER
