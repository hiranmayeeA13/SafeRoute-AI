"""Unit tests for Traffic Cam AI & Violation Manager."""
import pytest
from datetime import datetime
from modules.traffic_ai import TrafficCamAnalyzer, generate_sample_traffic_video, TrafficViolationEvent
from core.violation_manager import ViolationManager, ViolationDocket, get_violation_manager


class TestTrafficCamAI:
    """Test suite for Traffic Cam AI."""

    def test_analyzer_initialization_and_reset(self):
        analyzer = TrafficCamAnalyzer(speed_limit_kmh=70.0)
        assert analyzer.speed_limit_kmh == 70.0
        assert len(analyzer.tracks) == 0
        assert len(analyzer.violations) == 0

        analyzer.next_track_id = 99
        analyzer.reset()
        assert analyzer.next_track_id == 1
        assert len(analyzer.tracks) == 0

    def test_sample_video_generator(self, tmp_path):
        out_video = tmp_path / "test_synth.mp4"
        generate_sample_traffic_video(str(out_video), duration_sec=1, fps=15)
        assert out_video.exists()
        assert out_video.stat().st_size > 1000


class TestViolationManager:
    """Test suite for Technology-Enabled Violation Reporting & Penalty Workflow."""

    @pytest.fixture
    def manager(self):
        return ViolationManager()

    def test_seeded_dockets(self, manager):
        dockets = manager.get_all_dockets()
        assert len(dockets) >= 3
        assert any(d.status == "ISSUED" for d in dockets)
        assert any(d.status == "CONTESTED" for d in dockets)
        assert any(d.status == "PAID" for d in dockets)

    def test_payment_simulation(self, manager):
        dockets = [d for d in manager.get_all_dockets() if d.status == "ISSUED"]
        target = dockets[0]
        success = manager.simulate_payment(target.docket_id, payment_ref="UPI-TEST-123")
        assert success is True
        assert target.status == "PAID"
        assert "UPI-TEST-123" in target.evidence_notes

    def test_dispute_adjudication_emergency_avoidance(self, manager):
        dockets = [d for d in manager.get_all_dockets() if d.status == "ISSUED"]
        target = dockets[0]
        res = manager.lodge_dispute(target.docket_id, "Swerved to avoid sudden pothole and stalled vehicle")
        assert res["success"] is True
        assert res["status"] == "ACCEPTED"
        assert target.fine_amount == 0
        assert target.status == "REMEDIATED"

    def test_dispute_adjudication_dismissal(self, manager):
        dockets = [d for d in manager.get_all_dockets() if d.status == "ISSUED"]
        target = dockets[0]
        res = manager.lodge_dispute(target.docket_id, "I was simply in a hurry to reach airport")
        assert res["success"] is True
        assert res["status"] == "REJECTED"
        assert target.status == "CONTESTED"

    def test_remedial_course_discount(self, manager):
        dockets = [d for d in manager.get_all_dockets() if d.status == "ISSUED"]
        target = dockets[0]
        orig_fine = target.fine_amount
        success = manager.apply_remedial_course(target.docket_id, quiz_score=3)
        assert success is True
        assert target.remedial_completed is True
        assert target.fine_amount == orig_fine // 2
        assert target.status == "REMEDIATED"
