"""Report export utilities for trip data."""
import csv
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
import tempfile

from core.schemas import TripSummary, TripEvent, AlertSeverity


class ReportExporter:
    """Exports trip data to CSV and JSON formats."""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else Path("data/exports")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_trip_csv(self, trip: TripSummary, filename: Optional[str] = None) -> str:
        """Export trip summary to CSV."""
        if filename is None:
            filename = f"trip_{trip.trip_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        filepath = self.output_dir / filename

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Header section
            writer.writerow(["SafeRoute AI - Trip Report"])
            writer.writerow(["Generated", datetime.now().isoformat()])
            writer.writerow([])

            # Trip summary
            writer.writerow(["TRIP SUMMARY"])
            writer.writerow(["Trip ID", trip.trip_id])
            writer.writerow(["Start Time", trip.start_time.isoformat() if trip.start_time else ""])
            writer.writerow(["End Time", trip.end_time.isoformat() if trip.end_time else ""])
            writer.writerow(["Duration (s)", trip.duration_seconds])
            writer.writerow(["Distance (km)", trip.distance_km])
            writer.writerow(["Average Speed (km/h)", trip.avg_speed_kmh])
            writer.writerow(["Maximum Speed (km/h)", trip.max_speed_kmh])
            writer.writerow(["Total Hazards", trip.total_hazards])
            writer.writerow(["Total Alerts", trip.total_alerts])
            writer.writerow(["Overall Safety Score", trip.overall_safety_score])
            writer.writerow([])

            # Risk trend
            writer.writerow(["RISK TREND (time series)"])
            writer.writerow(["Index", "Risk Score"])
            for i, score in enumerate(trip.risk_trend):
                writer.writerow([i, score])
            writer.writerow([])

            # Top risk factors
            writer.writerow(["TOP RISK FACTORS"])
            writer.writerow(["Rank", "Factor", "Count"])
            for i, factor in enumerate(trip.most_frequent_risk_factors, 1):
                writer.writerow([i, factor, ""])  # Count not stored separately
            writer.writerow([])

            # Events
            writer.writerow(["EVENTS"])
            writer.writerow(["Event ID", "Type", "Severity", "Message", "Timestamp", "Risk Score"])
            for event in trip.events:
                writer.writerow([
                    event.event_id,
                    event.event_type,
                    event.severity.value,
                    event.message,
                    event.timestamp.isoformat(),
                    event.risk_score_at_event,
                ])

        return str(filepath)

    def export_trip_json(self, trip: TripSummary, filename: Optional[str] = None) -> str:
        """Export trip data to JSON."""
        if filename is None:
            filename = f"trip_{trip.trip_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        filepath = self.output_dir / filename

        # Convert to serializable dict
        data = {
            "metadata": {
                "exported_at": datetime.now().isoformat(),
                "version": "1.0",
                "source": "SafeRoute AI",
            },
            "trip": {
                "trip_id": trip.trip_id,
                "start_time": trip.start_time.isoformat() if trip.start_time else None,
                "end_time": trip.end_time.isoformat() if trip.end_time else None,
                "duration_seconds": trip.duration_seconds,
                "distance_km": trip.distance_km,
                "avg_speed_kmh": trip.avg_speed_kmh,
                "max_speed_kmh": trip.max_speed_kmh,
                "total_hazards": trip.total_hazards,
                "total_alerts": trip.total_alerts,
                "overall_safety_score": trip.overall_safety_score,
                "risk_trend": trip.risk_trend,
                "most_frequent_risk_factors": trip.most_frequent_risk_factors,
            },
            "events": [
                {
                    "event_id": e.event_id,
                    "trip_id": e.trip_id,
                    "event_type": e.event_type,
                    "severity": e.severity.value,
                    "message": e.message,
                    "timestamp": e.timestamp.isoformat(),
                    "risk_score_at_event": e.risk_score_at_event,
                    "data": e.data,
                }
                for e in trip.events
            ],
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return str(filepath)

    def export_events_csv(self, events: List[TripEvent], filename: Optional[str] = None) -> str:
        """Export events list to CSV."""
        if filename is None:
            filename = f"events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        filepath = self.output_dir / filename

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Event ID", "Trip ID", "Type", "Severity", "Message", "Timestamp", "Risk Score", "Data"])
            for event in events:
                writer.writerow([
                    event.event_id,
                    event.trip_id,
                    event.event_type,
                    event.severity.value,
                    event.message,
                    event.timestamp.isoformat(),
                    event.risk_score_at_event,
                    json.dumps(event.data),
                ])

        return str(filepath)

    def export_risk_trend_csv(self, trip: TripSummary, filename: Optional[str] = None) -> str:
        """Export risk trend time series to CSV."""
        if filename is None:
            filename = f"risk_trend_{trip.trip_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        filepath = self.output_dir / filename

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Risk Score", "Risk Level"])
            for i, score in enumerate(trip.risk_trend):
                # Approximate timestamp
                if trip.start_time and trip.duration_seconds > 0:
                    elapsed = (i / len(trip.risk_trend)) * trip.duration_seconds
                    ts = trip.start_time.timestamp() + elapsed
                    timestamp = datetime.fromtimestamp(ts).isoformat()
                else:
                    timestamp = f"sample_{i}"

                # Risk level
                if score <= 24:
                    level = "Low"
                elif score <= 49:
                    level = "Moderate"
                elif score <= 74:
                    level = "High"
                else:
                    level = "Critical"

                writer.writerow([timestamp, score, level])

        return str(filepath)


def create_report_exporter(output_dir: Optional[str] = None) -> ReportExporter:
    """Create a ReportExporter instance."""
    return ReportExporter(output_dir)