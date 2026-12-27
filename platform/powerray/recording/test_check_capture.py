"""Exercise the dive checker without vehicle access or stored dive data."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_capture import check


class CaptureTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = dict(
            schema="xiaobots.powerray.monitor.v1", mode="live", status="complete",
            camera="rtsp", camera_imu_alignment="unverified", video_transport="udp",
            start_host_us=100, end_host_us=8_000_100, wire_bytes=3, video_bytes=1128,
            video_segments=[dict(file="forward.ts", start_host_us=100,
                                 end_host_us=8_000_100, bytes=1128)],
            control_event_rows=2, message_counts={"HIGHRES_IMU": 1}, errors=[],
            control_events_dropped=0, video_interruptions=[], telemetry_reconnects=0,
            telemetry_disconnects=0,
            collection=dict(candidate_windows=1, active_windows=0, video_units=2, stick_writes=1,
                            motion_enabled_writes=1, history_us=2_000_000, future_us=6_000_000))
        self.index = [dict(file="forward.ts", offset=i*564, length=564, host_us=100+8_000_000*i,
                           pts_90khz=i*720_000, keyframe=not i) for i in range(2)]
        self.frames = [dict(pts=r["pts_90khz"], key_frame=int(r["keyframe"]),
                            pkt_pos=r["offset"]+376) for r in self.index]
        self.write = dict(event="stick_written", host_us=200, motion_enabled=True,
                          wire_axes=dict(x=0, y=0, z=0, r=0),
                          frame=[254, 11, 0, 255, 190, 69] + [0]*10 + [2, 145, 255])
        self.controls = [dict(self.write, host_us=1), self.write]  # Includes prehistory.
        (self.root / "telemetry.bin").write_bytes(b"raw")
        (self.root / "forward.ts").write_bytes(bytes(1128))
        self.save("telemetry-chunks", [dict(offset=0, length=3, connection=1, host_us=150)])
        self.save("telemetry-samples", [dict(type="HIGHRES_IMU", connection=1, host_receive_us=150,
                                             source_time_us=100, fields_updated=63, sysid=2, compid=1,
                                             acceleration_m_s2=[0, 0, 9.8], angular_velocity_rad_s=[0]*3,
                                             six_axes_fresh_finite=True)])
        self.window = dict(start_host_us=100, decision_host_us=2_000_100, end_host_us=8_000_100,
                           video="forward.ts", simulated=False, active=False)
        self.save("candidate-windows", [self.window])

    def save(self, name, rows):
        (self.root / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))

    def run_check(self, allow_demo=False, stderr=""):
        (self.root / "capture.json").write_text(json.dumps(self.manifest))
        self.save("video-chunks", self.index)
        self.save("control-events", self.controls)
        probe = subprocess.CompletedProcess([], 0, json.dumps(dict(frames=self.frames)), stderr)
        with patch("check_capture.subprocess.run", return_value=probe), redirect_stdout(StringIO()) as out:
            check(self.root, allow_demo)
        return out.getvalue()

    def test_host_and_pts_breaks_are_reported_separately_from_storage(self):
        report = self.run_check()
        self.assertIn("1 PTS breaks, 1 host gaps", report)
        self.assertIn("1 writes", report)
        self.assertIn("alignment unverified", report)

    def test_media_errors_even_with_successful_ffprobe_exit(self):
        with self.assertRaisesRegex(ValueError, "decode errors"):
            self.run_check(stderr="invalid macroblock")
        self.index[1]["pts_90khz"] += 1
        with self.assertRaisesRegex(ValueError, "frame/index mismatch"):
            self.run_check()
        self.frames.pop()
        with self.assertRaisesRegex(ValueError, "frame/index mismatch"):
            self.run_check()

    def test_truncated_wire(self):
        (self.root / "telemetry.bin").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            self.run_check()

    def test_missing_coverage(self):
        self.controls[1] = dict(event="pilot_input", host_us=220)
        with self.assertRaisesRegex(ValueError, "no in-capture"):
            self.run_check()
        self.controls[1] = dict(self.write, motion_enabled=False)
        with self.assertRaisesRegex(ValueError, "without motion-enabled"):
            self.run_check()
        self.save("candidate-windows", [])
        with self.assertRaisesRegex(ValueError, "candidate count mismatch"):
            self.run_check()

    def test_no_fresh_imu(self):
        sample = dict(type="HIGHRES_IMU", connection=1, host_receive_us=150,
                      source_time_us=100, six_axes_fresh_finite=False)
        self.save("telemetry-samples", [sample])
        with self.assertRaisesRegex(ValueError, "no fresh IMU"):
            self.run_check()

    def test_simulation_partial_drops_and_mixed_provenance(self):
        for key, value in (("status", "partial"), ("control_events_dropped", 1)):
            with self.subTest(key=key), patch.dict(self.manifest, {key: value}):
                with self.assertRaises(ValueError):
                    self.run_check()
        self.write["simulated"] = True
        with self.assertRaisesRegex(ValueError, "simulated event"):
            self.run_check(allow_demo=True)
        self.manifest.update(mode="simulation", camera="test pattern", video_transport="generated")
        with self.assertRaisesRegex(ValueError, "candidate mode mismatch"):
            self.run_check(allow_demo=True)
        self.save("candidate-windows", [dict(self.window, simulated=True)])
        with self.assertRaisesRegex(ValueError, "simulated input"):
            self.run_check()
        self.assertIn("simulation", self.run_check(allow_demo=True))


if __name__ == "__main__":
    unittest.main()
