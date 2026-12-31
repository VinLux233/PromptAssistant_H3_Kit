from __future__ import annotations

import json
import struct
import sys
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

_CUSTOM_NODES_DIR = Path(__file__).resolve().parents[1] / "custom_nodes"
if str(_CUSTOM_NODES_DIR) not in sys.path:
    sys.path.insert(0, str(_CUSTOM_NODES_DIR))


def _write_silence_wav(path: Path, duration_sec: float = 2.0, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))


class TestPostPackagePureHelpers:
    def test_compute_recommended_frames_adds_breath_and_clamps(self) -> None:
        from director_json_parser.post_package import compute_recommended_frames

        assert compute_recommended_frames(0.5, fps=24) == 48  # min clamp
        assert compute_recommended_frames(2.0, fps=24) == 58  # round((2.0 + 0.4) * 24)
        assert compute_recommended_frames(15.0, fps=24) == 240  # max clamp

    def test_build_srt_content_accumulates_offsets_and_skips_silent_clips(self) -> None:
        from director_json_parser.post_package import TimelineClipEntry, build_srt_content

        entries = [
            TimelineClipEntry(
                clip_id="SH01_C01",
                video_path=Path("SH01_C01.mp4"),
                duration_sec=3.5,
                narration_zh="瓦缝间一线金箔光尘正往下漏。",
            ),
            TimelineClipEntry(
                clip_id="SH01_C02",
                video_path=Path("SH01_C02.mp4"),
                duration_sec=2.0,
                narration_zh="",
            ),
            TimelineClipEntry(
                clip_id="SH01_C03",
                video_path=Path("SH01_C03.mp4"),
                duration_sec=4.25,
                narration_zh="麻雀抬头，第一次没有低头。",
            ),
        ]
        srt = build_srt_content(entries)
        assert "1\n00:00:00,000 --> 00:00:03,500\n瓦缝间一线金箔光尘正往下漏。" in srt
        assert "2\n00:00:05,500 --> 00:00:09,750\n麻雀抬头，第一次没有低头。" in srt
        assert "3\n" not in srt

    def test_build_fcpxml_content_produces_valid_xml_with_video_and_audio_lanes(self, tmp_path: Path) -> None:
        from director_json_parser.post_package import TimelineClipEntry, build_fcpxml_content

        v1 = tmp_path / "03_previz" / "SH01_C01.mp4"
        a1 = tmp_path / "04_audio" / "SH01_C01.wav"
        entries = [
            TimelineClipEntry(
                clip_id="SH01_C01",
                video_path=v1,
                audio_path=a1,
                duration_sec=4.0,
                audio_duration_sec=3.2,
                narration_zh="测试旁白",
            ),
        ]
        xml_text = build_fcpxml_content("剪纸世界", entries, fps=24, width=576, height=1024)
        root = ET.fromstring(xml_text)
        assert root.tag == "fcpxml"
        assets = root.findall("./resources/asset")
        assert len(assets) == 2
        spine = root.find(".//spine")
        assert spine is not None
        clips = spine.findall("./asset-clip")
        assert len(clips) == 1
        assert clips[0].attrib["name"] == "SH01_C01"
        audio_lanes = clips[0].findall("./asset-clip[@lane='-1']")
        assert len(audio_lanes) == 1


class TestBridgeNarrationAndPostPackageRoutes:
    def test_generate_narration_validates_and_writes_wav_with_duration(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp, scan_project_media

        def fake_tts(text: str, dst_wav: Path, speaker_id: int, speed: float) -> None:
            assert "金箔光尘" in text
            assert speaker_id == 58
            assert abs(speed - 1.0) < 1e-6
            _write_silence_wav(dst_wav, duration_sec=2.0)

        app = DirectorBridgeApp(tts_runner=fake_tts)

        # Empty text -> 400
        r_bad = app.handle_generate_narration(
            {"project_root": str(tmp_path), "clip_id": "SH01_C01", "text": "   "},
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_bad.status == 400

        # Valid narration -> 200
        r_ok = app.handle_generate_narration(
            {
                "project_root": str(tmp_path),
                "clip_id": "SH01_C01",
                "text": "瓦缝间一线金箔光尘正往下漏。",
                "speaker_id": 58,
                "speed": 1.0,
                "fps": 24,
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_ok.status == 200
        data = json.loads(r_ok.body.decode("utf-8"))
        assert data["audio_rel_path"] == "04_audio/SH01_C01.wav"
        assert abs(data["duration_sec"] - 2.0) < 0.05
        assert data["recommended_frames"] == 58
        assert (tmp_path / "04_audio" / "SH01_C01.wav").is_file()

        scan = scan_project_media(tmp_path)
        assert scan["clips"]["SH01_C01"]["audio"] == "04_audio/SH01_C01.wav"

    def test_export_post_package_writes_srt_fcpxml_and_narrated_mp4(self, tmp_path: Path) -> None:
        from director_json_parser.bridge_routes import DirectorBridgeApp, scan_project_media

        v1 = tmp_path / "03_previz" / "SH01_C01.mp4"
        v1.parent.mkdir(parents=True, exist_ok=True)
        v1.write_bytes(b"FAKE_MP4")
        a1 = tmp_path / "04_audio" / "SH01_C01.wav"
        _write_silence_wav(a1, duration_sec=2.5)

        def fake_stitcher(entries, dst_mp4: Path) -> None:
            dst_mp4.parent.mkdir(parents=True, exist_ok=True)
            dst_mp4.write_bytes(b"NARRATED_MP4")

        app = DirectorBridgeApp(
            duration_prober=lambda _p: 4.0,
            narrated_stitcher=fake_stitcher,
        )

        # Path traversal -> 400
        r_bad = app.handle_export_post_package(
            {
                "project_root": str(tmp_path),
                "project_title": "剪纸世界",
                "clips": [{"clip_id": "SH01_C01", "video_rel_path": "../evil.mp4"}],
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_bad.status == 400

        # Valid export -> 200
        r_ok = app.handle_export_post_package(
            {
                "project_root": str(tmp_path),
                "project_title": "剪纸世界",
                "fps": 24,
                "width": 576,
                "height": 1024,
                "clips": [
                    {
                        "clip_id": "SH01_C01",
                        "video_rel_path": "03_previz/SH01_C01.mp4",
                        "audio_rel_path": "04_audio/SH01_C01.wav",
                        "narration_zh": "瓦缝间一线金箔光尘正往下漏。",
                    }
                ],
            },
            origin="https://prompt-assistant-3yc.pages.dev",
        )
        assert r_ok.status == 200
        data = json.loads(r_ok.body.decode("utf-8"))
        assert data["mp4_rel_path"] == "05_post_package/rough_cut_narrated.mp4"
        assert data["srt_rel_path"] == "05_post_package/subtitles.srt"
        assert data["fcpxml_rel_path"] == "05_post_package/timeline.fcpxml"
        assert (tmp_path / "05_post_package" / "subtitles.srt").is_file()
        assert (tmp_path / "05_post_package" / "timeline.fcpxml").is_file()
        assert (tmp_path / "05_post_package" / "rough_cut_narrated.mp4").is_file()

        scan = scan_project_media(tmp_path)
        assert scan["post_package"]["mp4"] == "05_post_package/rough_cut_narrated.mp4"
        assert scan["post_package"]["srt"] == "05_post_package/subtitles.srt"
        assert scan["post_package"]["fcpxml"] == "05_post_package/timeline.fcpxml"
