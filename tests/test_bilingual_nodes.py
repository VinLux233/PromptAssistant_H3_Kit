from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
CUSTOM_NODES_DIR = REPO_ROOT / "custom_nodes"

if str(CUSTOM_NODES_DIR) not in sys.path:
    sys.path.insert(0, str(CUSTOM_NODES_DIR))


def _setup_bilingual_project(tmp_path: Path, *, with_zh: bool = True) -> tuple[Path, dict]:
    manifest_src = FIXTURES_DIR / "00_valid_minimal.json"
    manifest_dst = tmp_path / "project_manifest.json"
    shutil.copyfile(manifest_src, manifest_dst)
    manifest = json.loads(manifest_dst.read_text(encoding="utf-8"))
    if with_zh:
        manifest["assets"][0]["prompt_zh"] = "深色青石台上的极简青瓷茶罐，柔和影棚轮廓光"
        manifest["assets"][1]["prompt_zh"] = "大广角极简东方茶室，清晨阳光穿透障子门"
        manifest["clips"][0]["prompt_zh"] = "镜头缓慢推近青瓷茶罐，细微茶雾袅袅升起"
        manifest["clips"][1]["prompt_zh"] = "茶罐静置在阳光洒入的茶室中央，镜头轻柔横摇"
        manifest_dst.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    for asset in manifest.get("assets", []):
        target = tmp_path / asset["output_rel_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"non-empty-placeholder")
    return manifest_dst, manifest


class TestPromptTranslator:
    def test_contains_cjk_detects_chinese_and_pure_english(self) -> None:
        from director_json_parser.prompt_translator import contains_cjk

        assert contains_cjk("去掉所有文字，改成悬浮的蓝色抽象符文") is True
        assert contains_cjk("Celadon tea canister 加上柔和晨光") is True
        assert contains_cjk("A minimalist celadon tea canister on dark slate table.") is False
        assert contains_cjk("") is False

    def test_mode_off_or_english_text_never_calls_network(self) -> None:
        from director_json_parser.prompt_translator import maybe_translate_prompt_to_en

        zh_text = "去掉所有文字，改成悬浮的蓝色抽象符文"
        en_text = "A glowing blue abstract rune floating silently in midair."

        with mock.patch("urllib.request.urlopen") as mock_open:
            res_off = maybe_translate_prompt_to_en(zh_text, mode="off")
            assert res_off.text == zh_text
            assert res_off.translated is False
            assert res_off.warnings == []

            res_en = maybe_translate_prompt_to_en(en_text, mode="translate_via_llm")
            assert res_en.text == en_text
            assert res_en.translated is False
            assert res_en.warnings == []
            mock_open.assert_not_called()

    def test_translate_via_llm_succeeds_with_mock_openai_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from director_json_parser.prompt_translator import maybe_translate_prompt_to_en

        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        monkeypatch.setenv("DIRECTOR_LLM_MODEL", "qwen2.5:7b")
        monkeypatch.delenv("DIRECTOR_LLM_API_KEY", raising=False)

        fake_body = json.dumps({
            "choices": [
                {
                    "message": {
                        "content": (
                            "Remove all visible text and replace it with glowing blue abstract "
                            "runes hovering softly in cinematic ambient light."
                        )
                    }
                }
            ]
        }).encode("utf-8")

        fake_resp = mock.MagicMock()
        fake_resp.read.return_value = fake_body
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        with mock.patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
            res = maybe_translate_prompt_to_en(
                "去掉所有文字，改成悬浮的蓝色抽象符文",
                mode="translate_via_llm",
            )
            assert res.translated is True
            assert "glowing blue abstract runes" in res.text
            assert res.warnings == []
            mock_open.assert_called_once()

    def test_translate_via_llm_gracefully_falls_back_when_unconfigured_or_network_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from director_json_parser.prompt_translator import maybe_translate_prompt_to_en

        zh_text = "去掉所有文字，改成悬浮的蓝色抽象符文"

        # 1. Missing DIRECTOR_LLM_BASE_URL -> graceful fallback, no exception
        monkeypatch.delenv("DIRECTOR_LLM_BASE_URL", raising=False)
        res_unconfigured = maybe_translate_prompt_to_en(zh_text, mode="translate_via_llm")
        assert res_unconfigured.text == zh_text
        assert res_unconfigured.translated is False
        assert len(res_unconfigured.warnings) >= 1
        assert "DIRECTOR_LLM_BASE_URL" in res_unconfigured.warnings[0]

        # 2. Network error -> graceful fallback, no exception
        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        with mock.patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            res_err = maybe_translate_prompt_to_en(zh_text, mode="translate_via_llm")
            assert res_err.text == zh_text
            assert res_err.translated is False
            assert len(res_err.warnings) >= 1


class TestBilingualComfyNodes:
    def test_manifest_browser_exposes_prompt_zh_maps_with_old_manifest_compat(
        self, tmp_path: Path
    ) -> None:
        pkg = importlib.import_module("director_json_parser")
        browser = pkg.NODE_CLASS_MAPPINGS["DirectorManifestBrowser"]()

        # Bilingual v1.5 manifest
        proj_zh = tmp_path / "with_zh"
        proj_zh.mkdir()
        _setup_bilingual_project(proj_zh, with_zh=True)
        out_zh = browser.load_project_manifest(
            project_root=str(proj_zh), manifest_rel_path="project_manifest.json"
        )
        assert "asset_prompts_zh" in out_zh["ui"]
        assert "clip_prompts_zh" in out_zh["ui"]
        assert isinstance(out_zh["ui"]["asset_prompts_zh"], list)
        assert isinstance(out_zh["ui"]["clip_prompts_zh"], list)
        assert out_zh["ui"]["asset_prompts_zh"][0]["prod_tea_can"] == "深色青石台上的极简青瓷茶罐，柔和影棚轮廓光"
        assert "voice_narrator" not in out_zh["ui"]["asset_prompts_zh"][0]
        assert out_zh["ui"]["clip_prompts_zh"][0]["SH020_C01"] == "茶罐静置在阳光洒入的茶室中央，镜头轻柔横摇"

        # Legacy manifest without prompt_zh
        proj_old = tmp_path / "legacy"
        proj_old.mkdir()
        _setup_bilingual_project(proj_old, with_zh=False)
        out_old = browser.load_project_manifest(
            project_root=str(proj_old), manifest_rel_path="project_manifest.json"
        )
        assert out_old["ui"]["asset_prompts_zh"][0]["prod_tea_can"] == ""
        assert out_old["ui"]["clip_prompts_zh"][0]["SH010_C01"] == ""

    def test_asset_and_shot_pickers_support_zh_to_en_mode_and_writeback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, _ = _setup_bilingual_project(tmp_path, with_zh=True)
        manifest_json = manifest_dst.read_text(encoding="utf-8")

        asset_cls = pkg.NODE_CLASS_MAPPINGS["DirectorAssetPicker"]
        shot_cls = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]
        assert "zh_to_en_mode" in asset_cls.INPUT_TYPES()["optional"]
        assert "zh_to_en_mode" in shot_cls.INPUT_TYPES()["optional"]

        # Mode off: Chinese override passes straight through (native Qwen3 encoder friendly)
        asset_picker = asset_cls()
        out_off = asset_picker.pick_asset(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_override="去掉所有文字，改成悬浮的蓝色抽象符文",
            zh_to_en_mode="off",
        )
        assert out_off[1] == "去掉所有文字，改成悬浮的蓝色抽象符文"

        # Mode translate_via_llm + save_override_to_manifest=True
        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        fake_body = json.dumps({
            "choices": [
                {
                    "message": {
                        "content": "Floating blue abstract runes glowing gently above a dark slate table with no text."
                    }
                }
            ]
        }).encode("utf-8")
        fake_resp = mock.MagicMock()
        fake_resp.read.return_value = fake_body
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            out_tr = asset_picker.pick_asset(
                manifest_json=manifest_json,
                project_root=str(tmp_path),
                asset_id="prod_tea_can",
                prompt_override="去掉所有文字，改成悬浮的蓝色抽象符文",
                zh_to_en_mode="translate_via_llm",
                save_override_to_manifest=True,
                manifest_rel_path="project_manifest.json",
            )
            assert "Floating blue abstract runes" in out_tr[1]
            reloaded = json.loads(manifest_dst.read_text(encoding="utf-8"))
            assert reloaded["assets"][0]["prompt"] == out_tr[1]

            shot_picker = shot_cls()
            out_shot = shot_picker.pick_shot(
                manifest_json=manifest_json,
                project_root=str(tmp_path),
                track_filter="Ref2VA",
                render_stage="previz",
                run_mode="SINGLE_SHOT",
                clip_id="SH020_C01",
                prompt_override="镜头缓缓拉远，茶室晨光柔和散开",
                zh_to_en_mode="translate_via_llm",
            )
            assert "Floating blue abstract runes" in out_shot[1][0]


class TestV122DualTrackAndSafety:
    def test_asset_and_shot_h3_ir_use_distinct_system_prompts_and_finite_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from director_json_parser.prompt_translator import maybe_translate_prompt_to_en

        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        monkeypatch.setenv("DIRECTOR_LLM_MODEL", "qwen2.5:7b")

        captured_sys: list[str] = []
        captured_timeouts: list[float] = []

        def fake_urlopen(req, timeout=None):
            captured_timeouts.append(timeout)
            body = json.loads(req.data.decode("utf-8"))
            captured_sys.append(body["messages"][0]["content"])
            resp = mock.MagicMock()
            resp.read.return_value = json.dumps({
                "choices": [{"message": {"content": "A clean cinematic English asset paragraph."}}]
            }).encode("utf-8")
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            maybe_translate_prompt_to_en("青瓷茶罐特写", mode="translate_via_llm", prompt_kind="asset")
            maybe_translate_prompt_to_en("镜头推近茶罐", mode="translate_via_llm", prompt_kind="shot_h3_ir")

        assert len(captured_sys) == 2
        assert captured_sys[0] != captured_sys[1]
        assert "integrated_multimodal_description" not in captured_sys[0]
        assert "integrated_multimodal_description" in captured_sys[1]
        assert "overall_soundscape" in captured_sys[1]
        assert "non_diegetic_music" in captured_sys[1]
        assert all(isinstance(t, (int, float)) and 0 < t <= 60 for t in captured_timeouts)

    def test_shot_h3_ir_preserves_structure_and_falls_back_on_corrupted_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from director_json_parser.prompt_translator import maybe_translate_prompt_to_en

        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")

        source_zh = (
            "integrated_multimodal_description: [Shot 1] (S1) prod_tea_can 置于茶台，"
            '林岚低声说“今天茶汤有点凉”。[Shot 2] (S2) 镜头推近特写。\n'
            "overall_soundscape: 轻微倒茶水声与木窗风声。\n"
            "non_diegetic_music: 极简古琴低音铺底。"
        )
        valid_h3_en = (
            "integrated_multimodal_description: [Shot 1] (S1) prod_tea_can rests on the tea table "
            'as Lin whispers "今天茶汤有点凉". [Shot 2] (S2) The camera pushes into a close-up.\n'
            "overall_soundscape: Soft pouring tea and gentle wind against wooden shutters.\n"
            "non_diegetic_music: Minimalist low guqin drone."
        )
        corrupted_h3_en = (
            "A tea canister sits on a wooden table while Lin says the tea is cold today."
        )

        def _make_resp(content: str):
            r = mock.MagicMock()
            r.read.return_value = json.dumps({
                "choices": [{"message": {"content": content}}]
            }).encode("utf-8")
            r.__enter__.return_value = r
            r.__exit__.return_value = False
            return r

        with mock.patch("urllib.request.urlopen", return_value=_make_resp(valid_h3_en)):
            ok_res = maybe_translate_prompt_to_en(
                source_zh, mode="translate_via_llm", prompt_kind="shot_h3_ir"
            )
            assert ok_res.translated is True
            assert ok_res.warnings == []
            assert "integrated_multimodal_description:" in ok_res.text
            assert "overall_soundscape:" in ok_res.text
            assert "non_diegetic_music:" in ok_res.text
            assert "[Shot 1]" in ok_res.text and "[Shot 2]" in ok_res.text
            assert "(S1)" in ok_res.text and "(S2)" in ok_res.text
            assert "今天茶汤有点凉" in ok_res.text

        with mock.patch("urllib.request.urlopen", return_value=_make_resp(corrupted_h3_en)):
            bad_res = maybe_translate_prompt_to_en(
                source_zh, mode="translate_via_llm", prompt_kind="shot_h3_ir"
            )
            assert bad_res.translated is False
            assert bad_res.text == source_zh
            assert len(bad_res.warnings) >= 1

    def test_error_warnings_redact_api_key_and_bearer_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from director_json_parser.prompt_translator import maybe_translate_prompt_to_en

        secret_key = "test-secret-key-9876543210"
        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        monkeypatch.setenv("DIRECTOR_LLM_API_KEY", secret_key)

        fake_sk = "sk-" + "FAKEKEY" + "1234567890abcd"
        leaked_err = OSError(f"HTTP 401 with Authorization: Bearer {secret_key} and {fake_sk}")
        with mock.patch("urllib.request.urlopen", side_effect=leaked_err):
            res = maybe_translate_prompt_to_en("测试脱敏", mode="translate_via_llm")
            assert res.translated is False
            assert len(res.warnings) >= 1
            joined = " ".join(res.warnings)
            assert secret_key not in joined
            assert fake_sk not in joined
            assert "[REDACTED]" in joined

    def test_chinese_save_override_writes_prompt_zh_without_clobbering_english_prompt(
        self, tmp_path: Path
    ) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, original = _setup_bilingual_project(tmp_path, with_zh=True)
        manifest_json = manifest_dst.read_text(encoding="utf-8")
        orig_asset_en = original["assets"][0]["prompt"]
        orig_clip_en = original["clips"][1]["prompt"]

        asset_picker = pkg.NODE_CLASS_MAPPINGS["DirectorAssetPicker"]()
        asset_picker.pick_asset(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_override="修改后的中文青瓷茶罐描述，保留冰裂纹",
            zh_to_en_mode="off",
            save_override_to_manifest=True,
            manifest_rel_path="project_manifest.json",
        )
        reloaded = json.loads(manifest_dst.read_text(encoding="utf-8"))
        assert reloaded["assets"][0]["prompt_zh"] == "修改后的中文青瓷茶罐描述，保留冰裂纹"
        assert reloaded["assets"][0]["prompt"] == orig_asset_en

        shot_picker = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]()
        shot_picker.pick_shot(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="Ref2VA",
            render_stage="previz",
            run_mode="SINGLE_SHOT",
            clip_id="SH020_C01",
            prompt_override="修改后的中文分镜描述，镜头缓慢推近",
            zh_to_en_mode="off",
            save_override_to_manifest=True,
            manifest_rel_path="project_manifest.json",
        )
        reloaded2 = json.loads(manifest_dst.read_text(encoding="utf-8"))
        assert reloaded2["clips"][1]["prompt_zh"] == "修改后的中文分镜描述，镜头缓慢推近"
        assert reloaded2["clips"][1]["prompt"] == orig_clip_en

    def test_zh_only_manifest_falls_back_to_prompt_zh_and_is_changed_avoids_stale_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, manifest = _setup_bilingual_project(tmp_path, with_zh=True)
        manifest["assets"][0]["prompt"] = ""
        manifest["clips"][1]["prompt"] = ""
        manifest_dst.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_json = manifest_dst.read_text(encoding="utf-8")

        asset_cls = pkg.NODE_CLASS_MAPPINGS["DirectorAssetPicker"]
        shot_cls = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]

        # Pure-Chinese bundle (empty prompt) falls back to prompt_zh
        out_asset = asset_cls().pick_asset(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            zh_to_en_mode="off",
        )
        assert out_asset[1] == manifest["assets"][0]["prompt_zh"]

        out_shot = shot_cls().pick_shot(
            manifest_json=manifest_json,
            project_root=str(tmp_path),
            track_filter="Ref2VA",
            render_stage="previz",
            run_mode="SINGLE_SHOT",
            clip_id="SH020_C01",
            zh_to_en_mode="off",
        )
        assert out_shot[1] == [manifest["clips"][1]["prompt_zh"]]

        # IS_CHANGED must exist and distinguish off vs translate_via_llm (and avoid stale cache under translate_via_llm)
        assert hasattr(asset_cls, "IS_CHANGED")
        assert hasattr(shot_cls, "IS_CHANGED")
        sig_off = asset_cls.IS_CHANGED(manifest_json, str(tmp_path), zh_to_en_mode="off")
        sig_tr1 = asset_cls.IS_CHANGED(manifest_json, str(tmp_path), zh_to_en_mode="translate_via_llm")
        sig_tr2 = asset_cls.IS_CHANGED(manifest_json, str(tmp_path), zh_to_en_mode="translate_via_llm")
        assert sig_off != sig_tr1
        # Under translate_via_llm, NaN (or unique nonce) ensures ComfyUI retries after network recovery
        assert sig_tr1 != sig_tr2

    def test_prompt_source_zh_first_and_translate_via_llm_source_selection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pkg = importlib.import_module("director_json_parser")
        manifest_dst, original = _setup_bilingual_project(tmp_path, with_zh=True)
        orig_asset_en = original["assets"][0]["prompt"]

        asset_cls = pkg.NODE_CLASS_MAPPINGS["DirectorAssetPicker"]
        shot_cls = pkg.NODE_CLASS_MAPPINGS["DirectorShotPicker"]
        assert "prompt_source" in asset_cls.INPUT_TYPES()["optional"]
        assert "prompt_source" in shot_cls.INPUT_TYPES()["optional"]

        # 1. Save new Chinese to prompt_zh while keeping original English prompt intact
        save_out = asset_cls().pick_asset(
            manifest_json=manifest_dst.read_text(encoding="utf-8"),
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_override="全新中文青瓷茶罐，带柔和琥珀晨光",
            zh_to_en_mode="off",
            save_override_to_manifest=True,
            manifest_rel_path="project_manifest.json",
        )
        assert "sync_notice" in save_out["ui"]
        updated_manifest_json = manifest_dst.read_text(encoding="utf-8")

        # 2. Clear prompt_override:
        #    - en_first + off -> original English prompt
        out_en = asset_cls().pick_asset(
            manifest_json=updated_manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_source="en_first",
            zh_to_en_mode="off",
        )
        assert out_en[1] == orig_asset_en

        #    - zh_first + off -> newly saved prompt_zh
        out_zh = asset_cls().pick_asset(
            manifest_json=updated_manifest_json,
            project_root=str(tmp_path),
            asset_id="prod_tea_can",
            prompt_source="zh_first",
            zh_to_en_mode="off",
        )
        assert out_zh[1] == "全新中文青瓷茶罐，带柔和琥珀晨光"

        #    - en_first + translate_via_llm -> translates newly saved prompt_zh (NOT old English)
        monkeypatch.setenv("DIRECTOR_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        captured_user_prompts: list[str] = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            captured_user_prompts.append(body["messages"][1]["content"])
            resp = mock.MagicMock()
            resp.read.return_value = json.dumps({
                "choices": [{"message": {"content": "A brand-new celadon tea canister bathed in warm amber morning light."}}]
            }).encode("utf-8")
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out_tr = asset_cls().pick_asset(
                manifest_json=updated_manifest_json,
                project_root=str(tmp_path),
                asset_id="prod_tea_can",
                prompt_source="en_first",
                zh_to_en_mode="translate_via_llm",
            )
            assert "warm amber morning light" in out_tr[1]
            assert captured_user_prompts == ["全新中文青瓷茶罐，带柔和琥珀晨光"]

        # 3. IS_CHANGED distinguishes en_first vs zh_first
        sig_en = asset_cls.IS_CHANGED(updated_manifest_json, str(tmp_path), prompt_source="en_first")
        sig_zh = asset_cls.IS_CHANGED(updated_manifest_json, str(tmp_path), prompt_source="zh_first")
        assert sig_en != sig_zh


