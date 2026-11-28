import json

from scripts.deploy.csl_daily_contract import CONTRACT, load_gloss_tokens


def test_contract_matches_best_residual020_pipeline():
    assert CONTRACT.checkpoint_sha256 == (
        "fea9917f7d170ddd2a89403fc97cc203e81291ca45a7d5e065dccdfebd9b009a"
    )
    assert CONTRACT.point_count == 77
    assert CONTRACT.class_count == 2005
    assert CONTRACT.blank_id == 2004
    assert CONTRACT.token_min_id == 4
    assert CONTRACT.token_max_id == 2003
    assert CONTRACT.residual_scale == 0.2
    assert CONTRACT.temperature == 1.8
    assert CONTRACT.blank_bias == -0.30
    assert CONTRACT.beam_width == 10
    assert CONTRACT.token_top_k == 12
    assert CONTRACT.android_lite_runtime_version == "1.13.1"


def test_gloss_tokens_keep_training_ids_and_chinese_text():
    tokens = load_gloss_tokens(CONTRACT.vocabulary_path)

    assert len(tokens) == 2004
    assert tokens[:7] == ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "我", "他", "你"]
    assert tokens[2003] == "欠"


def test_holistic77_indices_match_training_layout():
    assert CONTRACT.body_indices == (0, 11, 12, 13, 14, 15, 16, 23, 24)
    assert len(CONTRACT.face_indices) == 26
    assert CONTRACT.face_indices[:4] == (10, 70, 63, 105)
    assert CONTRACT.face_indices[-3:] == (234, 454, 152)


def test_packaged_model_manifest_targets_the_bundled_android_lite_runtime():
    ptl_manifest_path = CONTRACT.output_path.with_suffix(CONTRACT.output_path.suffix + ".manifest.json")
    onnx_manifest_path = CONTRACT.output_path.with_name(
        CONTRACT.output_path.stem + "_fp16.onnx.manifest.json"
    )
    assert ptl_manifest_path.is_file() or onnx_manifest_path.is_file()

    if ptl_manifest_path.is_file():
        manifest = json.loads(ptl_manifest_path.read_text(encoding="utf-8"))
        assert manifest["android_lite_runtime_version"] == CONTRACT.android_lite_runtime_version
        assert manifest["torch_version"].startswith(CONTRACT.android_lite_runtime_version)

    if onnx_manifest_path.is_file():
        manifest = json.loads(onnx_manifest_path.read_text(encoding="utf-8"))
        assert manifest["runtime"] == "onnxruntime_mobile"
        assert manifest["precision"] == "fp16"
        assert manifest["source_checkpoint_sha256"] == CONTRACT.checkpoint_sha256
        assert manifest["decoder"]["blank_id"] == CONTRACT.blank_id
        assert manifest["decoder"]["beam_width"] == CONTRACT.beam_width
