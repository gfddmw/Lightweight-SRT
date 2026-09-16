import json

import pytest

from scripts.evaluation.android_eval_bundle import EvaluationSample, prepare_batch
from scripts.evaluation.android_run_contract import (
    canonical_json,
    run_id,
    validate_evaluation_semantics,
    validate_lifecycle_record,
)
from scripts.evaluation import run_android_csl_daily_evaluation as runner


def complete_contract() -> dict[str, object]:
    return {
        "schema_version": 1,
        "apk_sha256": "a" * 64,
        "ptl_sha256": "b" * 64,
        "hand_task_sha256": "c" * 64,
        "pose_task_sha256": "d" * 64,
        "face_task_sha256": "e" * 64,
        "vocab_sha256": "f" * 64,
        "mediapipe_version": "0.10.14",
        "pytorch_lite_version": "1.13.1",
        "decoder_temperature": 1.9,
        "decoder_blank_bias": -0.16,
        "decoder_beam_width": 10,
        "decoder_token_top_k": 12,
        "decoder_blank_id": 2004,
        "decoder_token_min_id": 4,
        "decoder_token_max_id": 2003,
        "geometry": {"channels": 3, "points": 77},
        "mirroring": {"input_mirrored": False},
        "crop": {"policy": "full_decoded_frame"},
        "video_target_fps": 15.0,
        "scheduling": {
            "hand_interval": 1,
            "pose_interval": 3,
            "face_interval": 5,
            "hand_detection_confidence": 0.5,
            "hand_presence_confidence": 0.5,
            "hand_tracking_confidence": 0.5,
        },
        "repair_mode": "whole_clip_edge_fill_linear_interpolation",
        "evaluation_semantics": "quality_whole_clip",
        "git_commit": "0123456789abcdef0123456789abcdef01234567",
    }


def complete_lifecycle_record() -> dict[str, object]:
    return {
        "camera_or_decoder_frames": 30,
        "gate_accepted": 15,
        "task_submitted": 15,
        "task_callbacks": 14,
        "task_busy_drops": 1,
        "queue_replacements": 2,
        "max_queue_depth": 1,
        "retained_frame_age_ms": 12.5,
        "finalization_started_at_ms": 1_000,
        "finalization_completed_at_ms": 1_050,
    }


def test_canonical_json_is_independent_of_mapping_insertion_order():
    contract = complete_contract()

    assert canonical_json(contract) == canonical_json(dict(reversed(contract.items())))
    assert canonical_json(contract) == json.dumps(
        contract,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("apk_sha256", "0" * 64),
        ("ptl_sha256", "1" * 64),
        ("hand_task_sha256", "2" * 64),
        ("pose_task_sha256", "3" * 64),
        ("face_task_sha256", "4" * 64),
        ("vocab_sha256", "5" * 64),
        ("mediapipe_version", "new-mediapipe"),
        ("pytorch_lite_version", "new-pytorch"),
        ("decoder_temperature", 2.0),
        ("decoder_blank_bias", -0.2),
        ("decoder_beam_width", 11),
        ("decoder_token_top_k", 13),
        ("decoder_blank_id", 2003),
        ("decoder_token_min_id", 5),
        ("decoder_token_max_id", 2002),
        ("geometry", {"channels": 3, "points": 78}),
        ("mirroring", {"input_mirrored": True}),
        ("crop", {"policy": "center_square"}),
        ("video_target_fps", 12.0),
        ("scheduling", {"hand_interval": 1, "pose_interval": 4, "face_interval": 5}),
        ("repair_mode", "endpoint_online_repair"),
        ("evaluation_semantics", "realtime_replay"),
        ("git_commit", "f" * 40),
    ],
)
def test_run_id_changes_when_any_artifact_or_policy_changes(field, replacement):
    contract = complete_contract()

    assert run_id(contract) != run_id({**contract, field: replacement})


def test_run_id_rejects_an_incomplete_contract():
    contract = complete_contract()
    del contract["hand_task_sha256"]

    with pytest.raises(ValueError, match="hand_task_sha256"):
        run_id(contract)


def test_run_contract_requires_the_complete_decoder_configuration():
    contract = complete_contract()
    del contract["decoder_blank_id"]

    with pytest.raises(ValueError, match="decoder_blank_id"):
        run_id(contract)


@pytest.mark.parametrize(
    "git_commit",
    ["", "abc123", "A" * 40, "g" * 40, "0" * 39, "0" * 41],
)
def test_run_contract_requires_a_full_lowercase_git_object_id(git_commit):
    with pytest.raises(ValueError, match="git_commit"):
        run_id({**complete_contract(), "git_commit": git_commit})


def test_artifact_digest_case_is_normalized_before_run_id_is_derived():
    contract = {**complete_contract(), "test_apk_sha256": "b" * 64}
    uppercase = {
        **contract,
        "apk_sha256": str(contract["apk_sha256"]).upper(),
        "hand_task_sha256": str(contract["hand_task_sha256"]).upper(),
        "test_apk_sha256": str(contract["test_apk_sha256"]).upper(),
    }

    assert run_id(uppercase) == run_id(contract)
    normalized = json.loads(canonical_json(uppercase))
    assert normalized["apk_sha256"] == contract["apk_sha256"]
    assert normalized["hand_task_sha256"] == contract["hand_task_sha256"]
    assert normalized["test_apk_sha256"] == contract["test_apk_sha256"]


def test_unknown_evaluation_semantics_is_a_controlled_validation_error():
    with pytest.raises(ValueError, match="unsupported evaluation semantics"):
        run_id({**complete_contract(), "evaluation_semantics": "unknown"})


def test_video_evidence_requires_explicit_non_ambiguous_semantics():
    with pytest.raises(ValueError, match="ambiguous"):
        validate_evaluation_semantics(
            mode="video",
            evaluation_semantics=None,
            sequence_mode="whole_clip_aligned",
        )

    assert (
        validate_evaluation_semantics(
            mode="video",
            evaluation_semantics="quality_whole_clip",
            sequence_mode="whole_clip_aligned",
        )
        == "quality_whole_clip"
    )
    assert (
        validate_evaluation_semantics(
            mode="video",
            evaluation_semantics="realtime_replay",
            sequence_mode="endpoint",
        )
        == "realtime_replay"
    )


def test_quality_and_realtime_semantics_reject_the_wrong_sequence_policy():
    with pytest.raises(ValueError, match="whole_clip_aligned"):
        validate_evaluation_semantics(
            mode="video",
            evaluation_semantics="quality_whole_clip",
            sequence_mode="endpoint",
        )
    with pytest.raises(ValueError, match="endpoint"):
        validate_evaluation_semantics(
            mode="video",
            evaluation_semantics="realtime_replay",
            sequence_mode="whole_clip_aligned",
        )


def test_lifecycle_record_enforces_callback_reconciliation_and_depth_one_queue():
    record = complete_lifecycle_record()
    validate_lifecycle_record(record)

    with pytest.raises(ValueError, match="task_submitted"):
        validate_lifecycle_record({**record, "task_callbacks": 13})
    with pytest.raises(ValueError, match="max_queue_depth"):
        validate_lifecycle_record({**record, "max_queue_depth": 2})


def test_quality_semantics_forbid_any_drop_or_queue_replacement():
    record = complete_lifecycle_record()

    with pytest.raises(ValueError, match="quality_whole_clip"):
        validate_lifecycle_record(record, evaluation_semantics="quality_whole_clip")

    validate_lifecycle_record(
        {
            **record,
            "task_callbacks": 15,
            "task_busy_drops": 0,
            "queue_replacements": 0,
        },
        evaluation_semantics="quality_whole_clip",
    )


def test_lifecycle_record_requires_finalization_timestamps_in_order():
    record = complete_lifecycle_record()
    del record["finalization_started_at_ms"]
    with pytest.raises(ValueError, match="finalization_started_at_ms"):
        validate_lifecycle_record(record)

    record = complete_lifecycle_record()
    record["finalization_completed_at_ms"] = 999
    with pytest.raises(ValueError, match="finalization"):
        validate_lifecycle_record(record)


def test_p0_video_manifest_persists_semantics_and_immutable_contract(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    contract = complete_contract()

    batch = prepare_batch(
        [EvaluationSample("sample", "hello", video)],
        mode="video",
        destination=tmp_path / "batch",
        video_sequence_mode="whole_clip_aligned",
        evaluation_semantics="quality_whole_clip",
        run_contract=contract,
    )

    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["evaluation_semantics"] == "quality_whole_clip"
    assert manifest["run_contract"] == contract
    assert manifest["run_id"] == run_id(contract)


def test_p0_manifest_persists_artifact_digests_in_lowercase(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    contract = {**complete_contract(), "apk_sha256": "A" * 64}

    batch = prepare_batch(
        [EvaluationSample("sample", "hello", video)],
        mode="video",
        destination=tmp_path / "batch",
        video_sequence_mode="whole_clip_aligned",
        evaluation_semantics="quality_whole_clip",
        run_contract=contract,
    )

    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    assert manifest["run_contract"]["apk_sha256"] == "a" * 64


def test_p0_realtime_manifest_fails_closed_until_paced_queue_exists(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    contract = {
        **complete_contract(),
        "evaluation_semantics": "realtime_replay",
        "repair_mode": "endpoint_online_repair",
    }

    with pytest.raises(ValueError, match="realtime_replay.*not available"):
        prepare_batch(
            [EvaluationSample("sample", "hello", video)],
            mode="video",
            destination=tmp_path / "batch",
            video_sequence_mode="endpoint",
            evaluation_semantics="realtime_replay",
            run_contract=contract,
        )


def test_explicit_realtime_manifest_without_contract_cannot_use_legacy_schema(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")

    with pytest.raises(ValueError, match="explicit evaluation semantics.*run contract"):
        prepare_batch(
            [EvaluationSample("sample", "hello", video)],
            mode="video",
            destination=tmp_path / "batch",
            video_sequence_mode="endpoint",
            evaluation_semantics="realtime_replay",
        )


def test_checkpoint_persists_contract_and_rejects_invalid_lifecycle(tmp_path):
    output = tmp_path / "evaluation.json"
    contract = complete_contract()
    record = {
        "sample_id": "sample",
        "reference": "a",
        "prediction": "a",
        "latency_ms": 50,
        **complete_lifecycle_record(),
        "task_callbacks": 15,
        "task_busy_drops": 0,
        "queue_replacements": 0,
    }

    payload = runner.write_evaluation_checkpoint(
        output=output,
        serial="phone",
        mode="video",
        split="test",
        requested_samples=1,
        records=[record],
        complete=True,
        video_sequence_mode="whole_clip_aligned",
        evaluation_semantics="quality_whole_clip",
        run_contract=contract,
    )

    assert payload["schema_version"] == 2
    assert payload["evaluation_semantics"] == "quality_whole_clip"
    assert payload["run_contract"] == contract
    assert payload["run_id"] == run_id(contract)

    with pytest.raises(ValueError, match="max_queue_depth"):
        runner.write_evaluation_checkpoint(
            output=output,
            serial="phone",
            mode="video",
            split="test",
            requested_samples=1,
            records=[{**record, "max_queue_depth": 2}],
            complete=False,
            video_sequence_mode="whole_clip_aligned",
            evaluation_semantics="quality_whole_clip",
            run_contract=contract,
        )


def test_checkpoint_cannot_write_explicit_realtime_semantics_as_schema_v1(tmp_path):
    with pytest.raises(ValueError, match="explicit evaluation semantics.*run contract"):
        runner.write_evaluation_checkpoint(
            output=tmp_path / "evaluation.json",
            serial="phone",
            mode="video",
            split="test",
            requested_samples=1,
            records=[],
            complete=False,
            video_sequence_mode="endpoint",
            evaluation_semantics="realtime_replay",
        )


def test_runner_builds_contract_from_the_exact_apk_and_bundled_assets(tmp_path):
    assets = tmp_path / "android" / "app" / "src" / "main" / "assets"
    assets.mkdir(parents=True)
    for name in (
        "csl_daily_holistic77_residual020_v1.ptl",
        "hand_landmarker.task",
        "pose_landmarker_lite.task",
        "face_landmarker.task",
        "csl_daily_gloss_vocab.txt",
    ):
        (assets / name).write_bytes(name.encode("ascii"))
    gradle = tmp_path / "android" / "app" / "build.gradle.kts"
    gradle.write_text(
        'implementation("com.google.mediapipe:tasks-vision:0.10.14")\n'
        'implementation("org.pytorch:pytorch_android_lite:1.13.1")\n',
        encoding="utf-8",
    )
    apk = tmp_path / "app-debug.apk"
    apk.write_bytes(b"exact installed apk")
    test_apk = tmp_path / "app-debug-androidTest.apk"
    test_apk.write_bytes(b"exact instrumentation apk")

    contract = runner.build_android_run_contract(
        project_root=tmp_path,
        apk=apk,
        test_apk=test_apk,
        evaluation_semantics="quality_whole_clip",
        video_target_fps=15.0,
        video_pose_interval=3,
        video_face_interval=5,
        hand_detection_confidence=0.4,
        hand_presence_confidence=0.3,
        hand_tracking_confidence=0.7,
        torch_threads=4,
        git_commit="0123456789abcdef0123456789abcdef01234567",
    )

    assert contract["apk_sha256"] != contract["ptl_sha256"]
    assert contract["test_apk_sha256"] != contract["apk_sha256"]
    assert contract["mediapipe_version"] == "0.10.14"
    assert contract["pytorch_lite_version"] == "1.13.1"
    assert contract["scheduling"] == {
        "hand_interval": 1,
        "pose_interval": 3,
        "face_interval": 5,
        "hand_detection_confidence": 0.4,
        "hand_presence_confidence": 0.3,
        "hand_tracking_confidence": 0.7,
        "torch_threads": 4,
    }
    assert contract["repair_mode"] == "whole_clip_edge_fill_linear_interpolation"
    assert len(run_id(contract)) == 64


def test_holistic_canary_contract_fingerprints_its_own_model_and_dependency(tmp_path):
    main_assets = tmp_path / "android" / "app" / "src" / "main" / "assets"
    canary_assets = (
        tmp_path / "android" / "app" / "src" / "holisticCanary" / "assets"
    )
    main_assets.mkdir(parents=True)
    canary_assets.mkdir(parents=True)
    for name in (
        "csl_daily_holistic77_residual020_v1.ptl",
        "hand_landmarker.task",
        "pose_landmarker_lite.task",
        "face_landmarker.task",
        "csl_daily_gloss_vocab.txt",
    ):
        (main_assets / name).write_bytes(name.encode("ascii"))
    holistic_model = canary_assets / "holistic_landmarker.task"
    holistic_model.write_bytes(b"isolated holistic model")
    (tmp_path / "android" / "app" / "build.gradle.kts").write_text(
        '"threeTasksImplementation"("com.google.mediapipe:tasks-vision:0.10.14")\n'
        '"holisticCanaryImplementation"("com.google.mediapipe:tasks-vision:1.0.0")\n'
        'implementation("org.pytorch:pytorch_android_lite:1.13.1")\n',
        encoding="utf-8",
    )
    apk = tmp_path / "app-holisticCanary-debug.apk"
    test_apk = tmp_path / "app-holisticCanary-debug-androidTest.apk"
    apk.write_bytes(b"canary apk")
    test_apk.write_bytes(b"canary test apk")

    contract = runner.build_android_run_contract(
        project_root=tmp_path,
        apk=apk,
        test_apk=test_apk,
        front_end="holistic_canary",
        evaluation_semantics="quality_whole_clip",
        video_target_fps=15.0,
        video_pose_interval=1,
        video_face_interval=1,
        hand_detection_confidence=0.5,
        hand_presence_confidence=0.3,
        hand_tracking_confidence=0.3,
        torch_threads=4,
        git_commit="0123456789abcdef0123456789abcdef01234567",
    )

    assert contract["front_end"] == "holistic_canary"
    assert contract["mediapipe_version"] == "1.0.0"
    assert contract["holistic_task_sha256"] == runner.file_sha256(holistic_model)
    assert "hand_task_sha256" not in contract
    assert contract["scheduling"]["pose_interval"] == 1
    assert contract["scheduling"]["face_interval"] == 1


def test_cli_accepts_explicit_evaluation_semantics(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--evaluation-semantics", "quality_whole_clip"],
    )

    assert runner._parse_args().evaluation_semantics == "quality_whole_clip"


def test_cli_rejects_realtime_evidence_before_touching_adb(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--mode", "video", "--evaluation-semantics", "realtime_replay"],
    )
    monkeypatch.setattr(
        runner,
        "resolve_adb",
        lambda **_: pytest.fail("ADB must not be touched for unavailable realtime evidence"),
    )

    with pytest.raises(ValueError, match="realtime_replay.*not available"):
        runner.main()


def test_resume_requires_the_identical_run_contract(tmp_path):
    output = tmp_path / "evaluation.json"
    contract = complete_contract()
    output.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "complete": False,
                "mode": "video",
                "split": "test",
                "requested_samples": 1,
                "torch_threads": None,
                "video_sequence_mode": "whole_clip_aligned",
                "evaluation_semantics": "quality_whole_clip",
                "run_contract": contract,
                "run_id": run_id(contract),
                "records": [],
            }
        ),
        encoding="utf-8",
    )
    different_contract = {**contract, "git_commit": "f" * 40}

    with pytest.raises(ValueError, match="run ID"):
        runner.load_resume_records(
            output,
            mode="video",
            split="test",
            video_sequence_mode="whole_clip_aligned",
            samples=[EvaluationSample("a", "A", tmp_path / "a.mp4")],
            evaluation_semantics="quality_whole_clip",
            run_contract=different_contract,
        )


def test_device_result_must_match_contract_and_lifecycle():
    contract = complete_contract()
    record = {
        "sample_id": "a",
        **complete_lifecycle_record(),
        "task_callbacks": 15,
        "task_busy_drops": 0,
        "queue_replacements": 0,
    }
    payload = {
        "schema_version": 2,
        "mode": "video",
        "evaluation_semantics": "quality_whole_clip",
        "run_id": run_id(contract),
        "run_contract": contract,
        "records": [record],
    }

    assert runner.validate_device_batch_result(
        payload,
        mode="video",
        evaluation_semantics="quality_whole_clip",
        run_contract=contract,
    ) == [record]

    with pytest.raises(RuntimeError, match="max_queue_depth"):
        runner.validate_device_batch_result(
            {**payload, "records": [{**record, "max_queue_depth": 2}]},
            mode="video",
            evaluation_semantics="quality_whole_clip",
            run_contract=contract,
        )

    with pytest.raises(RuntimeError, match="run contract"):
        runner.validate_device_batch_result(
            {**payload, "run_contract": {**contract, "git_commit": "changed"}},
            mode="video",
            evaluation_semantics="quality_whole_clip",
            run_contract=contract,
        )
