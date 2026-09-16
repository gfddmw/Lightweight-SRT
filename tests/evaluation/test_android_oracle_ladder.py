import json
import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest

from scripts.evaluation.android_oracle_ladder import (
    LADDER_LAYERS,
    classify_gap,
    first_diverging_layer,
    paired_report,
    persist_sample_ladder,
    select_paired_sample_ids,
    validate_canary_report,
    validate_l0_protocol,
    load_prediction_evidence,
    canonical_l0_frames,
    write_prediction_evidence,
    canonical_frame_sha256,
)


def _layer_hashes(prefix="same"):
    return {layer: (prefix.encode() + layer.encode()).hex().ljust(64, "0")[:64] for layer in LADDER_LAYERS}


def _prediction(tokens, *, source_layer, source_hash, model_hash, decoder_hash, run_id, sample_id):
    return {
        "tokens": tokens,
        "provenance": {
            "source_layer": source_layer,
            "source_layer_hash": source_hash,
            "model_hash": model_hash,
            "decoder_config_hash": decoder_hash,
            "run_id": run_id,
            "sample_id": sample_id,
        },
    }


def _paired_record(sample_id, reference, predictions):
    pc = _layer_hashes(f"pc-{sample_id}")
    android = _layer_hashes(f"android-{sample_id}")
    run_id = "1" * 64
    pc_model = "2" * 64
    android_model = "3" * 64
    pc_decoder = "4" * 64
    android_decoder = "5" * 64
    routes = {
        "l3_pc_to_pc_model_decoder": ("L3-PC", pc["L3"], pc_model, pc_decoder),
        "l3_pc_to_android_model_decoder": ("L3-PC", pc["L3"], android_model, android_decoder),
        "l3_android_to_android_model_decoder": ("L3-Android", android["L3"], android_model, android_decoder),
        "endpoint_to_android_model_decoder": ("endpoint", android["L2"], android_model, android_decoder),
    }
    return {
        "sample_id": sample_id,
        "pc_sample_id": sample_id,
        "android_sample_id": sample_id,
        "run_id": run_id,
        "reference_tokens": reference,
        "pc_layer_hashes": pc,
        "android_layer_hashes": android,
        "pc_model_hash": pc_model,
        "android_model_hash": android_model,
        "pc_decoder_config_hash": pc_decoder,
        "android_decoder_config_hash": android_decoder,
        "predictions": {
            key: _prediction(
                predictions[key],
                source_layer=values[0],
                source_hash=values[1],
                model_hash=values[2],
                decoder_hash=values[3],
                run_id=run_id,
                sample_id=sample_id,
            )
            for key, values in routes.items()
        },
    }


def test_classify_gap_attributes_identical_logits_with_different_tokens_to_decoder():
    logits = np.zeros((2, 2005), dtype=np.float32)

    assert classify_gap(logits, logits.copy(), [4, 5], [4, 6]) == "decoder"


def test_first_diverging_layer_uses_l0_to_l5_order():
    pc = _layer_hashes()
    android = dict(pc)
    android["L2"] = "different"
    android["L4"] = "also-different"

    assert first_diverging_layer(pc, android) == "L2"


def test_paired_report_requires_identical_sample_ids_and_reports_four_wers():
    records = [
        _paired_record(
            "S1", ["A", "B"], {
                "l3_pc_to_pc_model_decoder": ["A", "B"],
                "l3_pc_to_android_model_decoder": ["A"],
                "l3_android_to_android_model_decoder": ["A", "C"],
                "endpoint_to_android_model_decoder": [],
            },
        ),
        _paired_record(
            "S2", ["C"], {
                "l3_pc_to_pc_model_decoder": ["C"],
                "l3_pc_to_android_model_decoder": ["C"],
                "l3_android_to_android_model_decoder": ["C"],
                "endpoint_to_android_model_decoder": ["C"],
            },
        ),
    ]

    with pytest.raises(TypeError):
        paired_report(records, limit=2)


def test_paired_report_rejects_missing_identity_or_layer_hashes():
    record = _paired_record("S1", ["A"], {key: ["A"] for key in (
        "l3_pc_to_pc_model_decoder", "l3_pc_to_android_model_decoder",
        "l3_android_to_android_model_decoder", "endpoint_to_android_model_decoder",
    )})
    del record["pc_sample_id"]
    with pytest.raises(TypeError):
        paired_report([record], limit=10)


def test_paired_report_rejects_forged_prediction_route_label():
    keys = tuple((
        "l3_pc_to_pc_model_decoder", "l3_pc_to_android_model_decoder",
        "l3_android_to_android_model_decoder", "endpoint_to_android_model_decoder",
    ))
    record = _paired_record("S1", ["A"], {key: ["A"] for key in keys})
    record["predictions"]["l3_pc_to_pc_model_decoder"]["provenance"]["model_hash"] = record["android_model_hash"]
    with pytest.raises(TypeError):
        paired_report([record], limit=10)


def test_100_sample_run_requires_matching_10_sample_canary():
    ids = [f"S{i:03d}" for i in range(100)]
    canary = {"sample_ids": ids[:10], "run_contract_hash": "a" * 64, "passed": True}
    validate_canary_report(canary, sample_ids=ids, run_contract_hash="a" * 64)
    with pytest.raises(ValueError, match="canary"):
        validate_canary_report(None, sample_ids=ids, run_contract_hash="a" * 64)
    with pytest.raises(ValueError, match="prefix"):
        validate_canary_report({**canary, "sample_ids": ids[1:11]}, sample_ids=ids, run_contract_hash="a" * 64)


def test_select_paired_sample_ids_is_exact_deterministic_and_supports_10_then_100():
    pc_ids = [f"S{i:03d}" for i in range(101)]
    android_ids = list(reversed(pc_ids))

    assert select_paired_sample_ids(pc_ids, android_ids, limit=10) == pc_ids[:10]
    assert len(select_paired_sample_ids(pc_ids, android_ids, limit=100)) == 100
    with pytest.raises(ValueError, match="identical sample set"):
        select_paired_sample_ids(pc_ids, android_ids[:-1], limit=10)
    with pytest.raises(ValueError, match="10 or 100"):
        select_paired_sample_ids(pc_ids, android_ids, limit=11)


def test_persist_sample_ladder_writes_all_layers_with_reproducible_hashes(tmp_path):
    frames = [
        {"timestamp_us": 1_000, "sha256": "a" * 64},
        {"timestamp_us": 2_000, "sha256": "b" * 64},
    ]
    raw = np.zeros((2, 77, 3), dtype=np.float32)
    repaired = np.ones((2, 77, 3), dtype=np.float32)
    layers = {
        "L0": frames,
        "L1": raw,
        "L2": repaired,
        "L3": {
            "joint": repaired,
            "bone": np.zeros_like(repaired),
            "motion": np.zeros_like(repaired),
        },
        "L4": np.zeros((1, 2005), dtype=np.float32),
        "L5": [4, 9],
    }

    first = persist_sample_ladder(tmp_path, "S1", layers)
    second = persist_sample_ladder(tmp_path, "S1", layers)

    assert list(first["layers"]) == list(LADDER_LAYERS)
    assert first["layer_hashes"] == second["layer_hashes"]
    manifest = json.loads((tmp_path / "S1" / "manifest.json").read_text("utf-8"))
    assert manifest["layers"]["L1"]["shape"] == [2, 77, 3]
    assert manifest["layers"]["L4"]["shape"] == [1, 2005]
    assert manifest["layers"]["L5"]["token_ids"] == [4, 9]


def test_l0_protocol_requires_actual_frame_contract_fields():
    protocol = {
        "orientation": "decoded_rotation_applied",
        "crop": "full_frame",
        "mirror": False,
        "rgb_byte_order": "R,G,B",
        "dimensions": {"width": 2, "height": 1},
        "row_major": True,
    }
    assert validate_l0_protocol(protocol) == protocol
    with pytest.raises(ValueError, match="rgb_byte_order"):
        validate_l0_protocol({**protocol, "rgb_byte_order": "ARGB"})


def test_prediction_evidence_rejects_forged_hash_without_actual_files(tmp_path):
    evidence = {
        "route": "pc_l3_pc_model_decoder",
        "run_id": "a" * 64,
        "sample_id": "S1",
        "l3_path": str(tmp_path / "missing-l3.npy"),
        "l3_sha256": "b" * 64,
        "l4_path": str(tmp_path / "missing-l4.npy"),
        "l4_sha256": "c" * 64,
        "l5_path": str(tmp_path / "missing-l5.json"),
        "l5_sha256": "d" * 64,
        "model_path": str(tmp_path / "missing.ptl"),
        "model_sha256": "e" * 64,
        "decoder_config_path": str(tmp_path / "missing.json"),
        "decoder_config_sha256": "f" * 64,
    }
    with pytest.raises(ValueError, match="does not exist"):
        load_prediction_evidence(evidence)


def test_l0_writer_hashes_actual_frame_bytes_and_source(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    frames, protocol = canonical_l0_frames(
        source_video=source, frame_bytes=[b"rgb000", b"rgb111"],
        timestamps_us=[0, 1_000], width=2, height=1,
    )
    assert frames[0]["sha256"] != "0" * 64
    assert protocol["source_video_sha256"] == __import__("hashlib").sha256(b"video").hexdigest()
    assert canonical_frame_sha256(2, 1, b"rgb000") == hashlib.sha256(struct.pack("<II", 2, 1) + b"rgb000").hexdigest()


def test_trusted_ten_sample_e2e_uses_real_srtf_srtt_and_receipts(tmp_path):
    from scripts.evaluation.android_run_contract import run_id as make_run_id
    model_bytes = b"trusted-model"
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    contract = {"schema_version":1,"apk_sha256":"a"*64,"ptl_sha256":model_hash,
        "hand_task_sha256":"b"*64,"pose_task_sha256":"c"*64,"face_task_sha256":"d"*64,"vocab_sha256":"e"*64,
        "mediapipe_version":"0.10.14","pytorch_lite_version":"1.13.1","decoder_temperature":1.0,"decoder_blank_bias":0.0,
        "decoder_beam_width":1,"decoder_token_top_k":1,"decoder_blank_id":2004,"decoder_token_min_id":4,"decoder_token_max_id":2003,
        "geometry":{"channels":3,"points":77},"mirroring":{"input_mirrored":False},"crop":{"policy":"full_decoded_frame"},
        "video_target_fps":15.0,"scheduling":{"hand_interval":1,"pose_interval":3,"face_interval":5},
        "repair_mode":"whole_clip_edge_fill_linear_interpolation","evaluation_semantics":"quality_whole_clip","git_commit":"0"*40}
    run = make_run_id(contract); contract_path = tmp_path / "run_contract.json"
    contract_path.write_text(json.dumps({"run_contract":contract,"run_id":run}), encoding="utf-8")
    pc_root, an_root = tmp_path/"pc", tmp_path/"android"; records=[]
    decoder = {k:v for k,v in contract.items() if k.startswith("decoder_")}; decoder_bytes=json.dumps(decoder,sort_keys=True,separators=(",",":")).encode()
    for i in range(10):
        sid=f"S{i:02d}"; dirs=[pc_root/run/sid,an_root/run/sid]; [d.mkdir(parents=True) for d in dirs]
        preds={}
        for d in dirs:
            (d/"model.ptl").write_bytes(model_bytes); (d/"decoder.json").write_bytes(decoder_bytes)
            x=np.zeros((1,77,3),dtype="<f4").transpose(2,0,1); l3=struct.pack("<4sIII",b"SRTF",1,1,77)+x.tobytes()
            y=np.zeros((1,2005),dtype="<f4"); y[0,4+i%2]=1; l4=struct.pack("<4sII",b"SRTT",1,2)+struct.pack("<II",1,2005)+y.tobytes()
            def put(name,data,shape,dtype="float32"):
                p=d/name;p.write_bytes(data);return {"path":name,"sha256":hashlib.sha256(data).hexdigest(),"size":len(data),"shape":shape,"dtype":dtype}
            layers={"L0":put("l0.json",b"[0]",[1],"json"),"L1":put("l1.srtf",l3,[1,77,3]),"L2":put("l2.srtf",l3,[1,77,3]),"L3":{"streams":{n:put(n+".srtf",l3,[1,77,3]) for n in ("joint","bone","motion")}},"L4":put("l4.srtt",l4,[1,2005]),"L5":dict(put("l5.json",b"[4]",[1],"json"),token_schema="int_list")}
            (d/"oracle_manifest.json").write_text(json.dumps({"run_id":run,"sample_id":sid,"layers":layers}),encoding="utf-8")
        for route, d in (("pc_l3_pc_model_decoder",dirs[0]),("pc_l3_android_model_decoder",dirs[0]),("android_l3_android_model_decoder",dirs[1]),("endpoint_android_model_decoder",dirs[1])):
            receipt=tmp_path/f"{sid}_{route}.json"; write_prediction_evidence(receipt,route=route,run_id=run,sample_id=sid,l3_path=d/"joint.srtf",l4_path=d/"l4.srtt",l5_path=d/"l5.json",model_path=d/"model.ptl",decoder_config_path=d/"decoder.json"); preds[route]=json.loads(receipt.read_text())
        records.append({"sample_id":sid,"pc_sample_id":sid,"android_sample_id":sid,"run_id":run,"reference_tokens":[4],"predictions":preds})
    report=paired_report(records,limit=10,trusted_run_contract_path=contract_path,pc_oracle_root=pc_root,android_oracle_root=an_root)
    assert report["sample_ids_identical"] and report["complete"] and report["passed"] and len(report["samples"])==10
    assert len(report["wer"])==4 and any("gap_class" in sample for sample in report["samples"])


def test_ten_sample_retrieval_then_paired_report_uses_real_android_namespace(tmp_path, monkeypatch):
    """Exercise the complete PC/trusted + fake-ADB Android retrieval boundary."""
    from scripts.evaluation import run_android_csl_daily_evaluation as runner
    from scripts.evaluation.android_run_contract import run_id as make_run_id

    model_bytes = b"trusted-model"
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    contract = {
        "schema_version": 1, "apk_sha256": "a" * 64, "ptl_sha256": model_hash,
        "hand_task_sha256": "b" * 64, "pose_task_sha256": "c" * 64,
        "face_task_sha256": "d" * 64, "vocab_sha256": "e" * 64,
        "mediapipe_version": "0.10.14", "pytorch_lite_version": "1.13.1",
        "decoder_temperature": 1.0, "decoder_blank_bias": 0.0,
        "decoder_beam_width": 1, "decoder_token_top_k": 1,
        "decoder_blank_id": 2004, "decoder_token_min_id": 4,
        "decoder_token_max_id": 2003, "geometry": {"channels": 3, "points": 77},
        "mirroring": {"input_mirrored": False}, "crop": {"policy": "full_decoded_frame"},
        "video_target_fps": 15.0,
        "scheduling": {"hand_interval": 1, "pose_interval": 3, "face_interval": 5},
        "repair_mode": "whole_clip_edge_fill_linear_interpolation",
        "evaluation_semantics": "quality_whole_clip", "git_commit": "0" * 40,
    }
    run = make_run_id(contract)
    contract_path = tmp_path / "run_contract.json"
    contract_path.write_text(json.dumps({"run_contract": contract, "run_id": run}), encoding="utf-8")
    pc_root, android_root = tmp_path / "pc", tmp_path / "android"
    payloads = {}
    records = []
    decoder_bytes = json.dumps(
        {k: v for k, v in contract.items() if k.startswith("decoder_")},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    decoder_hash = hashlib.sha256(decoder_bytes).hexdigest()
    model_path = tmp_path / "model.ptl"
    decoder_path = tmp_path / "decoder.json"
    model_path.write_bytes(model_bytes)
    decoder_path.write_bytes(decoder_bytes)

    def artifact(path, data, shape=None, dtype="float32"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        result = {"path": path.name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        if shape is not None:
            result.update(shape=shape, dtype=dtype)
        return result

    def make_ladder(sample_id, root, *, remote=False):
        sample_dir = root / sample_id
        if remote:
            sample_dir = root / "oracle" / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        array = np.zeros((1, 77, 3), dtype="<f4")
        srtf = struct.pack("<4sIII", b"SRTF", 1, 1, 77) + array.tobytes()
        logits = np.zeros((1, 2005), dtype="<f4")
        logits[0, 4] = 1.0
        srtt = struct.pack("<4sII", b"SRTT", 1, 2) + struct.pack("<II", 1, 2005) + logits.tobytes()
        l0 = json.dumps([{"timestamp_us": 0, "sha256": "1" * 64}]).encode()
        l5 = b"[4]\n"
        blobs = {"l0.json": (l0, None, "json"), "l1.srtf": (srtf, [1, 77, 3], "float32"),
                 "l2.srtf": (srtf, [1, 77, 3], "float32"), "l4.srtt": (srtt, [1, 2005], "float32"),
                 "l5.json": (l5, None, "json"), "joint.srtf": (srtf, [1, 77, 3], "float32"),
                 "bone.srtf": (srtf, [1, 77, 3], "float32"), "motion.srtf": (srtf, [1, 77, 3], "float32")}
        entries = {}
        for name, (data, shape, dtype) in blobs.items():
            local = sample_dir / name
            entry = artifact(local, data, shape, dtype)
            entry["path"] = (f"oracle/{sample_id}/{name}" if remote else name)
            entries[name] = entry
            if remote:
                payloads[f"oracle/{sample_id}/{name}"] = data
        layers = {
            "L0": entries["l0.json"], "L1": entries["l1.srtf"], "L2": entries["l2.srtf"],
            "L3": {"streams": {n: entries[f"{n}.srtf"] for n in ("joint", "bone", "motion")}},
            "L4": entries["l4.srtt"], "L5": dict(entries["l5.json"], token_schema="int_list"),
        }
        manifest = {"schema_version": 1, "sample_id": sample_id, "run_id": run, "complete": True,
                    "l0_protocol": {"orientation": "decoded_rotation_applied", "crop": "full_frame",
                                    "mirror": False, "rgb_byte_order": "R,G,B", "dimensions": {"width": 1, "height": 1}, "row_major": True},
                    "layers": layers}
        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode()
        if remote:
            payloads[f"oracle/{sample_id}/oracle_manifest.json"] = manifest_bytes
        else:
            (sample_dir / "oracle_manifest.json").write_bytes(manifest_bytes)
        return manifest_bytes

    for index in range(10):
        sample_id = f"S{index:02d}"
        make_ladder(sample_id, pc_root / run)
        manifest_bytes = make_ladder(sample_id, tmp_path / "remote", remote=True)
        monkeypatch.setattr(runner, "_read_private_bytes", lambda adb, serial, path: payloads[path.split("batch/")[-1]])
        android_sample = runner.retrieve_oracle_ladder(
            adb=Path("adb"), serial="fake", private_root="files/device_eval/batch",
            record={"sample_id": sample_id, "oracle_ladder_dump": f"oracle/{sample_id}/oracle_manifest.json",
                    "oracle_ladder_sha256": hashlib.sha256(manifest_bytes).hexdigest()},
            output_root=android_root, run_id=run,
        )
        pc_sample = pc_root / run / sample_id
        receipts = {}
        for route, owner_dir in (
            ("pc_l3_pc_model_decoder", pc_sample), ("pc_l3_android_model_decoder", pc_sample),
            ("android_l3_android_model_decoder", android_sample / "oracle" / sample_id),
            ("endpoint_android_model_decoder", android_sample / "oracle" / sample_id),
        ):
            receipt = tmp_path / f"{sample_id}-{route}.json"
            write_prediction_evidence(receipt, route=route, run_id=run, sample_id=sample_id,
                                      l3_path=owner_dir / "joint.srtf", l4_path=owner_dir / "l4.srtt",
                                      l5_path=owner_dir / "l5.json", model_path=model_path,
                                      decoder_config_path=decoder_path)
            receipts[route] = json.loads(receipt.read_text(encoding="utf-8"))
        records.append({"sample_id": sample_id, "pc_sample_id": sample_id, "android_sample_id": sample_id,
                        "run_id": run, "reference_tokens": [4], "predictions": receipts})

    report = paired_report(records, limit=10, trusted_run_contract_path=contract_path,
                           pc_oracle_root=pc_root, android_oracle_root=android_root)
    assert report["complete"] is True and report["passed"] is True
    assert report["sample_ids_identical"] is True and report["sample_ids"] == [f"S{i:02d}" for i in range(10)]
    assert set(report["wer"]) == {"WER(L3-PC -> PC model/decoder)", "WER(L3-PC -> Android model/decoder)",
                                   "WER(L3-Android -> Android model/decoder)", "WER(endpoint -> Android model/decoder)"}
    assert all("gap_class" in sample for sample in report["samples"])
    assert not list((android_root / run).glob(".*"))
