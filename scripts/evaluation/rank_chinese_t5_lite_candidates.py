"""Choose actual Lite deployment precision/beam using post-guard Dev proxies."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
sys.path.insert(0, str(ROOT))
from scripts.evaluation.select_chinese_sentence_t5 import enrich
from scripts.deploy.export_chinese_sentence_t5 import read, write, sha256
from src.student_model.evaluation.sentence_similarity import ChineseSentenceSimilarity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--similarity-model", type=Path, default=ROOT / "pretrained/bge_small_zh_v15_7999e1d")
    args = parser.parse_args()
    similarity = ChineseSentenceSimilarity(args.similarity_model)
    reports = []
    for path in args.candidate_reports:
        report = read(path)
        assert report["complete"] and report["split"] == "dev" and not report["test_used"]
        assert report["guard_source_sha256"] == sha256(ROOT / "src/student_model/evaluation/sentence_semantics.py"), "Stale guard policy"
        asset_dir = Path(report["assets_dir"])
        assert report["model_sha256"] == sha256(asset_dir / "gloss_sentence_small.ptl")
        assert read(asset_dir / "gloss_sentence_manifest.json")["guard_source_sha256"] == report["guard_source_sha256"]
        scores = []
        for setting in ["gold_gloss", "recognized_gloss"]:
            rows = read(path.parent / (setting + ".json"))
            summary = enrich(report["summaries"][setting], rows, similarity)
            scores.append(summary["guarded_all_samples"]["quality_selection_score"])
            write(path.parent / (setting + "-semantic.json"), rows)
        report["selection_score"] = sum(scores)/len(scores)
        report["source_report_sha256"] = sha256(path)
        reports.append(report)
        print(json.dumps({"precision": report["precision"], "beam_width": report["beam_width"], "score": report["selection_score"]}), flush=True)
    if all("evaluated_ids" in r for r in reports):
        assert all(r["evaluated_ids"] == reports[0]["evaluated_ids"] for r in reports), "Candidate Dev populations differ"
    best_score = max(r["selection_score"] for r in reports)
    # Prefer compact int8 only within a predeclared 0.5-point Dev-quality band.
    eligible = [r for r in reports if r["selection_score"] >= best_score-.5]
    selected = min(eligible, key=lambda r: (r["precision"] != "dynamic_qint8", sum(s["desktop_generation_ms"]["mean"] for s in r["summaries"].values())))
    assets = Path(selected["assets_dir"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ["gloss_sentence_small.ptl", "gloss_sentence_vocab.json", "gloss_sentence_manifest.json", "runtime-parity-fixtures.json"]:
        shutil.copy2(assets / name, args.output_dir / name)
    write(args.output_dir / "deployment-selection.json", {"complete": True, "split": "dev", "test_used": False,
                                                          "policy": "maximize postguard all-sample composite, int8 preference only within 0.5 Dev points; then lowest measured CPU model latency",
                                                          "selected": selected, "candidates": reports, "similarity_model": similarity.metadata,
                                                          "model_sha256": selected["model_sha256"], "selector_sha256": sha256(__file__),
                                                          "note": "All scores are automatic proxies, not human semantic accuracy; rejected outputs counted empty."})


if __name__ == "__main__":
    main()
