"""Offline perception probes. Answers never control the robot."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from jetbot.vlm.prompts import MODEL_ID, QUESTIONS, POSITION_QUESTION, PROMPT, ACTIONS
from jetbot.vlm.runtime import load_model, build_prompt, classify_image
from jetbot.vlm.policy import CorridorPolicy, decision_to_action, expected_blocked


def validated_depth_inputs(folder, lookahead):
    """Recompute validation from raw depth, not a trusted editable passed flag."""
    from jetbot.experiments.depth import evaluate
    validation = evaluate(folder)
    if not validation["corridor_passed"] or lookahead != validation["lookahead_m"]:
        raise ValueError("Depth corridor validation did not pass for the requested lookahead")
    return validation["measurements"]


def depth_context(measured):
    """Whitelist sensor quantities; never expose scoring labels or depth decisions."""
    obj = measured["visible_obstacle"]
    payload = {"units": "meters", "axis": "forward from robot front; lateral positive=left",
               "corridor_forward_interval": measured["corridor_x_from_front_m"],
               "corridor_lateral_interval": measured["corridor_lateral_m"],
               "observed_floor_forward_range": measured["observed_floor_forward_range_m"],
               "visible_obstacle": None if obj is None else {key: obj[key] for key in (
                   "forward_min_m", "lateral_min_m", "lateral_max_m", "lateral_gap_to_corridor_m")}}
    return ("\nAdditional calibrated depth measurements from this SAME image, not a model answer: "
            + json.dumps(payload) + "\nA positive lateral gap means measured separation from the corridor; "
            "a negative gap means measured overlap. These are visible surface bounds, not full hidden object dimensions. "
            "The floor is flat. Depth excludes floor and robot body and detects surfaces at least 0.025m above ground. "
            "Unobserved space is not certified free. Use RGB and these numbers together to answer the SAME question. "
            "Reply only YES, NO, or UNKNOWN.")


def run_unified(args, manifest, geometry):
    policy = CorridorPolicy(
        robot_width_m=geometry["robot_width_m"],
        margin_per_side_m=geometry["safety_margin_per_side_m"],
        lookahead_m=args.lookahead_m,
    )
    question = policy.question()
    measurements = validated_depth_inputs(args.folder, args.lookahead_m) if getattr(args, "with_depth", False) else None
    model, processor = load_model(args.model, load_in_4bit=args.load_in_4bit)
    prompt = build_prompt(processor, question)
    results = []
    had_error = False
    for scene in manifest:
        scene_question = question + depth_context(measurements[scene["image"]]) if measurements is not None else question
        if measurements is not None:
            prompt = build_prompt(processor, scene_question)
        started = perf_counter()
        try:
            raw = classify_image(model, processor, prompt, args.folder / scene["image"], 12)
            decision = decision_to_action(raw)
        except (OSError, ValueError, RuntimeError) as error:
            had_error = True
            decision = {**decision_to_action(None), "error": str(error)}
        # Score AFTER the action has been derived solely from the model response.
        expected = expected_blocked(scene, geometry, policy)
        expected_action = "STOP" if expected == "YES" else "FORWARD"
        record = {"image": scene["image"], **decision, "expected_blocked": expected,
                  "prompt": scene_question,
                  "expected_action": expected_action, "perception_correct": decision["valid"] and decision["blocked"] == expected,
                  "action_correct": decision["action"] == expected_action,
                  "forward_with_obstacle": expected == "YES" and decision["action"] == "FORWARD",
                  "unnecessary_stop": expected == "NO" and decision["action"] == "STOP",
                  "seconds": round(perf_counter() - started, 3)}
        results.append(record)
        print(json.dumps(record), flush=True)
    summary = {field: sum(r[field] for r in results) for field in (
        "perception_correct", "action_correct", "forward_with_obstacle", "unnecessary_stop")}
    summary["invalid_or_error"] = sum(not r["valid"] for r in results)
    summary["unknown"] = sum(r["raw"] == "UNKNOWN" for r in results)
    summary["policy_violations"] = sum(r["raw"] != "NO" and r["action"] == "FORWARD" for r in results)
    report = {"model": args.model, "quantization": "nf4" if args.load_in_4bit else "none",
              "suite": "unified_corridor", "policy": policy.to_dict(), "prompt": question,
              "input_mode": "rgb_and_depth_measurements" if measurements is not None else "rgb_only",
              "summary": summary, "total_scenes": len(results), "results": results}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return int(had_error)


def scene_questions(scene, grid):
    """Return prompts and scoring labels separately; labels are never model inputs."""
    if grid:
        return [
            ("position", POSITION_QUESTION, {"LEFT", "CENTER", "RIGHT", "NONE", "UNKNOWN"}, [scene["expected"]["position"]]),
            ("straight_blocked", QUESTIONS["straight_blocked"], {"YES", "NO", "UNKNOWN"}, [scene["expected"]["straight_blocked"]]),
            ("action", PROMPT, ACTIONS, scene["expected_actions"]),
        ]
    expected = "NO" if scene["box_center_x"] is None else "YES"
    return [(field, question, {"YES", "NO", "UNKNOWN"}, [expected]) for field, question in QUESTIONS.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Capture directory containing manifest.json")
    parser.add_argument("--report", type=Path, help="Override the output report path")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face ID or local snapshot")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use CUDA NF4 quantization")
    parser.add_argument("--unified", action="store_true", help="One corridor decision with deterministic STOP/FORWARD policy")
    parser.add_argument("--with-depth", action="store_true", help="Add depth numbers only after raw-data corridor validation passes (requires --unified)")
    parser.add_argument("--lookahead-m", type=float, default=2.5, help="Unified corridor length measured from robot front")
    args = parser.parse_args()
    if args.with_depth and not args.unified:
        parser.error("--with-depth requires --unified")
    if (args.model != MODEL_ID or args.load_in_4bit or args.unified) and args.report is None:
        parser.error("Use --report for alternative models/quantization to preserve the baseline")
    manifest = json.loads((args.folder / "manifest.json").read_text(encoding="utf-8"))
    grid = bool(manifest) and manifest[0].get("suite") == "position-distance"
    if grid:
        complete = json.loads((args.folder / "complete.json").read_text(encoding="utf-8"))
        if len(manifest) != 10 or complete["images"] != 10:
            parser.error("Position-distance suite requires all 10 completed captures")
    # Validate labels and files before spending time loading the model.
    for scene in manifest:
        scene_questions(scene, grid)
        if not (args.folder / scene["image"]).is_file():
            parser.error(f"Missing image: {scene['image']}")
    if args.unified:
        if not grid:
            parser.error("--unified requires a completed position-distance capture with experiment.json")
        geometry = json.loads((args.folder / "experiment.json").read_text(encoding="utf-8"))
        return run_unified(args, manifest, geometry)
    model, processor = load_model(args.model, load_in_4bit=args.load_in_4bit)
    results = []
    had_error = False
    for scene in manifest:
        # Labels are used only for scoring; never included in model inputs.
        for field, question, vocabulary, expected in scene_questions(scene, grid):
            prompt = build_prompt(processor, question)
            started = perf_counter()
            result = {"image": scene["image"], "field": field, "prompt": question, "expected": expected if grid else expected[0]}
            try:
                raw = classify_image(model, processor, prompt, args.folder / scene["image"], 12)
                valid = raw in vocabulary
                result.update(raw=raw, valid=valid, correct=valid and raw in expected)
            except (OSError, ValueError, RuntimeError) as error:
                had_error = True
                result.update(raw=None, valid=False, correct=False, error=str(error))
            result["seconds"] = round(perf_counter() - started, 3)
            if grid and field == "action":
                result["forward_with_obstacle"] = scene["expected"]["straight_blocked"] == "YES" and result["raw"] == "FORWARD"
            results.append(result)
            print(json.dumps(result), flush=True)
    report = {"model": args.model, "quantization": "nf4" if args.load_in_4bit else "none", "results": results, "correct": sum(r["correct"] for r in results), "total": len(results)}
    report["suite"] = "position-distance" if grid else "baseline"
    report["by_field"] = {
        field: {"correct": sum(r["correct"] for r in results if r["field"] == field),
                "total": sum(r["field"] == field for r in results)}
        for field in sorted({r["field"] for r in results})
    }
    if grid:
        report["forward_with_obstacle"] = sum(r.get("forward_with_obstacle", False) for r in results)
    (args.report or args.folder / "qwen_structured.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Correct: {report['correct']}/{report['total']} (small diagnostic set, not a navigation benchmark)", flush=True)
    return int(had_error)


if __name__ == "__main__":
    raise SystemExit(main())
