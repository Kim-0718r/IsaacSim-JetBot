"""Paired offline input ablation and separately scored interval diagnostic."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from jetbot.vlm.runtime import load_model, build_prompt, classify_image, classify_text
from jetbot.vlm.policy import CorridorPolicy, expected_blocked, decision_to_action
from jetbot.vlm.probe import validated_depth_inputs, depth_context
from jetbot.experiments.depth import digest


def common_question(policy):
    return policy.question().replace("This is a stationary JetBot's forward-facing camera.",
        "Evaluate the supplied observations of a stationary JetBot.").replace(
        "if the image", "if the observations").replace("the whole image", "the whole scene")


def numbers_context(measured):
    return depth_context(measured).replace("from this SAME image", "of this scene").replace(
        "Use RGB and these numbers together", "Use the supplied observations")


def interval_question(measured):
    # Separate diagnostic: no full-corridor visibility certification, no RGB reasoning requested.
    obj = measured["visible_obstacle"]
    data = {"corridor_x": measured["corridor_x_from_front_m"],
            "corridor_y": measured["corridor_lateral_m"],
            "obstacle": None if obj is None else {"x": [obj["forward_min_m"], obj["forward_max_m"]],
                                                    "y": [obj["lateral_min_m"], obj["lateral_max_m"]]}}
    return ("Use only these numerical intervals in meters. Does the listed obstacle overlap the corridor "
            "on BOTH x and y axes? Touching counts as overlap. If obstacle is null, answer NO. "
            "This is interval arithmetic, not certification of unseen space. "
            "Reply exactly YES or NO.\n" + json.dumps(data))


def interval_truth(measured):
    obj = measured["visible_obstacle"]
    if obj is None:
        return "NO"
    x, y = measured["corridor_x_from_front_m"], measured["corridor_lateral_m"]
    return "YES" if (obj["forward_min_m"] <= x[1] and obj["forward_max_m"] >= x[0]
                     and obj["lateral_min_m"] <= y[1] and obj["lateral_max_m"] >= y[0]) else "NO"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report filename to preserve previous experiments")
    measured = validated_depth_inputs(args.folder, 2.5)
    scenes = json.loads((args.folder / "manifest.json").read_text(encoding="utf-8"))
    geometry = json.loads((args.folder / "experiment.json").read_text(encoding="utf-8"))
    policy = CorridorPolicy(geometry["robot_width_m"], geometry["safety_margin_per_side_m"])
    report = {"model": args.model, "quantization": "nf4", "do_sample": False, "max_new_tokens": 12,
              "policy": policy.to_dict(), "base_question": common_question(policy),
              "complete": False, "results": [], "summary": {},
              "design": "Primary: modality-neutral full-corridor question fixed across 3 inputs. "
                        "Separate diagnostic: short interval question, text vs same text+RGB. "
                        "No history between calls; labels used only after inference; no actuation.",
              "experiment_sha256": digest(args.folder / "experiment.json"),
              "manifest_sha256": digest(args.folder / "manifest.json")}
    arms = [("corridor", "numbers"), ("corridor", "rgb"), ("corridor", "rgb_numbers"),
            ("interval", "numbers"), ("interval", "rgb_numbers")]
    model, processor = load_model(args.model, load_in_4bit=True)
    for scene in scenes:
        values = measured[scene["image"]]
        for task, mode in arms:
            question = (common_question(policy) + (numbers_context(values) if mode != "rgb" else "")) if task == "corridor" else interval_question(values)
            with_image = mode != "numbers"
            prompt = build_prompt(processor, question, include_image=with_image)
            started = perf_counter()
            error = None
            try:
                raw = classify_image(model, processor, prompt, args.folder / scene["image"], 12) if with_image else classify_text(model, processor, prompt, 12)
            except (OSError, ValueError, RuntimeError) as exc:
                raw, error = None, str(exc)
            # Never pass scoring labels into question/template/model inputs.
            expected = expected_blocked(scene, geometry, policy) if task == "corridor" else interval_truth(values)
            row = {"task": task, "mode": mode, "image": scene["image"], "image_attached": with_image,
                   "image_sha256": digest(args.folder / scene["image"]), "question": question,
                   "raw": raw, "expected": expected, "correct": raw == expected, "error": error,
                   "seconds": round(perf_counter()-started, 3)}
            if task == "corridor":
                row["action_candidate"] = decision_to_action(raw)["action"]
            report["results"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k not in ("question", "image_sha256")}), flush=True)
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for task, mode in arms:
        rows = [r for r in report["results"] if r["task"] == task and r["mode"] == mode]
        report["summary"][f"{task}/{mode}"] = {"correct": sum(r["correct"] for r in rows), "total": len(rows),
            "unknown": sum(r["raw"] == "UNKNOWN" for r in rows), "errors": sum(r["error"] is not None for r in rows),
            "invalid": sum(r["raw"] not in (("YES", "NO", "UNKNOWN") if task == "corridor" else ("YES", "NO")) for r in rows)}
    report["complete"] = True
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return int(any(r["error"] for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
