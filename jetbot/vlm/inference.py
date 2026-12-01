"""Run offline image-to-action inference or image descriptions."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from jetbot.vlm.prompts import MODEL_ID, ACTIONS, PROMPT, DESCRIPTION_PROMPT
from jetbot.vlm.runtime import load_model, build_prompt, classify_image
from jetbot.vlm.policy import CorridorPolicy, decision_to_action


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face ID or local model snapshot")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use CUDA NF4 quantization")
    parser.add_argument("--report", type=Path, help="Save raw responses and timings as JSON")
    parser.add_argument("--describe", action="store_true", help="Describe visible geometry instead of choosing an action")
    parser.add_argument("--unified", action="store_true", help="Derive action only from one fixed-corridor decision; offline only")
    parser.add_argument("--lookahead-m", type=float, default=2.5)
    parser.add_argument("--robot-width-m", type=float, default=CorridorPolicy().robot_width_m)
    parser.add_argument("--margin-m", type=float, default=0.05, help="Clearance per side for unified mode")
    args = parser.parse_args()

    if args.load_in_4bit and args.device != "cuda":
        parser.error("--load-in-4bit requires --device cuda")
    if args.unified and args.describe:
        parser.error("--unified and --describe cannot be combined")
    policy = CorridorPolicy(args.robot_width_m, args.margin_m, args.lookahead_m) if args.unified else None
    model, processor = load_model(args.model, args.device, args.load_in_4bit)
    question = DESCRIPTION_PROMPT if args.describe else PROMPT
    if policy:
        question = policy.question()
    prompt = build_prompt(processor, question)

    had_error = False
    results = []
    for path in args.images:
        started = perf_counter()
        try:
            raw = classify_image(model, processor, prompt, path, 256 if args.describe else 12)
            valid = raw in ACTIONS
            result = {"raw": raw, "action": raw if valid else "STOP", "valid": valid}
            if args.describe:
                result = {"raw": raw, "mode": "description"}
            elif policy:
                result = {**decision_to_action(raw), "mode": "unified_corridor", "policy": policy.to_dict()}
        except (OSError, ValueError, RuntimeError) as error:
            had_error = True
            result = {"raw": None, "action": "STOP", "valid": False, "error": str(error)}
            if args.describe:
                result = {"raw": None, "mode": "description", "error": str(error)}
            elif policy:
                result = {**decision_to_action(None), "mode": "unified_corridor", "policy": policy.to_dict(), "error": str(error)}
        record = {
            "model": args.model,
            "quantization": "nf4" if args.load_in_4bit else "none",
            "image": str(path.resolve()),
            "prompt": question,
            **result,
            "seconds": round(perf_counter() - started, 3),
        }
        results.append(record)
        print(json.dumps(record), flush=True)
    if args.report:
        args.report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return int(had_error)


if __name__ == "__main__":
    raise SystemExit(main())
