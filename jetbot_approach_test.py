"""Automatic physics trials that exit when done.

No argument: two-target regression. "stops": injected stop/restart checks.
"random": object, floor and refused selections on fixed random-placement seeds.
"scenes": capture stationary evaluation frames (no driving).
"new_scenes": capture the recognition scenes (new colours, shapes, obstacle; no driving).
"recognize": read and judge the newest recognition capture. VLM Python, without Isaac Sim.
Add "2b" to "recognize" or "evaluate" to compare the small model; the default stays 7B.
"holdout_scenes" captures unused colours and wordings; "recognize holdout" judges them.
"gpu_share": 2B reads live frames while Isaac Sim runs without streaming; the robot stays stopped.
"gpu_worker <folder>" is the VLM process that "gpu_share" starts itself.
"evaluate [capture_folder_name] [attributes]": score that capture (default: newest) with the
VLM and the detour check; "attributes" runs only the code-decides method. Run this one
with the VLM environment's Python, without Isaac Sim.
"""
import sys
from jetbot.experiments.approach_test import main, STOP_SCENARIOS, RANDOM_SEEDS

if __name__ == '__main__':
    model = 'Qwen/Qwen2-VL-2B-Instruct' if '2b' in sys.argv[1:] else None
    if sys.argv[1:2] == ['gpu_worker']:
        from pathlib import Path
        from jetbot.experiments.research_cases import gpu_worker
        gpu_worker(Path(sys.argv[2]))
    elif 'gpu_share' in sys.argv[1:]:
        main(gpu_share=True)
    elif 'holdout_scenes' in sys.argv[1:]:
        from jetbot.experiments.research_cases import holdout_scenes
        main(capture_scenes=holdout_scenes())
    elif 'evaluate' in sys.argv[1:]:
        from jetbot.paths import COMPARISON_CAPTURES
        from jetbot.experiments.research_cases import evaluate_captures
        named = [a for a in sys.argv[1:] if a.endswith('_eval_scenes')]
        folder = COMPARISON_CAPTURES/named[0] if named else max(COMPARISON_CAPTURES.glob('*_eval_scenes'))
        only = {'methods':('attributes',)} if 'attributes' in sys.argv[1:] else {}
        evaluate_captures(folder, model_id=model, **only)
    elif 'recognize' in sys.argv[1:]:
        from jetbot.paths import COMPARISON_CAPTURES
        from jetbot.experiments.research_cases import evaluate_recognition
        kind = '*_holdout_scenes' if 'holdout' in sys.argv[1:] else '*_recognition_scenes'
        evaluate_recognition(max(COMPARISON_CAPTURES.glob(kind)), model_id=model)
    elif 'new_scenes' in sys.argv[1:]:
        from jetbot.experiments.research_cases import recognition_scenes
        main(capture_scenes=recognition_scenes())
    elif 'scenes' in sys.argv[1:]:
        from jetbot.experiments.research_cases import evaluation_scenes
        main(capture_scenes=evaluation_scenes())
    elif 'stops' in sys.argv[1:]:
        main(scenarios=tuple(STOP_SCENARIOS))
    elif 'random' in sys.argv[1:]:
        main(seeds=RANDOM_SEEDS)
    else:
        main(auto_targets=('box', 'cylinder'))
