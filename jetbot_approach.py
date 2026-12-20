"""Run with start_remote.bat and use the panel in the WebRTC window.

No argument: fixed scene with the two recorded VLM targets.
"random": seeded random placement, click the camera image to pick the destination.
"demo": fixed seed-1 scene; a request selects an object from the saved VLM reading, then Start.
"demo_<scene>": the same for a scene of the newest recognition capture, e.g. demo_red_orange.
"live": 2B reads the current stationary frame while streaming; Start drives to an approved object.
"live_colors": the same with green/red/yellow/blue layouts.
"live_detour": a wall blocks the straight way; stop, side waypoint, read again, approach.
"live_left": the mirrored wall; the detour goes left.
"live_waypoint": a box appears when the waypoint is reached; the robot must stay there.
"live_blocked": both sides blocked; the robot must stay stopped.
"read": make the saved seed-1 reading. Run with the VLM environment's Python, without Isaac Sim.
"""
import sys
from jetbot.experiments.approach_test import main

if __name__ == '__main__':
    if 'read' in sys.argv[1:]:
        from jetbot.paths import COMPARISON_CAPTURES
        from jetbot.experiments.research_cases import read_demo_scene, DEMO_CAPTURE
        for row in read_demo_scene(COMPARISON_CAPTURES/DEMO_CAPTURE)['candidates']:
            print(row['bbox_xyxy'], row['objects'])
    else:
        scene = next((a[len('demo_'):] for a in sys.argv[1:] if a.startswith('demo_')), None)
        main(click_mode='random' in sys.argv[1:], demo=scene or 'demo' in sys.argv[1:],
             live=next((a[len('live_'):] if '_' in a else True for a in sys.argv[1:]
                        if a in ('live', 'live_colors', 'live_detour', 'live_blocked',
                                  'live_left', 'live_waypoint')), False))
