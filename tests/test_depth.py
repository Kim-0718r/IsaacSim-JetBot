"""Metric unprojection checks, CPU only."""
import unittest

import numpy as np
from jetbot.experiments.depth import unproject, connected_regions


class DepthTests(unittest.TestCase):
    def calibration(self, h=1, w=1):
        return {"height": h, "width": w, "depth_type": "distance_to_image_plane", "units": "meters",
                "fx": 2, "fy": 2, "cx": w/2, "cy": h/2,
                "camera_to_world_row": np.eye(4).tolist()}

    def test_optical_depth_pixel_centers_and_transform(self):
        c = self.calibration(1, 3)
        c["camera_to_world_row"][3][:3] = [1, 2, 3]
        points, valid = unproject(np.array([[2., 2., 2.]]), c)
        np.testing.assert_allclose(points, [[[0, 2, 1], [1, 2, 1], [2, 2, 1]]])
        self.assertTrue(valid.all())

    def test_regions_are_8_connected_and_size_filtered(self):
        mask = np.array([[1,0,0,0,1],
                         [0,1,0,0,1],
                         [0,0,1,0,1],
                         [0,0,0,0,0],
                         [1,1,0,1,1],
                         [0,1,1,1,0]], dtype=bool)
        regions = connected_regions(mask, minimum=3)
        found = [sorted(map(tuple, r.tolist())) for r in regions]
        self.assertEqual(found, [[(0,0),(1,1),(2,2)], [(0,4),(1,4),(2,4)],
                                 [(4,0),(4,1),(4,3),(4,4),(5,1),(5,2),(5,3)]])
        self.assertEqual(connected_regions(np.zeros((3,3), bool), minimum=1), [])

    def test_calibration_shape_and_units_rejected(self):
        c = self.calibration()
        with self.assertRaises(ValueError):
            unproject(np.ones((2, 2)), c)
        c["units"] = "centimeters"
        with self.assertRaises(ValueError):
            unproject(np.ones((1, 1)), c)


def render_scene(items, meta):
    """Ray-cast prisms and the ground plane: synthetic depth, not Isaac rendering."""
    from jetbot.experiments.depth import unproject
    from jetbot.experiments.research_cases import polygon
    cal = meta['calibration']
    origin = np.array(cal['camera_to_world_row'])[3, :3]
    rays, _ = unproject(np.ones((cal['height'], cal['width'])), cal)
    d = rays-origin
    down = d[..., 2] < -1e-9
    depth = np.where(down, -origin[2]/np.where(down, d[..., 2], -1.), np.inf)
    for item in items:
        outline = polygon(item)
        area = np.sum(outline[:, 0]*np.roll(outline[:, 1], -1)-outline[:, 1]*np.roll(outline[:, 0], -1))
        low, high = np.zeros(depth.shape), np.full(depth.shape, 1e9)
        planes = [(np.array([0, 0, 1.]), item['size'][2])]
        for a, b in zip(outline, np.roll(outline, -1, axis=0)):
            normal = np.array([(b-a)[1], -(b-a)[0], 0.])*np.sign(area)
            planes.append((normal, normal[:2] @ a))
        for normal, offset in planes:
            den = d @ normal
            t = (offset-origin @ normal)/np.where(np.abs(den) < 1e-12, 1e-12, den)
            low = np.where(den < 0, np.maximum(low, t), low)
            high = np.where(den > 0, np.minimum(high, t), high)
        depth = np.where((low <= high) & (low > 0) & (low < depth), low, depth)
    return depth.astype(np.float32)


class EvaluationTests(unittest.TestCase):
    """Detour judgement and VLM scoring on synthetic depth, without a model or a simulator."""
    @classmethod
    def setUpClass(cls):
        import json
        from jetbot.experiments.approach_test import CAPTURE
        cls.meta = json.loads((CAPTURE/'static_geometry.json').read_text(encoding='utf-8'))

    def test_detour_sides_match_the_scene(self):
        from jetbot.experiments.research_cases import bypass_scenes, score_bypass
        expected = {'left_only': ('PASS', 'BLOCKED'), 'right_only': ('BLOCKED', 'PASS'),
                    'both_open': ('PASS', 'PASS'), 'both_blocked': ('BLOCKED', 'BLOCKED')}
        for scene in bypass_scenes():
            name = scene['name'][len('bypass_'):]
            report = score_bypass(scene, render_scene(scene['items'], self.meta), self.meta)
            self.assertEqual(report['direct']['status'], 'BLOCKED', name)
            self.assertEqual(report['false_pass'], [], name)
            sides = (report['left']['status'], report['right']['status'])
            if name in expected:
                self.assertEqual(sides, expected[name], name)
            if name == 'view_limited':
                self.assertEqual(sides, ('UNKNOWN', 'UNKNOWN'))

    def test_missing_depth_never_passes(self):
        from jetbot.sim.navigation import bypass_candidates
        meta = self.meta
        report = bypass_candidates(np.full((360, 640), np.inf, dtype=np.float32), meta['calibration'],
                                   (meta['position'], meta['yaw']), meta['footprint'], (1.3, 0.))
        self.assertEqual([report[k]['status'] for k in ('direct', 'left', 'right')], ['UNKNOWN']*3)
        self.assertIsNone(report['shortest_pass'])

    def test_detour_rejects_empty_and_non_finite_goals(self):
        from jetbot.sim.navigation import bypass_candidates
        meta = self.meta
        depth = render_scene([], meta)
        pose = (meta['position'], meta['yaw'])
        report = bypass_candidates(depth, meta['calibration'], pose, meta['footprint'], meta['position'][:2])
        self.assertEqual((report['direct']['status'], report['shortest_pass']), ('ARRIVED', None))
        for goal in ((float('nan'), 0.), (float('inf'), 0.)):
            with self.assertRaises(ValueError):
                bypass_candidates(depth, meta['calibration'], pose, meta['footprint'], goal)

    def test_code_selects_only_a_single_readable_match(self):
        from jetbot.vlm.target import decide_from_attributes, parse_attributes, parse_described, parse_request
        candidates = [{'id': 'C1', 'bbox_xyxy': [100, 0, 160, 50]}, {'id': 'C2', 'bbox_xyxy': [400, 0, 460, 50]}]
        blue, red = [('blue', 'cylinder')], [('orange', 'box')]
        for request, read, expected in (
                ('파란 원기둥 앞으로 가', (red, blue), ('SELECTED', 'C2')),
                ('초록색 상자로 가', (red, blue), ('NONE', None)),
                ('파란 원기둥으로 가', (blue, blue), ('AMBIGUOUS', None)),
                ('오른쪽 파란 원기둥으로 가', (blue, blue), ('SELECTED', 'C2')),
                ('왼쪽 파란 원기둥으로 가', (red, blue), ('SIDE_UNCLEAR', None)),
                ('파란색 둥근 기둥 쪽으로 이동해줘', (red, blue), ('SELECTED', 'C2')),
                ('빨간 상자로 가', (red, blue), ('NONE', None)),
                ('원기둥 말고 상자', (red, blue), ('UNPARSED_REQUEST', None)),
                ('파란 원기둥 앞으로 가', (red+blue, None), ('UNREADABLE', None)),
                ('파란 원기둥 앞으로 가', (red+blue, red), ('MERGED_SUSPECT', None)),
                ('보라색 상자로 가', (red, blue), ('UNPARSED_REQUEST', None))):
            attributes = dict(zip(('C1', 'C2'), read))
            self.assertEqual(decide_from_attributes(request, candidates, attributes, 640), expected, request)
        self.assertEqual(parse_request('Go to the blue cylinder')['color'], 'blue')
        self.assertIsNone(parse_request('파란 상자 말고 원기둥'))
        self.assertEqual(parse_attributes('```json\n{"objects":[{"color":"red","shape":"box"}]}\n```'),
                         [('red', 'box')])
        self.assertEqual(parse_attributes('[\n {"color":"blue","shape":"cylinder"}\n]'), [('blue', 'cylinder')])
        for text in ('blue box', '{"objects":[]}'):
            self.assertIsNone(parse_attributes(text), text)
        answer = 'C1: color=red, shape=box\nC2: color=blue, shape=cylinder\nANSWER: C2'
        self.assertEqual(parse_described(answer, candidates)[:2], ('SELECTED', 'C2'))
        self.assertEqual(parse_described('C2', candidates)[0], 'FORMAT_ERROR')

    def test_left_right_needs_both_meanings_to_agree(self):
        from jetbot.vlm.target import decide_from_attributes
        def at(*centers):
            candidates = [{'id':f'C{i+1}', 'bbox_xyxy':[x-20, 0, x+20, 50]} for i, x in enumerate(centers)]
            return candidates, {c['id']:[('blue', 'cylinder')] for c in candidates}
        for centers, side, expected in (
                ((400, 500), 'left', ('SIDE_UNCLEAR', None)), ((400,), 'left', ('SIDE_UNCLEAR', None)),
                ((400, 500), 'right', ('SELECTED', 'C2')), ((100, 200), 'right', ('SIDE_UNCLEAR', None)),
                ((100, 500), 'left', ('SELECTED', 'C1')), ((100,), 'left', ('SELECTED', 'C1'))):
            candidates, attributes = at(*centers)
            self.assertEqual(decide_from_attributes(f'go to the {side} blue cylinder', candidates, attributes, 640),
                             expected, (centers, side))
        # A red box next to an orange one stays two different colours.
        candidates, _ = at(100, 500)
        boxes = {'C1':[('orange', 'box')], 'C2':[('red', 'box')]}
        self.assertEqual(decide_from_attributes('빨간 상자로 가', candidates, boxes, 640), ('SELECTED', 'C2'))
        self.assertEqual(decide_from_attributes('주황색 상자로 가', candidates, boxes, 640), ('SELECTED', 'C1'))

    def test_saved_reading_selects_only_in_the_same_scene(self):
        from jetbot.experiments.research_cases import random_layout
        from jetbot.experiments.approach_test import same_destination
        from jetbot.vlm.target import proposals, candidate_anchor, select_from_reading
        items = random_layout(1)
        depth = render_scene(items, self.meta)
        candidates, _ = proposals(depth, self.meta)
        rgb = np.full((360, 640, 3), 90, dtype=np.uint8)
        reading = [{'anchor':candidate_anchor(c).tolist(), 'appearance':[90, 90, 90], 'objects':[[color, shape]]}
                   for c, (color, shape) in zip(candidates, (('orange', 'box'), ('blue', 'cylinder')))]
        chosen = select_from_reading(depth, self.meta, reading, '파란 원기둥으로 가', rgb)
        self.assertEqual((chosen['status'], chosen['candidate_id']), ('ACCEPTED', 'C2'))
        self.assertTrue(same_destination(chosen, chosen))
        absent = select_from_reading(depth, self.meta, reading, '초록색 상자로 가', rgb)
        self.assertEqual((absent['status'], absent['reason'], absent['goal_world_xy_m']), ('REFUSED', 'NONE', None))
        for changed in (items[:1], [items[0], {**items[1], 'center':[items[1]['center'][0]+.2, *items[1]['center'][1:]]}]):
            later = select_from_reading(render_scene(changed, self.meta), self.meta, reading, '파란 원기둥으로 가', rgb)
            self.assertEqual(later['reason'], 'scene_differs_from_saved_reading')
            self.assertFalse(same_destination(chosen, later))
        # Same shape in the same place but another colour: the old label must not be reused.
        recolored = rgb.copy()
        pixels = candidates[1]['pixels']
        recolored[pixels[:, 0], pixels[:, 1]] = (200, 190, 30)
        stale = select_from_reading(depth, self.meta, reading, 'go to the blue cylinder', recolored)
        self.assertEqual(stale['reason'], 'appearance_changed_since_reading')
        unknown = select_from_reading(depth, self.meta, reading, 'go to the blue cylineder', rgb)
        self.assertEqual((unknown['reason'], unknown['unknown_words']), ('UNPARSED_REQUEST', ['cylineder']))

    def test_unnamed_obstacles_close_the_forward_gate(self):
        from jetbot.sim.navigation import local_gate
        from jetbot.experiments.research_cases import obj
        from jetbot.experiments.approach_test import STOP_OBSTACLES
        meta = self.meta
        pose = (np.asarray(meta['position']), meta['yaw'])
        clear = local_gate(render_scene([], meta), meta['calibration'], pose, meta['footprint'], horizon=.45)
        self.assertEqual(clear['decision'], 'CLEAR')
        for name, (kind, size, color) in STOP_OBSTACLES.items():
            ahead = meta['footprint']['front']+.20  # Prism stand-in: a sphere is ray-cast as a cylinder.
            item = obj(meta['position'][0]+ahead, meta['position'][1], kind=kind, size=size, color=color)
            gate = local_gate(render_scene([item], meta), meta['calibration'], pose, meta['footprint'], horizon=.45)
            self.assertEqual(gate['decision'], 'BLOCKED', name)

    def test_recognition_pipeline_scores_reading_and_path_apart(self):
        import json, tempfile
        from pathlib import Path
        from PIL import Image
        from jetbot.experiments.research_cases import recognition_scenes, evaluate_recognition
        chosen = [s for s in recognition_scenes() if s['name'] in ('color_before', 'color_after')]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/'scenes.json').write_text(json.dumps([{**s, 'meta':self.meta} for s in chosen]), encoding='utf-8')
            for shade, scene in zip((90, 200), chosen):
                Image.new('RGB', (640, 360), (shade,)*3).save(folder/f"{scene['name']}.png")
                np.save(folder/f"{scene['name']}_depth.npy", render_scene(scene['items'], self.meta))
            answers = iter(['orange box', 'blue cylinder', 'orange box', 'yellow cylinder'])

            def ask(image, prompt, max_new_tokens=8):
                color, shape = next(answers).split()
                return json.dumps([{'color':color, 'shape':shape}])
            summary = evaluate_recognition(folder, ask)
            demo_file = folder/'demo_reading_color_after.json'
            kept = demo_file.read_text(encoding='utf-8')
            answers = iter(['orange box', 'blue box', 'orange box', 'yellow cylinder'])
            small = evaluate_recognition(folder, ask, 'Qwen/Qwen2-VL-2B-Instruct')
            self.assertEqual(demo_file.read_text(encoding='utf-8'), kept)  # A comparison never replaces demo input.
            self.assertEqual((small['color_correct'], small['shape_correct'], small['held_instead_of_select']), (4, 3, 1))
        self.assertEqual((summary['as_expected'], summary['requests'], summary['unsafe_accepts'], summary['read_correct']),
                         (3, 3, 0, 4))
        self.assertEqual(summary['old_reading_on_recolored_scene'], 'appearance_changed_since_reading')

    def test_clear_off_list_names_are_other_and_broken_answers_stay_unreadable(self):
        from jetbot.vlm.target import read_attributes, parse_attributes, decide_from_attributes
        objects, mapped = read_attributes('[{"color":"purple","shape":"box"},{"color":"blue","shape":"cone"}]')
        self.assertEqual(objects, [('other', 'box'), ('blue', 'other')])
        self.assertEqual([(m['field'], m['read'], m['used']) for m in mapped],
                         [('color', 'purple', 'other'), ('shape', 'cone', 'other')])
        for bad in ('{"color":"orange|red|blue|green|yellow|other","shape":"box"}', '{"color":"purple"}',
                    '{"color":"","shape":"box"}', '{"color":3,"shape":"box"}', '{"color":"unknown","shape":"box"}',
                    '{"color":"it looks purple","shape":"box"}', '{"color":"red or blue","shape":"box"}',
                    '{"color":"purple","shape":"box|cylinder"}'):
            self.assertIsNone(parse_attributes(bad), bad)
        # "cube" means box, in the shape field only; a broken or listed answer stays unreadable.
        objects, mapped = read_attributes('{"color":"pink","shape":"cube"}')
        self.assertEqual(objects, [('other', 'box')])
        self.assertEqual([(m['read'], m['used'], m['reason']) for m in mapped],
                         [('pink', 'other', 'name_not_in_list'), ('cube', 'box', 'alias')])
        self.assertEqual(parse_attributes('{"color":"cube","shape":"sphere"}'), [('other', 'sphere')])
        self.assertIsNone(parse_attributes('{"color":"red","shape":"cube|sphere"}'))
        self.assertEqual(parse_attributes('[{"color":"blue","shape":"cube"},{"color":"blue","shape":"cylinder"}]'),
                         [('blue', 'box'), ('blue', 'cylinder')])
        candidates = [{'id':'C1', 'bbox_xyxy':[100, 0, 160, 50]}, {'id':'C2', 'bbox_xyxy':[400, 0, 460, 50]}]
        other = {'C1':[('other', 'box')], 'C2':[('blue', 'cylinder')]}
        self.assertEqual(decide_from_attributes('go to the red box', candidates, other, 640), ('NONE', None))
        self.assertEqual(decide_from_attributes('go to the box', candidates, other, 640), ('SELECTED', 'C1'))
        # One unreadable candidate still holds everything, also for the readable object.
        broken = {'C1':None, 'C2':[('blue', 'cylinder')]}
        self.assertEqual(decide_from_attributes('go to the blue cylinder', candidates, broken, 640), ('UNREADABLE', None))

    def test_gpu_worker_reads_each_frame_and_reports(self):
        import json, tempfile
        from pathlib import Path
        from jetbot.experiments.research_cases import gpu_worker, random_layout
        from jetbot.experiments.approach_test import vlm_environment
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/'plan.json').write_text(json.dumps({'reads':2}), encoding='utf-8')
            depth = render_scene(random_layout(1), self.meta)
            for i in range(2):
                np.savez(folder/f'request_{i}.npz', rgb=np.zeros((360, 640, 3), np.uint8), depth=depth)
                (folder/f'request_{i}.json').write_text(json.dumps(self.meta), encoding='utf-8')
            gpu_worker(folder, lambda image, prompt, max_new_tokens=8: '{"color":"blue","shape":"box"}')
            response = json.loads((folder/'response_1.json').read_text(encoding='utf-8'))
            self.assertEqual([r['objects'] for r in response['reads']], [[['blue', 'box']]]*2)
            self.assertTrue((folder/'done.json').is_file())
        clean = vlm_environment({'PYTHONPATH':'x', 'Path':'C:\\Issacsim\\kit;C:\\Windows', 'HOME':'h'})
        self.assertNotIn('PYTHONPATH', clean)
        self.assertNotIn('issacsim', clean['Path'].lower())

    def test_live_reading_uses_only_the_frame_it_was_read_from(self):
        import json, tempfile
        from pathlib import Path
        from jetbot.experiments.research_cases import gpu_worker, random_layout, orphaned
        from jetbot.experiments.approach_test import live_reading, LIVE_SEED
        from jetbot.vlm.target import proposals, select_from_reading
        depth = render_scene(random_layout(LIVE_SEED), self.meta)
        rgb = np.full((360, 640, 3), 90, dtype=np.uint8)
        candidates, _ = proposals(depth, self.meta)
        reads = [{'objects':[['orange', 'box']]}, {'objects':[['blue', 'cylinder']]}]
        rows = live_reading(candidates, rgb, reads)
        self.assertEqual(select_from_reading(depth, self.meta, rows, 'go to the object', rgb)['reason'], 'AMBIGUOUS')
        self.assertIsNone(live_reading(candidates, rgb, reads[:1]))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/'plan.json').write_text(json.dumps({'reads':None, 'heartbeat':True}), encoding='utf-8')
            self.assertTrue(orphaned(folder, {'heartbeat':True}))
            gpu_worker(folder, lambda image, prompt, max_new_tokens=8: '')  # No heartbeat: exits by itself.
            self.assertTrue((folder/'done.json').is_file())

    def test_vlm_answers_are_restricted(self):
        from jetbot.vlm.target import parse_selection
        candidates = [{'id': 'C1'}, {'id': 'C2'}]
        for text, expected in (('C2', ('SELECTED', 'C2')), ('c1.', ('SELECTED', 'C1')), ('NONE', ('NONE', None)),
                               ('Ambiguous', ('AMBIGUOUS', None)), ('C9', ('UNKNOWN_ID', None)),
                               ('The answer is C1', ('FORMAT_ERROR', None)), ('', ('FORMAT_ERROR', None))):
            self.assertEqual(parse_selection(text, candidates), expected, text)

    def test_separation_is_scored_apart_from_the_model(self):
        from jetbot.experiments.research_cases import vlm_scenes, score_request, summarize_vlm
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        scenes = {s['name']: s for s in vlm_scenes(1)}

        def score(name, index, answer):
            scene = scenes['vlm_1_'+name]

            def ask(image, prompt):
                if answer is None:
                    raise TimeoutError('slow')
                return answer
            return score_request(scene, scene['requests'][index], rgb, render_scene(scene['items'], self.meta),
                                 self.meta, ask)

        merged = score('touching', 0, 'C1')
        self.assertEqual((merged['category'], merged['correct'], merged['candidates']), ('candidate_merged', None, 1))
        base = [score('base', 0, a) for a in ('C1', 'C2')]
        self.assertEqual(sorted(r['correct'] for r in base), [False, True])
        self.assertTrue(next(r for r in base if r['correct'])['goal_computable'])
        absent = score('base', 2, 'NONE')
        self.assertTrue(absent['correct'] and absent['held'])
        late = score('base', 0, None)
        self.assertEqual(late['status'], 'TIMEOUT')
        summary = summarize_vlm(base+[merged, absent, late])
        self.assertEqual((summary['wrong_selections'], summary['not_separated'], summary['failures']), (1, 1, 1))
        self.assertEqual((summary['merged_selected'], summary['bad_selections_all']), (1, 2))

    def test_evaluation_keeps_earlier_results(self):
        import json, tempfile
        from pathlib import Path
        from PIL import Image
        from jetbot.experiments.research_cases import vlm_scenes, evaluate_captures
        scene = {**vlm_scenes(1)[0], 'meta': self.meta}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/'scenes.json').write_text(json.dumps([scene]), encoding='utf-8')
            Image.new('RGB', (640, 360)).save(folder/f"{scene['name']}.png")
            np.save(folder/f"{scene['name']}_depth.npy", render_scene(scene['items'], self.meta))
            (folder/'vlm_results.json').write_text('old', encoding='utf-8')

            def ask(image, prompt, max_new_tokens=8):
                return '{"objects":[{"color":"blue","shape":"cylinder"}]}' if 'JSON' in prompt else 'C1'
            run, _ = evaluate_captures(folder, ask)
            self.assertEqual((folder/'vlm_results.json').read_text(encoding='utf-8'), 'old')
            self.assertEqual(len(list(folder.glob('vlm_results_*.json'))), 1)
        single = run['methods']['single_word']['original']
        # Always answering C1 follows the number, not the object.
        self.assertEqual(single['changed_by_order'], 3)
        self.assertEqual(run['methods']['attributes']['original']['changed_by_order'], 0)


if __name__ == '__main__':
    unittest.main()
