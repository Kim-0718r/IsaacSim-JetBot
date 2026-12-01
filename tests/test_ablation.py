import unittest
from jetbot.vlm.runtime import build_prompt
from jetbot.vlm.ablation import interval_question, interval_truth, common_question
from jetbot.vlm.policy import CorridorPolicy


class AblationTests(unittest.TestCase):
    def test_text_mode_has_no_image_placeholder(self):
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"]
        self.assertEqual(build_prompt(Processor(), "q", False), [{"type": "text", "text": "q"}])
        self.assertEqual(build_prompt(Processor(), "q")[0], {"type": "image"})

    def test_interval_score_and_prompt_do_not_use_labels(self):
        measured = {"corridor_x_from_front_m": [0, 2.5], "corridor_lateral_m": [-.1, .1],
                    "visible_obstacle": {"forward_min_m": .5, "forward_max_m": 1.,
                                         "lateral_min_m": .2, "lateral_max_m": .5},
                    "expected": "SECRET", "blocked_observed": "SECRET"}
        self.assertEqual(interval_truth(measured), "NO")
        self.assertNotIn("SECRET", interval_question(measured))
        measured["visible_obstacle"]["lateral_min_m"] = .1
        self.assertEqual(interval_truth(measured), "YES")
        measured["visible_obstacle"] = None
        self.assertEqual(interval_truth(measured), "NO")

    def test_primary_task_retains_full_corridor_requirement(self):
        question = common_question(CorridorPolicy())
        self.assertIn("full corridor is clearly free", question)
        self.assertIn("UNKNOWN", question)
        self.assertNotIn("if the image", question)


if __name__ == "__main__":
    unittest.main()
