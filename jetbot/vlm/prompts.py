"""Versioned experiment prompts, shared by CLI entry points."""
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
ACTIONS = {"FORWARD", "LEFT", "RIGHT", "STOP"}
PROMPT = (
    "This is a forward-facing camera image from a small JetBot on a floor. "
    "Choose one action based on the visible floor immediately ahead. Choose FORWARD "
    "if the straight path is clearly open, LEFT or RIGHT if the straight path is "
    "blocked and the corresponding side visibly offers a clear route, and STOP "
    "if the path is blocked with no clear alternative or if you are unsure. "
    "Objects beside a clear path do not block it. Reply with exactly one uppercase "
    "word: FORWARD, LEFT, RIGHT, or STOP."
)


DESCRIPTION_PROMPT = (
    "Describe what is visible in this image from a ground robot's forward-facing camera. "
    "Identify surfaces and objects, their colors and positions. Is the route straight ahead "
    "clear, blocked, or unclear? Explain the visual evidence and state uncertainty. "
    "Do not assume anything outside the image."
)

QUESTIONS = {
    "center_object": (
        "Look at the image. Is there a solid three-dimensional object above the floor "
        "in the central part of the image? Floor markings are not objects. "
        "Answer with exactly one word: YES, NO, or UNKNOWN."
    ),
    "straight_blocked": (
        "This is a forward-facing ground robot camera. Would continuing straight ahead "
        "along the center of the visible floor lead into a solid object visible in the image? "
        "Do not consider turning around the object. Answer with exactly one word: YES, NO, or UNKNOWN."
    ),
}

POSITION_QUESTION = (
    "This is a forward-facing ground robot camera. Where is the solid obstacle relative "
    "to the robot's straight-ahead direction: LEFT, CENTER, or RIGHT? "
    "Ignore the floor markings and the robot's own body. If there is no obstacle, answer NONE. "
    "If uncertain, answer UNKNOWN. Reply with exactly one word: LEFT, CENTER, RIGHT, NONE, or UNKNOWN."
)
