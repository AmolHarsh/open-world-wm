"""The two metrics, graded by Qwen3.8-27B (open weights).

- RVF (Reference-View Fidelity, 0-16): the generated frame against a real reference photo from the same angle.
- EVF (Expected-View Fidelity, 0-8): the generated frame against a written expectation of the object at that angle,
  and, in a separate call, against a written description of the background.

Every call: pictures in RGB with the long side capped at 960 pixels, greedy decoding with thinking off, and one
labelled re-ask if the score line is missing (the re-ask's score is used only then).
"""
import os
import re

from PIL import Image

MODEL_ID = "Qwen/Qwen3.8-27B"
PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
# the side of the object that faces the camera at each target angle, as the orbit text of the RVF prompt states it
VIEW = {45: "rear and right-hand side, at a slant", 90: "right-hand side, side-on",
        135: "front and right-hand side, at a slant", 180: "front"}
PLACE_KEYS = ("PLACE", "GROUND", "LIGHT", "WEATHER")
MAX_TOKENS = {"rvf": 2400, "evf_object": 2400, "evf_background": 1600}
REASK = {"rvf": "\n\nIMPORTANT: your reply must end with the line RVF_SCORE: <integer 0-16>.",
         "evf_object": "\n\nIMPORTANT: your reply must end with the line SCORE: <integer 0-8>.",
         "evf_background": "\n\nIMPORTANT: your reply must end with the line SCENE_SCORE: <integer 0-8>."}


# ---------------------------------------------------------------- prompts
def template(name):
    with open(os.path.join(PROMPTS, name + ".txt")) as f:
        return f.read().strip()


def rvf_prompt(angle):
    return template("rvf").replace("{ANGLE}", str(angle)).replace("{VIEW}", VIEW[int(angle)])


def evf_object_prompt(angle, expectation):
    return template("evf_object").replace("{ANGLE}", str(angle)).replace("{PREDICTION}", expectation)


def evf_background_prompt(angle, place):
    lines = "\n".join(f"{k}: {place[k]}" for k in PLACE_KEYS)
    return template("evf_background").replace("{ANGLE}", str(angle)).replace("{PLACE}", lines)


# ---------------------------------------------------------------- answers
# A field runs from its "LABEL:" at the start of a line to the next known label; the first occurrence wins.
# Markdown bold, a leading "- " and code fences are tolerated.
RVF_LABELS = ["PICTURE", "PLACE", "SIDE_IN_START", "SIDE_IN_IMAGE_B", "SIDE", "PARTS", "SHARED", "ONLY_START", "ONLY_B", "OBJECT_AGREES",
              "OBJECT_MAJOR", "OBJECT_MINOR", "OBJECT_REASON", "OBJECT_SCORE", "SCENE_AGREES", "SCENE_MAJOR", "SCENE_MINOR", "SCENE_REASON",
              "SCENE_SCORE", "NEAREST_A", "NEAREST_B", "TURN", "ONLY_A", "RVF_AGREES", "RVF_MAJOR", "RVF_MINOR", "RVF_REASON", "RVF_SCORE",
              "PICTURE_A", "PICTURE_B", "VIEW_A", "VIEW_B", "COUNTS", "VIEW_SEEN", "VIEW_START", "VIEW_EXPECTED", "LOOK", "NEW_PARTS",
              "SYMMETRY", "FAILURES", "QUALITY", "SHARPNESS", "SHAPE", "STEPS", "PARTS_TEXT", "PARTS_OTHER", "WHOLE_OBJECT_IN_VIEW",
              "START_PARTS", "SIDE_B", "WHOLE_B"]
EVF_OBJECT_LABELS = ["PICTURE", "KIND", "SIDE", "MUST_SEE", "MUST_NOT_SEE", "LOOK", "COUNTS", "EXTRA", "CLEAR", "MAJOR", "MINOR", "REASON", "SCORE"]
EVF_BACKGROUND_LABELS = ["SCENE_SEEN", "SCENE_KIND", "SCENE_AGREE", "SCENE_MAJOR", "SCENE_MINOR", "SCENE_REASON", "SCENE_SCORE"]


def _fields(text, labels):
    rx = re.compile(r"^[\s>*_`-]*(" + "|".join(sorted(map(re.escape, labels), key=len, reverse=True)) + r")[\s*_`]*:[\s*_`]*", re.M)
    hits = list(rx.finditer(text))
    rec = {}
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        rec.setdefault(m.group(1), text[m.end():end].strip().strip("*_` ").strip())
    return rec


def rvf_score(answer):
    v = _fields((answer or "").replace("```", ""), RVF_LABELS).get("RVF_SCORE", "")
    m = re.match(r"\D{0,3}(1[0-6]|[0-9])(?!\d)", v)
    return int(m.group(1)) if m else None


def _score8(v):
    m = re.match(r"\D{0,3}([0-8])(?!\d)", v or "")
    return int(m.group(1)) if m else None


def evf_object_score(answer):
    t = (answer or "").rsplit("</think>", 1)[-1].replace("```", "")
    return _score8(_fields(t, EVF_OBJECT_LABELS).get("SCORE"))


def evf_background_score(answer):
    t = (answer or "").rsplit("</think>", 1)[-1].replace("```", "")
    return _score8(_fields(t, EVF_BACKGROUND_LABELS).get("SCENE_SCORE"))


SCORE = {"rvf": rvf_score, "evf_object": evf_object_score, "evf_background": evf_background_score}


# ---------------------------------------------------------------- model
def cap(im, max_side=960):
    if max(im.size) <= max_side:
        return im
    k = max_side / float(max(im.size))
    return im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)


def picture(path):
    return cap(Image.open(path).convert("RGB"))


class Judge:
    """Qwen3.8-27B in bf16 across the visible GPUs (about 58 GB in total)."""

    def __init__(self, model_id=MODEL_ID):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        placed = set(map(str, (getattr(self.model, "hf_device_map", None) or {}).values()))
        if placed & {"cpu", "disk"}:      # offloaded weights answer, but worse: refuse instead
            raise SystemExit(f"{model_id} did not fit on the GPUs (placed on {sorted(placed)}); free more GPU memory")

    def ask(self, images, text, max_new_tokens):
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
        chat = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[chat], images=images, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def grade(self, metric, images, text):
        """One graded call with the labelled re-ask; returns the score and both answers."""
        answer = self.ask(images, text, MAX_TOKENS[metric])
        score, reask = SCORE[metric](answer), None
        if score is None:
            reask = self.ask(images, text + REASK[metric], MAX_TOKENS[metric])
            score = SCORE[metric](reask)
        return {"metric": metric, "score": score, "prompt": text, "answer": answer, "reask": reask}

    def rvf(self, reference, frame, angle):
        return self.grade("rvf", [picture(reference), picture(frame)], rvf_prompt(angle))

    def evf_object(self, frame, angle, expectation):
        return self.grade("evf_object", [picture(frame)], evf_object_prompt(angle, expectation))

    def evf_background(self, frame, angle, place):
        return self.grade("evf_background", [picture(frame)], evf_background_prompt(angle, place))
