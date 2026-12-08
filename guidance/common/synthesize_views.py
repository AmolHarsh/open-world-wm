"""Synthesized views at 90 and 180 degrees: Gemini 3 Pro Image draws the object from the input image and its caption.

Gemini receives the cut-out of the input image (guidance.common.cutout) first and the prompt second. The prompt asks
for the same object on a plain light-grey background, as seen after the camera has walked a quarter circle (90)
or half a circle (180) around it to the right of the input view, the direction of the benchmark's orbit.
Model gemini-3-pro-image-preview, image output only, 16:9, 2K. Each view is one call, tried up to 3 times.

Inputs:  the cut-out (cutout.png) and the caption (text file).
Outputs: OUT_DIR/view_090.png, OUT_DIR/view_180.png and the prompt of each (view_090_prompt.txt, view_180_prompt.txt).
The API key is read from the environment variable GEMINI_API_KEY.

    GEMINI_API_KEY=... python -m guidance.common.synthesize_views --cutout OUT_DIR/cutout.png --caption CAPTION.txt --out-dir OUT_DIR
"""
import argparse
import base64
import io
import os
import sys
import time

from PIL import Image

MODEL = "gemini-3-pro-image-preview"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
TRIES = 3

PROMPT = """Image 1 is a photo of an object. The TEXT below describes the same object.
Draw the SAME object - same model and build, same proportions, colours, materials, wear and markings as in image 1 and the TEXT, with exactly
the parts they show or describe, none added or doubled - on a plain light-grey studio background (no scenery), with the whole object in view
and the camera at the same height as in image 1, as seen after the camera walked {walk} around it to the RIGHT of where image 1 was taken:
{view}
The background is plain light grey EVERYWHERE, including below and around the object: no ground, sky, clouds or scenery, and no floor, reflection or shadow of the object under it. Check before drawing: the end of the object that faces the camera in image 1 must appear on the LEFT of the picture when the camera has walked to the right.
Use the TEXT only for the object; ignore the place it describes. No text, labels or borders.
TEXT: {caption}"""

VIEW = {90: ("a quarter circle", "exactly side-on, in profile, showing the side that was on the camera's right in image 1: the end that faces the camera in "
                                 "image 1 is at the LEFT edge of the picture and the opposite end at the RIGHT edge; neither end face is visible."),
        180: ("half a circle", "the end opposite to the one in image 1, head-on.")}


def view_prompt(angle, caption):
    walk, view = VIEW[angle]
    return PROMPT.format(walk=walk, view=view, caption=caption.strip())


def png_base64(image, max_side=1536):
    """The picture as base64 PNG, scaled down (never up) to fit max_side x max_side."""
    im = image.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def draw(image, prompt, key, tries=TRIES):
    """One Gemini call (retried on failure); returns a PIL RGB image or raises."""
    import requests
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/png", "data": png_base64(image)}}, {"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"}}}
    last = ""
    for attempt in range(tries):
        try:
            r = requests.post(URL, headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=body, timeout=300)
            if r.status_code != 200:
                last = f"HTTP {r.status_code} {r.text[:200].replace(key, '***')}"
                time.sleep(5 * (attempt + 1))
                continue
            parts = r.json()["candidates"][0]["content"].get("parts", [])
            data = next((p["inlineData"]["data"] for p in parts if "inlineData" in p), None)
            if data:
                return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
            last = "no image returned"
        except Exception as e:  # noqa: BLE001  (network errors are retried)
            last = str(e)[:200].replace(key, "***")
    raise RuntimeError(f"Gemini gave no image after {tries} tries: {last}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cutout", required=True, help="the cut-out of the input image")
    ap.add_argument("--caption", required=True, help="text file with the object's caption")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--angles", type=int, nargs="+", default=[90, 180], choices=sorted(VIEW))
    a = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("set GEMINI_API_KEY")
    os.makedirs(a.out_dir, exist_ok=True)
    image = Image.open(a.cutout).convert("RGB")
    caption = open(a.caption).read()
    for angle in a.angles:
        prompt = view_prompt(angle, caption)
        with open(os.path.join(a.out_dir, f"view_{angle:03d}_prompt.txt"), "w") as f:
            f.write(prompt)
        draw(image, prompt, key).save(os.path.join(a.out_dir, f"view_{angle:03d}.png"))


if __name__ == "__main__":
    main()
