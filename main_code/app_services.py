import base64
import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent
KEYS_DIR = BASE_DIR / "keys"
RESULTS_DIR = BASE_DIR / "results"
MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"

load_dotenv(BASE_DIR / ".env", override=True)


def get_groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")


client = Groq(api_key=get_groq_api_key())


def compress_image(data: bytes, mime_type: str):
    img = Image.open(io.BytesIO(data))

    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
        mime_type = "image/jpeg"

    MAX_PIXELS = 33_000_000
    w, h = img.size
    if w * h > MAX_PIXELS:
        scale = (MAX_PIXELS / (w * h)) ** 0.5
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        st.caption(f"Resized: {w}×{h} → {new_w}×{new_h}")

    MAX_BYTES = int(3.5 * 1024 * 1024)
    quality = 90
    while True:
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality, optimize=True)
        if buffer.tell() <= MAX_BYTES or quality <= 20:
            break
        quality -= 10

    return buffer.getvalue(), "image/jpeg"


def image_to_groq_content(uploaded_file) -> str:
    uploaded_file.seek(0)
    data = uploaded_file.read()
    original_size = len(data)

    if original_size > 3.5 * 1024 * 1024:
        st.info(f"Original: {original_size/1024:.0f}KB — compressing...")

    data, mime_type = compress_image(data, uploaded_file.type)

    if original_size > 3.5 * 1024 * 1024:
        st.success(f"Compressed to: {len(data)/1024:.0f}KB")

    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def ensure_data_dirs() -> None:
    KEYS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)


def load_answer_key(subject):
    path = KEYS_DIR / f"{subject}_answer_key.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_answer_key(subject, answer_key):
    ensure_data_dirs()
    path = KEYS_DIR / f"{subject}_answer_key.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(answer_key, f, indent=2)


def list_subjects():
    ensure_data_dirs()
    return [f.replace("_answer_key.json", "") for f in os.listdir(KEYS_DIR) if f.endswith("_answer_key.json")]


def list_results(subject):
    ensure_data_dirs()
    return [f for f in os.listdir(RESULTS_DIR) if f.startswith(subject + "_") and f.endswith(".json")]


def save_result(subject, student_name, result):
    ensure_data_dirs()
    safe_name = student_name.replace(" ", "_")
    file_name = f"{subject}_{safe_name}.json"
    with (RESULTS_DIR / file_name).open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return file_name


def format_key_prompt(answer_key):
    lines = []
    for q in answer_key["questions"]:
        line = f"Q{q['q']}: {q['answer']} | {q['max_marks']}pts"
        if q.get("keywords"):
            line += f" | keywords: {', '.join(q['keywords'])}"
        if q.get("partial_marks", 0) > 0:
            line += f" | partial: {q['partial_marks']}pts"
        lines.append(line)
    return "\n".join(lines)


def get_grade(pct):
    if pct >= 90:
        return "A"
    if pct >= 75:
        return "B"
    if pct >= 60:
        return "C"
    if pct >= 40:
        return "D"
    return "F"


def load_all_results(subject):
    rows = []
    for fname in list_results(subject):
        with (RESULTS_DIR / fname).open(encoding="utf-8") as f:
            r = json.load(f)
        rows.append(
            {
                "Student": r.get("student", fname),
                "Total": r.get("total", 0),
                "Max": r.get("max_total", 0),
                "Percentage": r.get("percentage", 0),
                "Grade": get_grade(r.get("percentage", 0)),
                "Sheet Type": r.get("type", "N/A").capitalize(),
                "_file": fname,
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def sanitize_json(raw: str) -> str:
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    raw = raw.replace("\u2019", "").replace("\u2018", "")
    raw = re.sub(r"(\w)'(\w)", r"\1\2", raw)
    raw = re.sub(r"'([^']*)'", r"\1", raw)
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    raw = raw.replace("),", "},")
    raw = raw.replace("})", "}")

    return raw.strip()


def call_model(text_prompt, image_data_url, max_tokens=1024):
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        temperature=0.1,
        max_completion_tokens=max_tokens,
        top_p=1,
        stream=False,
    )

    raw = resp.choices[0].message.content.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    try:
        cleaned = sanitize_json(raw)
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        st.error(f"JSON parse failed even after cleanup. Raw output:\n```\n{raw[:500]}\n```")
        raise e