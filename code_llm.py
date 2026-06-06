import json
import hashlib
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI


# -----------------------
# Settings
# -----------------------

INPUT_FILE = Path("data/deamndforcoding.csv")
OUTPUT_FILE = Path("outputs/llm_demand_codes.csv")
PROMPT_FILE = Path("prompt.txt")

ID_COLUMN = "prolific_pid"
ANSWER_COLUMN = "demand"

MODEL = "gpt-5.4"
TEMPERATURE = 0

MAX_ROWS = None

VALID_CATEGORIES = {
    "doesnt_know_nonsense",
    "hand_eye_motor",
    "predictions",
    "confidence_self_assessment",
    "decision_under_incentives",
    "practice_effect_on_performance",
    "influenced_by_prior_participant_info",
    "willingness_hard_risky",
    "following_directions_attention",
    "other",
}


# -----------------------
# Helpers
# -----------------------

def prompt_hash(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def validate_response(obj: dict) -> dict:
    """Validate and lightly clean the model output."""

    required_keys = {"category", "mentions_prior_participant_info", "rationale"}
    if set(obj.keys()) != required_keys:
        raise ValueError(f"Wrong keys: {obj.keys()}")

    if obj["category"] not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category: {obj['category']}")

    if obj["mentions_prior_participant_info"] not in [0, 1]:
        raise ValueError(
            f"Invalid mentions_prior_participant_info: "
            f"{obj['mentions_prior_participant_info']}"
        )

    if not isinstance(obj["rationale"], str):
        raise ValueError("Rationale must be a string.")

    return obj


def code_one_answer(client: OpenAI, base_prompt: str, answer: str) -> dict:
    full_prompt = f"{base_prompt}\n\nANSWER:\n{answer}"

    response = client.responses.create(
        model=MODEL,
        temperature=TEMPERATURE,
        input=full_prompt,
        text={
            "format": {
                "type": "json_object"
            }
        },
    )

    raw = response.output_text
    obj = json.loads(raw)
    return validate_response(obj)


# -----------------------
# Main
# -----------------------

def main():
    load_dotenv()
    client = OpenAI()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    # For testing, keep only the first MAX_ROWS rows.
    # If MAX_ROWS = None, this does nothing and codes the full dataset.
    if MAX_ROWS is not None:
        df = df.head(MAX_ROWS)

    base_prompt = PROMPT_FILE.read_text(encoding="utf-8")
    this_prompt_hash = prompt_hash(base_prompt)

    print(f"Rows to code: {len(df)}")
    print(f"Answer column: {ANSWER_COLUMN}")
    print(f"Model: {MODEL}")
    print(f"Prompt SHA-256: {this_prompt_hash}")

    if OUTPUT_FILE.exists():
        coded = pd.read_csv(OUTPUT_FILE)
        completed_ids = set(coded[ID_COLUMN].astype(str))
        rows_out = coded.to_dict("records")
        print(f"Resuming from existing output: {len(completed_ids)} already coded.")
    else:
        completed_ids = set()
        rows_out = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        pid = str(row[ID_COLUMN])

        if pid in completed_ids:
            continue

        answer = row[ANSWER_COLUMN]

        if pd.isna(answer) or str(answer).strip() == "":
            result = {
                "category": "doesnt_know_nonsense",
                "mentions_prior_participant_info": 0,
                "rationale": "Blank response.",
            }
        else:
            result = code_one_answer(client, base_prompt, str(answer))

        output_row = {
            ID_COLUMN: pid,
            ANSWER_COLUMN: answer,
            "category": result["category"],
            "mentions_prior_participant_info": result["mentions_prior_participant_info"],
            "rationale": result["rationale"],
            "model": MODEL,
            "temperature": TEMPERATURE,
            "prompt_sha256": this_prompt_hash,
        }

        rows_out.append(output_row)

        # Save after every row so the job can resume if interrupted.
        pd.DataFrame(rows_out).to_csv(OUTPUT_FILE, index=False)

    print(f"Done. Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()