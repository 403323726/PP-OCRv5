"""
Extract character dictionaries from PP-OCRv5 ONNX recognition models.

PP-OCRv5 models store the character dictionary as a metadata_props entry
with key='character' inside the ONNX file. This script reads all .onnx
files in the rec/ directory and saves the embedded dictionaries as .txt
files (one character per line) into the dict/ directory.

Usage:
    python tools/extract_dicts.py

Requirements:
    pip install onnx
"""

import onnx
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC_DIR = os.path.join(BASE_DIR, "rec")
OUTPUT_DIR = os.path.join(BASE_DIR, "dict")


def extract_dict_from_onnx(model_path: str) -> str | None:
    """Extract the 'character' metadata value from an ONNX model.

    Returns the dictionary string (characters separated by newlines),
    or None if no 'character' metadata is found.
    """
    model = onnx.load(model_path)
    for mp in model.metadata_props:
        if mp.key == "character":
            return mp.value
    return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    models = sorted(f for f in os.listdir(REC_DIR) if f.endswith(".onnx"))

    if not models:
        print("No ONNX models found in rec/ directory.")
        return

    for model_file in models:
        model_path = os.path.join(REC_DIR, model_file)
        print(f"Processing: {model_file}")

        char_dict = extract_dict_from_onnx(model_path)

        if char_dict is None:
            print(f"  WARNING: No 'character' metadata found!")
            continue

        num_chars = len(char_dict.split("\n"))

        # Derive language code from filename: en_PP-OCRv5_rec_mobile.onnx -> en
        lang = model_file.split("_")[0]
        out_name = f"ppocrv5_{lang}_dict.txt"
        out_path = os.path.join(OUTPUT_DIR, out_name)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(char_dict)

        print(f"  Extracted {num_chars} characters -> {out_name}")

    print(f"\nDone. Dictionaries saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
