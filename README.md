# PP-OCRv5 ONNX Models with Embedded Dictionaries

Multi-language PP-OCRv5 text recognition ONNX models from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), distributed via [RapidOCR](https://github.com/RapidAI/RapidOCR). Character dictionaries are embedded inside each ONNX file as metadata and have been extracted to standalone `.txt` files for reference.

## File Structure

```
PP-OCRv5/
├── cls/                          # Text orientation classification model
│   └── ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx
├── det/                          # Text detection model
│   └── ch_PP-OCRv5_det_mobile.onnx
├── rec/                          # Text recognition models (12 languages)
│   ├── arabic_PP-OCRv5_rec_mobile.onnx
│   ├── ch_PP-OCRv5_rec_mobile.onnx
│   ├── cyrillic_PP-OCRv5_rec_mobile.onnx
│   ├── devanagari_PP-OCRv5_rec_mobile.onnx
│   ├── el_PP-OCRv5_rec_mobile.onnx
│   ├── en_PP-OCRv5_rec_mobile.onnx
│   ├── eslav_PP-OCRv5_rec_mobile.onnx
│   ├── korean_PP-OCRv5_rec_mobile.onnx
│   ├── latin_PP-OCRv5_rec_mobile.onnx
│   ├── ta_PP-OCRv5_rec_mobile.onnx
│   ├── te_PP-OCRv5_rec_mobile.onnx
│   └── th_PP-OCRv5_rec_mobile.onnx
├── dict/                         # Character dictionaries (extracted from ONNX)
│   ├── ppocrv5_arabic_dict.txt
│   ├── ppocrv5_ch_dict.txt
│   ├── ppocrv5_cyrillic_dict.txt
│   ├── ppocrv5_devanagari_dict.txt
│   ├── ppocrv5_el_dict.txt
│   ├── ppocrv5_en_dict.txt
│   ├── ppocrv5_eslav_dict.txt
│   ├── ppocrv5_korean_dict.txt
│   ├── ppocrv5_latin_dict.txt
│   ├── ppocrv5_ta_dict.txt
│   ├── ppocrv5_te_dict.txt
│   └── ppocrv5_th_dict.txt
├── tools/
│   └── extract_dicts.py          # Script to re-extract dicts from ONNX
├── .gitignore
└── README.md
```

## Recognition Model → Dictionary Mapping

| Model | Dictionary | Characters | Supported Languages |
|---|---|---|---|
| `arabic_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_arabic_dict.txt` | 747 | Arabic, Persian, Uyghur, Urdu, Pashto, Kurdish, Sindhi, Balochi |
| `ch_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_ch_dict.txt` | 18,382 | Simplified Chinese, Traditional Chinese, English, Japanese, Pinyin |
| `cyrillic_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_cyrillic_dict.txt` | 850 | Russian, Belarusian, Ukrainian, Serbian, Bulgarian, Mongolian + 30 more |
| `devanagari_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_devanagari_dict.txt` | 567 | Hindi, Marathi, Nepali, Sanskrit |
| `el_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_el_dict.txt` | 354 | Greek |
| `en_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_en_dict.txt` | 436 | English |
| `eslav_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_eslav_dict.txt` | 517 | Russian, Belarusian, Ukrainian (East Slavic subset) |
| `korean_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_korean_dict.txt` | 11,945 | Korean |
| `latin_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_latin_dict.txt` | 502 | French, German, Italian, Spanish, Portuguese + 30 more Latin scripts |
| `ta_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_ta_dict.txt` | 513 | Tamil |
| `te_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_te_dict.txt` | 540 | Telugu |
| `th_PP-OCRv5_rec_mobile.onnx` | `ppocrv5_th_dict.txt` | 524 | Thai |

Each dictionary is a newline-separated list of characters. The model's output logits at position `i` correspond to the character on line `i` of the dictionary. The output dimension equals `len(dict) + 1` (the extra slot is the CTC blank label).

## How the Dictionaries Were Extracted

PP-OCRv5 ONNX models store the character dictionary in the model's `metadata_props` with the key `"character"`. The dictionary is embedded at export time by PaddleOCR and travels with the ONNX file — no separate `.txt` file needed at inference time (though some runtimes like RapidOCR accept an external `rec_keys_path` for flexibility).

To re-extract dictionaries from the ONNX files:

```bash
pip install onnx
python tools/extract_dicts.py
```

## Usage with RapidOCR

```python
from rapidocr_onnxruntime import RapidOCR

# Example: English OCR
ocr = RapidOCR(params={
    "Rec.model_path": "rec/en_PP-OCRv5_rec_mobile.onnx",
    "Rec.rec_keys_path": "dict/ppocrv5_en_dict.txt",
})

result, elapsed = ocr("document.jpg")
```

## Model Source

These ONNX models are converted from PaddleOCR's official PP-OCRv5 PP-OCRv5 release and distributed via:
- [RapidOCR Model Zoo](https://rapidai.github.io/RapidOCRDocs/latest/model_list/)
- [ModelScope: RapidAI/RapidOCR](https://www.modelscope.cn/models/RapidAI/RapidOCR/files)

## License

These models are derived from PaddleOCR, which is licensed under the [Apache 2.0 License](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE).
