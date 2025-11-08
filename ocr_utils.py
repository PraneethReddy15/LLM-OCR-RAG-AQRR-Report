import pytesseract
from pdf2image import convert_from_path
import os
import json
from tqdm import tqdm

def extract_text_from_pdf(pdf_path):
    images = convert_from_path(pdf_path)
    text = ""
    for img in tqdm(images, desc=f"Extracting {os.path.basename(pdf_path)}"):
        text += pytesseract.image_to_string(img)
    return text

def save_text_as_json(text, output_path):
    data = {"content": text}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
