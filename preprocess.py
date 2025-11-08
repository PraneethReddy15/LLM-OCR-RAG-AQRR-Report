import os
from ocr_utils import extract_text_from_pdf, save_text_as_json

def process_pdfs(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    json_paths = []

    for pdf_file in os.listdir(input_folder):
        if pdf_file.endswith(".pdf"):
            pdf_path = os.path.join(input_folder, pdf_file)
            output_path = os.path.join(output_folder, pdf_file.replace(".pdf", ".json"))
            
            text = extract_text_from_pdf(pdf_path)
            save_text_as_json(text, output_path)
            json_paths.append(output_path)
    return json_paths
