import easyocr
from pdf2image import convert_from_path
import numpy as np
from PIL import Image

reader = easyocr.Reader(['en', 'hi'])

def ocr_from_image(image_path):
    print(f"Performing OCR on image: {image_path}")
    results = reader.readtext(image_path)

    for(bbox, text, prob) in results:
        print(f"Detected text: {text}, Confidence: {prob :.2f}")

    return results

def ocr_from_pdf(pdf_path):
    print(f"\n -- Processing PDF : {pdf_path} -- \n")

    try: 
        images = convert_from_path(pdf_path)
    except Exception as e:
        print(f"Error converting PDF : {e}")

    all_results = {}

    for i, image in enumerate(images):
        print(f"-- Processing Page {i+1} --")
        image_np = np.array(image)
        results = reader.readtext(image_np)
        all_results[i+1] = results 

        for(bbox, text, prob) in results : 
            print(f'Detected text : {text} (Confidence : {prob: .2f})')

    return all_results

ocr_from_pdf("Paste file location here")
