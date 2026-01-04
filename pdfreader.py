from pypdf import PdfReader
import os

def read_pdf(pdf_path):
    if not os.path.exists(pdf_path):
        print(f"The file {pdf_path} does not exist")
        return
    
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() for page in reader.pages]
    return pages