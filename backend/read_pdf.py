from pypdf import PdfReader

pdf_path = "uploads/benhins_new resume.pdf"

reader = PdfReader(pdf_path)

print("Number of pages:", len(reader.pages))

for page in reader.pages:
    text = page.extract_text()
    print(text)