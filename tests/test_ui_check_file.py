import fitz

from ui.corpus import check_file


def _pdf(text=None):
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_with_text_is_accepted():
    assert check_file("paper.pdf", _pdf("Results: accuracy 91%")) == ""


def test_pdf_without_text_is_refused():
    assert "no text" in check_file("scan.pdf", _pdf())


def test_damaged_pdf_with_valid_header_is_refused():
    assert "damaged" in check_file("broken.pdf", b"%PDF-1.4\nthis is not really a PDF\n")


def test_not_a_pdf_is_refused():
    assert "not a real PDF" in check_file("fake.pdf", b"hello")
