
import os
import re
import json
import tiktoken

from pypdf import PdfReader
from docx import Document


# ==========================================
# 1. TOKENIZER
# ==========================================

encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):

    return len(encoding.encode(text))


# ==========================================
# 2. LOAD TXT FILE
# ==========================================

def load_txt(file_path):

    documents = []

    with open(file_path, "r", encoding="utf-8-sig") as file:

        text = file.read()

    documents.append({
        "text": text,
        "metadata": {
            "source": os.path.basename(file_path),
            "file_type": "TXT",
            "page": None,
            "section": "General"
        }
    })

    return documents


# ==========================================
# 3. LOAD PDF FILE
# ==========================================

def load_pdf(file_path):

    documents = []

    reader = PdfReader(file_path)

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            documents.append({
                "text": text,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "file_type": "PDF",
                    "page": page_number,
                    "section": "Page " + str(page_number)
                }
            })

    return documents


# ==========================================
# 4. LOAD DOCX FILE
# ==========================================

def load_docx(file_path):

    documents = []

    doc = Document(file_path)

    current_section = "General"

    paragraphs = []

    for paragraph in doc.paragraphs:

        text = paragraph.text.strip()

        if not text:
            continue

        if paragraph.style and paragraph.style.name.startswith("Heading"):

            if paragraphs:

                documents.append({
                    "text": "\n".join(paragraphs),
                    "metadata": {
                        "source": os.path.basename(file_path),
                        "file_type": "DOCX",
                        "page": None,
                        "section": current_section
                    }
                })

                paragraphs = []

            current_section = text

        else:

            paragraphs.append(text)

    if paragraphs:

        documents.append({
            "text": "\n".join(paragraphs),
            "metadata": {
                "source": os.path.basename(file_path),
                "file_type": "DOCX",
                "page": None,
                "section": current_section
            }
        })

    return documents


# ==========================================
# 5. LOAD MARKDOWN FILE
# ==========================================

def load_markdown(file_path):

    documents = []

    with open(file_path, "r", encoding="utf-8-sig") as file:

        lines = file.readlines()

    current_section = "Introduction"

    current_content = []

    def save_section():

        content = "\n".join(current_content).strip()

        if content:

            documents.append({
                "text": content,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "file_type": "Markdown",
                    "page": None,
                    "section": current_section
                }
            })

    for line in lines:

        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+)", line)

        if heading:

            save_section()

            current_section = heading.group(2).strip()

            current_content = []

        else:

            current_content.append(line.rstrip())

    save_section()

    return documents


# ==========================================
# 6. MULTI-FORMAT DOCUMENT LOADER
# ==========================================

def load_document(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".txt":

        return load_txt(file_path)

    elif extension == ".pdf":

        return load_pdf(file_path)

    elif extension == ".docx":

        return load_docx(file_path)

    elif extension in [".md", ".markdown"]:

        return load_markdown(file_path)

    else:

        raise ValueError(
            "Unsupported document format: " + extension
        )


# ==========================================
# 7. RECURSIVE CHARACTER SPLITTING
# ==========================================

def recursive_split(
    text,
    chunk_size=500,
    overlap=50
):

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:

        raise ValueError(
            "Invalid chunk_size or overlap configuration."
        )

    text = text.strip()

    if not text:
        return []

    # Reserve space for overlap
    leaf_limit = chunk_size - overlap

    separators = [
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]

    # Recursively divide text using natural boundaries
    def split_recursive(content, separator_index=0):

        if count_tokens(content) <= leaf_limit:

            return [content] if content.strip() else []

        if separator_index >= len(separators):

            token_ids = encoding.encode(content)

            pieces = []

            for start in range(0, len(token_ids), leaf_limit):

                piece = encoding.decode(
                    token_ids[start:start + leaf_limit]
                )

                if piece.strip():
                    pieces.append(piece)

            return pieces

        separator = separators[separator_index]

        if separator == "":

            token_ids = encoding.encode(content)

            pieces = []

            for start in range(0, len(token_ids), leaf_limit):

                piece = encoding.decode(
                    token_ids[start:start + leaf_limit]
                )

                if piece.strip():
                    pieces.append(piece)

            return pieces

        if separator not in content:

            return split_recursive(
                content,
                separator_index + 1
            )

        parts = re.split(
            "(?<=" + re.escape(separator) + ")",
            content
        )

        results = []

        for part in parts:

            if not part.strip():
                continue

            if count_tokens(part) <= leaf_limit:

                results.append(part)

            else:

                results.extend(
                    split_recursive(
                        part,
                        separator_index + 1
                    )
                )

        return results

    atoms = split_recursive(text)

    # Merge small pieces and preserve overlap
    chunks = []

    current = ""

    for atom in atoms:

        candidate = current + atom

        if current and count_tokens(candidate) > chunk_size:

            chunks.append(current.strip())

            previous_tokens = encoding.encode(current)

            overlap_tokens = previous_tokens[-overlap:] if overlap else []

            overlap_text = encoding.decode(overlap_tokens)

            current = overlap_text + atom

        else:

            current = candidate

    if current.strip():

        chunks.append(current.strip())

    return chunks


# ==========================================
# 8. DOCUMENT CHUNKING WITH METADATA
# ==========================================

def process_documents(
    documents,
    chunk_size=500,
    overlap=50
):

    all_chunks = []

    chunk_counter = 1

    for document in documents:

        text = document["text"]

        metadata = document["metadata"]

        chunks = recursive_split(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk in chunks:

            all_chunks.append({

                "chunk_id": "chunk_" + str(chunk_counter),

                "text": chunk,

                "token_count": count_tokens(chunk),

                "metadata": metadata.copy()

            })

            chunk_counter += 1

    return all_chunks


# ==========================================
# 9. SAVE CHUNKS AS JSONL
# ==========================================

def save_chunks(chunks, output_path):

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    print("Chunks saved:", output_path)


# ==========================================
# 10. DISPLAY CHUNK INFORMATION
# ==========================================

def display_chunks(chunks, limit=5):

    print("\n========== CHUNK INFORMATION ==========")

    print("Total chunks:", len(chunks))

    for chunk in chunks[:limit]:

        print("\nChunk ID:", chunk["chunk_id"])

        print("Token count:", chunk["token_count"])

        print("Source:", chunk["metadata"]["source"])

        print("File type:", chunk["metadata"]["file_type"])

        print("Page:", chunk["metadata"]["page"])

        print("Section:", chunk["metadata"]["section"])

        print("Content:", chunk["text"][:300])

        print("-" * 60)
