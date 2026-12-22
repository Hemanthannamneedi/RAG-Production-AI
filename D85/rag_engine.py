
import os
import re
import uuid
import hashlib
from io import BytesIO

import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "chroma_db")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
MODEL_NAME = "all-MiniLM-L6-v2"


class DocumentQA:

    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        self.client = chromadb.PersistentClient(
            path=DB_DIR
        )

        self.collection = self.client.get_or_create_collection(
            name="document_qa",
            metadata={"hnsw:space": "cosine"}
        )

        print("RAG engine initialized.")

    def extract_document(self, filename, file_bytes):

        extension = os.path.splitext(filename)[1].lower()
        documents = []

        if extension == ".pdf":

            reader = PdfReader(BytesIO(file_bytes))

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    documents.append({
                        "text": text,
                        "page": page_number,
                        "section": "PDF Page"
                    })

            if not documents:
                raise ValueError(
                    "No readable text found. This may be a scanned PDF. OCR is required."
                )

        elif extension == ".docx":

            doc = Document(BytesIO(file_bytes))

            current_section = "General"
            paragraphs = []

            for paragraph in doc.paragraphs:

                content = paragraph.text.strip()

                if not content:
                    continue

                if paragraph.style.name.startswith("Heading"):
                    if paragraphs:
                        documents.append({
                            "text": "\n".join(paragraphs),
                            "page": 0,
                            "section": current_section
                        })
                        paragraphs = []

                    current_section = content

                else:
                    paragraphs.append(content)

            if paragraphs:
                documents.append({
                    "text": "\n".join(paragraphs),
                    "page": 0,
                    "section": current_section
                })

            if not documents:
                raise ValueError("No readable text found in DOCX.")

        elif extension in [".txt", ".md", ".markdown"]:

            content = file_bytes.decode(
                "utf-8-sig",
                errors="replace"
            )

            if extension in [".md", ".markdown"]:

                current_section = "General"
                section_lines = []

                for line in content.splitlines():

                    heading = re.match(r"^\s{0,3}#{1,6}\s+(.+)", line)

                    if heading:

                        if section_lines:
                            documents.append({
                                "text": "\n".join(section_lines),
                                "page": 0,
                                "section": current_section
                            })

                        current_section = heading.group(1).strip()
                        section_lines = []

                    else:
                        section_lines.append(line)

                if section_lines:
                    documents.append({
                        "text": "\n".join(section_lines),
                        "page": 0,
                        "section": current_section
                    })

            else:
                documents.append({
                    "text": content,
                    "page": 0,
                    "section": "General"
                })

            if not any(d["text"].strip() for d in documents):
                raise ValueError("Document contains no readable text.")

        else:
            raise ValueError(
                "Unsupported format. Upload PDF, DOCX, TXT or Markdown."
            )

        return documents

    def recursive_chunk(self, text):

        separators = ["\n\n", "\n", ". ", " ", ""]

        def split_text(content, separator_index=0):

            content = content.strip()

            if not content:
                return []

            if len(content) <= CHUNK_SIZE:
                return [content]

            if separator_index >= len(separators):
                return [
                    content[i:i + CHUNK_SIZE]
                    for i in range(
                        0,
                        len(content),
                        CHUNK_SIZE - CHUNK_OVERLAP
                    )
                ]

            separator = separators[separator_index]

            if separator:
                pieces = content.split(separator)
            else:
                pieces = list(content)

            if len(pieces) <= 1:
                return split_text(
                    content,
                    separator_index + 1
                )

            chunks = []
            current = ""

            for piece in pieces:

                candidate = (
                    current + separator + piece
                    if current else piece
                )

                if len(candidate) <= CHUNK_SIZE:
                    current = candidate

                else:

                    if current.strip():
                        chunks.append(current.strip())

                    if len(piece) > CHUNK_SIZE:
                        sub_chunks = split_text(
                            piece,
                            separator_index + 1
                        )
                        chunks.extend(sub_chunks)

                        current = ""

                    else:
                        overlap_text = current[-CHUNK_OVERLAP:]

                        current = (
                            overlap_text + separator + piece
                            if overlap_text else piece
                        )

            if current.strip():
                chunks.append(current.strip())

            return chunks

        return split_text(text)

    def index_document(self, filename, file_bytes):

        documents = self.extract_document(
            filename,
            file_bytes
        )

        source_id = hashlib.sha256(
            filename.encode("utf-8") + file_bytes
        ).hexdigest()

        # Remove older index entries for this same document.
        self.collection.delete(
            where={"source_id": source_id}
        )

        all_chunks = []
        all_metadata = []
        all_ids = []

        for document in documents:

            chunks = self.recursive_chunk(
                document["text"]
            )

            for chunk in chunks:

                if not chunk.strip():
                    continue

                chunk_id = str(uuid.uuid4())

                metadata = {
                    "source": filename,
                    "source_id": source_id,
                    "page": int(document["page"]),
                    "section": str(document["section"])
                }

                all_chunks.append(chunk)
                all_metadata.append(metadata)
                all_ids.append(chunk_id)

        if not all_chunks:
            raise ValueError("No chunks were generated.")

        embeddings = self.model.encode(
            all_chunks,
            normalize_embeddings=True
        ).tolist()

        self.collection.add(
            ids=all_ids,
            documents=all_chunks,
            metadatas=all_metadata,
            embeddings=embeddings
        )

        return {
            "filename": filename,
            "chunks_created": len(all_chunks),
            "source_id": source_id
        }

    def ask_question(self, question, top_k=4):

        if self.collection.count() == 0:
            return {
                "answer": "Please upload a document before asking questions.",
                "sources": [],
                "response_time": 0
            }

        import time
        start_time = time.perf_counter()

        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True
        ).tolist()

        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        sources = []

        for text, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            sources.append({
                "text": text,
                "source": metadata["source"],
                "page": metadata["page"],
                "section": metadata["section"],
                "similarity": round(1 - float(distance), 4)
            })

        # Reject weak matches instead of inventing an answer.
        if not sources or sources[0]["similarity"] < 0.35:

            elapsed = round(
                time.perf_counter() - start_time,
                3
            )

            return {
                "answer": "I cannot find a reliable answer in the uploaded documents.",
                "sources": [],
                "response_time": elapsed
            }

        # Grounded extractive response: show retrieved evidence.
        # This baseline does not use an external LLM.
        answer_parts = []

        for index, source in enumerate(sources, start=1):

            answer_parts.append(
                f"[{index}] {source['text']}"
            )

        answer = (
            "I found the following relevant information "
            "in your uploaded documents:\n\n"
            + "\n\n".join(answer_parts)
        )

        elapsed = round(
            time.perf_counter() - start_time,
            3
        )

        return {
            "answer": answer,
            "sources": sources,
            "response_time": elapsed
        }

    def list_documents(self):

        result = self.collection.get(
            include=["metadatas"]
        )

        unique = {}

        for metadata in result["metadatas"]:

            source = metadata["source"]

            unique[source] = {
                "filename": source,
                "source_id": metadata["source_id"]
            }

        return list(unique.values())


rag_engine = DocumentQA()
