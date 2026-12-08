import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common import DOCS_DIR, get_store


def load_all():
    docs = []
    for path in sorted(Path(DOCS_DIR).iterdir()):
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                loaded = PyPDFLoader(str(path)).load()
            elif ext in (".txt", ".md"):
                loaded = TextLoader(str(path), encoding="utf-8").load()
            else:
                print(f"Skipping unsupported file: {path.name}")
                continue
        except Exception as e:
            print(f"Could not read {path.name}: {e}")
            continue
        for d in loaded:
            d.metadata["source"] = path.name  # keep just the file name
        docs.extend(loaded)
        print(f"Loaded: {path.name}")
    return docs


def main():
    if not Path(DOCS_DIR).exists():
        print(f"Folder '{DOCS_DIR}' not found. Create it and add documents.")
        return

    docs = load_all()
    if not docs:
        print("No readable documents found in the docs folder.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)

    # Fixed ID per chunk: same text = same ID, so re-running never duplicates
    unique = {}
    for c in chunks:
        key = f"{c.metadata['source']}|{c.metadata.get('page', '')}|{c.page_content}"
        unique[hashlib.sha1(key.encode("utf-8")).hexdigest()] = c

    store = get_store()
    existing = set(store.get()["ids"])

    stale = list(existing - set(unique))          # chunks from edited/removed files
    if stale:
        store.delete(ids=stale)

    new_ids = [i for i in unique if i not in existing]
    if new_ids:
        store.add_documents([unique[i] for i in new_ids], ids=new_ids)

    total = len(store.get()["ids"])
    print(f"Done. Added {len(new_ids)}, removed {len(stale)}. Total chunks stored: {total}")


if __name__ == "__main__":
    main()