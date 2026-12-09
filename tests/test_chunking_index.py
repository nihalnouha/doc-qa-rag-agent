import numpy as np

from docqa.chunking import chunk_documents, split_text
from docqa.embeddings import HashingEmbedder
from docqa.index import VectorIndex
from docqa.loaders import Document, load_documents


def test_loader_reads_md_and_txt_and_ignores_other_files(docs_dir):
    docs = load_documents(docs_dir)
    assert [d.source for d in docs] == ["motor_mx.txt", "pump_x1.md"]
    assert all(d.page == 1 for d in docs)


def test_headings_are_hard_boundaries():
    chunks = split_text("# A\n\nalpha text\n\n## B\n\nbeta text", max_chars=500)
    assert chunks == ["# A\n\nalpha text", "## B\n\nbeta text"]


def test_long_text_is_split_with_overlap():
    sentences = " ".join(f"Sentence number {i} talks about pump seals." for i in range(30))
    chunks = split_text(sentences, max_chars=200, overlap=50)
    assert len(chunks) > 3
    assert all(len(c) <= 260 for c in chunks)  # max_chars + overlap at most
    for previous, current in zip(chunks, chunks[1:]):
        first_words = " ".join(current.split()[:3])
        assert first_words in " ".join(previous.split())  # the new chunk starts with the end of the previous one


def test_chunks_keep_source_page_and_unique_ids():
    docs = [Document("a.md", 1, "x " * 500), Document("b.pdf", 2, "short text")]
    chunks = chunk_documents(docs, max_chars=300, overlap=30)
    assert {(c.source, c.page) for c in chunks} == {("a.md", 1), ("b.pdf", 2)}
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[-1].id == "b-p2-c0"


def test_hashing_embedder_is_deterministic():
    a = HashingEmbedder().embed(["rated current of the motor"])
    b = HashingEmbedder().embed(["rated current of the motor"])
    assert a.shape == (1, 1024)
    assert np.array_equal(a, b)


def test_search_finds_the_relevant_chunk(index):
    results = index.search("motor rated current", k=2)
    assert results[0].chunk.source == "motor_mx.txt"
    assert "21 A" in results[0].chunk.text
    assert results[0].score >= results[1].score


def test_index_save_and_load_roundtrip(index, tmp_path):
    loaded = VectorIndex.load(tmp_path / "index", HashingEmbedder())
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    before = [r.chunk.id for r in index.search("grease interval", k=3)]
    after = [r.chunk.id for r in loaded.search("grease interval", k=3)]
    assert before == after
