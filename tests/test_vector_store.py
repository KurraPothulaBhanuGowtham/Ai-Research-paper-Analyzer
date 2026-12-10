"""Tests for vector_store.VectorStore (embedding + FAISS search)."""

import numpy as np

from vector_store import VectorStore


class FakeEmbedder:
    """Deterministic offline embedder: vectors built from character counts.

    Keeps tests fast and network-free; the real SentenceTransformer
    embedder is only used in production (default).
    """

    dim = 4

    def encode(self, texts):
        texts = list(texts)
        return np.array(
            [
                [
                    float(t.count("a")),
                    float(t.count("b")),
                    float(t.count("c")),
                    1.0,
                ]
                for t in texts
            ],
            dtype=np.float32,
        )


def test_build_index_stores_chunks():
    store = VectorStore(dim=FakeEmbedder.dim, embedder=FakeEmbedder())
    store.build_index(["aaa document", "bb document", "cc document"])
    assert store.size() == 3


def test_search_returns_top_k_ranked_by_similarity():
    store = VectorStore(dim=FakeEmbedder.dim, embedder=FakeEmbedder())
    chunks = ["aaa apple", "bbb banana", "ccc cherry"]
    store.build_index(chunks)

    results = store.search("aaaaa", top_k=2)

    # L2^2 from query "aaaaa"([5,0,0,1]): "aaa apple"([4,0,0,1])=1,
    # "bbb banana"([3,4,0,1])=20, "ccc cherry"([0,0,4,1])=41
    assert len(results) == 2
    assert results[0]["text"] == "aaa apple"
    assert results[0]["index"] == 0
    assert results[0]["score"] >= results[1]["score"]
    assert results[1]["text"] == "bbb banana"


def test_search_on_empty_store_returns_empty_list():
    store = VectorStore(dim=4, embedder=FakeEmbedder())
    assert store.search("query", top_k=3) == []


def test_search_top_k_larger_than_store_returns_all():
    store = VectorStore(dim=FakeEmbedder.dim, embedder=FakeEmbedder())
    store.build_index(["aaa", "bbb"])
    results = store.search("a", top_k=10)
    assert len(results) == 2


def test_build_index_replaces_previous_data():
    store = VectorStore(dim=FakeEmbedder.dim, embedder=FakeEmbedder())
    store.build_index(["old data"])
    store.build_index(["aaaa", "bbbb"])
    assert store.size() == 2
    results = store.search("a", top_k=1)
    # "aaaa" ([4,0,0,1]) is L2^2=9 from query "a" ([1,0,0,1]);
    # "bbbb" ([0,4,0,1]) is L2^2=25. No tie.
    assert results[0]["text"] == "aaaa"


def test_search_blocks_while_lock_held():
    """search() must serialize on the store lock so a query can never pair a
    freshly swapped chunks list with the previous FAISS index (or vice
    versa, which IndexError'd on a threaded server)."""
    import threading

    store = VectorStore(dim=FakeEmbedder.dim, embedder=FakeEmbedder())
    store.build_index(["aaa", "bbb"])
    done = threading.Event()

    def do_search():
        store.search("aaa", top_k=1)
        done.set()

    worker = threading.Thread(target=do_search)
    with store._lock:  # RED before fix: no _lock attribute
        worker.start()
        assert not done.wait(0.5), "search() must block while the lock is held"
    assert done.wait(5), "search() must finish after the lock is released"


def test_build_index_blocks_while_lock_held():
    """build_index() must take the same lock as search()."""
    import threading

    store = VectorStore(dim=FakeEmbedder.dim, embedder=FakeEmbedder())
    done = threading.Event()

    def do_build():
        store.build_index(["aaa", "bbb"])
        done.set()

    worker = threading.Thread(target=do_build)
    with store._lock:  # RED before fix: no _lock attribute
        worker.start()
        assert not done.wait(0.5), "build_index() must block while the lock is held"
    assert done.wait(5), "build_index() must finish after the lock is released"
