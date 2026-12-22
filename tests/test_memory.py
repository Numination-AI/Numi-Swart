from numi_swart.memory import MemoryStore


def test_memory_crud_and_persistence(tmp_path):
    path = tmp_path / "memory.sqlite3"
    store = MemoryStore(path)
    memory_id = store.add("Numination uses Supabase Edge Functions", "project")
    assert store.get(memory_id).content.startswith("Numination")
    assert store.update(memory_id, "Numination API runs on Supabase", "architecture")
    assert store.get(memory_id).category == "architecture"
    store.close()

    reopened = MemoryStore(path)
    assert reopened.get(memory_id).content == "Numination API runs on Supabase"
    assert reopened.delete(memory_id)
    assert reopened.get(memory_id) is None
    reopened.close()


def test_search_ranks_matching_memories_and_filters_category(tmp_path):
    with MemoryStore(tmp_path / "memory.db") as store:
        store.add("Numination backend uses Supabase functions", "project")
        store.add("Tokenizer merges byte pairs into tokens", "ml")
        store.add("Supabase stores application data", "backend")
        results = store.search("Supabase backend")
        assert results
        assert "Supabase" in results[0].content
        assert all(item.category == "ml" for item in store.search("tokenizer", category="ml"))


def test_empty_memory_rejected_and_clear(tmp_path):
    with MemoryStore(tmp_path / "memory.db") as store:
        try:
            store.add("   ")
            assert False, "expected ValueError"
        except ValueError:
            pass
        store.add("one")
        store.add("two", "notes")
        assert store.clear("notes") == 1
        assert len(store.list()) == 1
