use numi_memory::MemoryStore;

#[test]
fn persists_memory_across_reopens() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let database = directory.path().join("memory.sqlite3");

    let id = {
        let store = MemoryStore::open(&database).expect("open memory");
        let id = store
            .remember("Numi-Swart uses a Unigram tokenizer", "architecture", None)
            .expect("remember");
        assert_eq!(store.count().expect("count"), 1);
        id
    };

    let store = MemoryStore::open(&database).expect("reopen memory");
    let hits = store
        .search_hybrid("Unigram tokenizer", None, 5)
        .expect("search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, id);
    assert_eq!(hits[0].category, "architecture");
    assert!(store.delete(&id).expect("delete"));
    assert_eq!(store.count().expect("count after delete"), 0);
}
