//! Local-first hybrid memory: SQLite persistence plus lexical/vector ranking.

use std::{
    collections::HashSet,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use rusqlite::{params, Connection};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("embedding contains a non-finite value")]
    InvalidEmbedding,
    #[error("lexical and vector weights must be non-negative and sum to 1")]
    InvalidWeights,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryHit {
    pub id: String,
    pub content: String,
    pub category: String,
    pub created_at: i64,
    pub score: f32,
}

#[derive(Debug)]
struct MemoryRecord {
    id: String,
    content: String,
    category: String,
    created_at: i64,
    embedding: Option<Vec<f32>>,
}

pub struct MemoryStore {
    connection: Connection,
    lexical_weight: f32,
    vector_weight: f32,
}

impl MemoryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MemoryError> {
        Self::open_with_weights(path, 0.45, 0.55)
    }

    pub fn open_with_weights(
        path: impl AsRef<Path>,
        lexical_weight: f32,
        vector_weight: f32,
    ) -> Result<Self, MemoryError> {
        validate_weights(lexical_weight, vector_weight)?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let connection = Connection::open(path)?;
        Self::from_connection(connection, lexical_weight, vector_weight)
    }

    pub fn in_memory() -> Result<Self, MemoryError> {
        Self::in_memory_with_weights(0.45, 0.55)
    }

    pub fn in_memory_with_weights(
        lexical_weight: f32,
        vector_weight: f32,
    ) -> Result<Self, MemoryError> {
        validate_weights(lexical_weight, vector_weight)?;
        Self::from_connection(
            Connection::open_in_memory()?,
            lexical_weight,
            vector_weight,
        )
    }

    fn from_connection(
        connection: Connection,
        lexical_weight: f32,
        vector_weight: f32,
    ) -> Result<Self, MemoryError> {
        connection.execute_batch(
            "PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS memories (
                 id TEXT PRIMARY KEY,
                 content TEXT NOT NULL,
                 category TEXT NOT NULL,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL,
                 embedding BLOB
             );
             CREATE INDEX IF NOT EXISTS idx_memories_category
                 ON memories(category);
             CREATE INDEX IF NOT EXISTS idx_memories_updated
                 ON memories(updated_at DESC);",
        )?;

        Ok(Self {
            connection,
            lexical_weight,
            vector_weight,
        })
    }

    pub fn remember(
        &self,
        content: &str,
        category: &str,
        embedding: Option<&[f32]>,
    ) -> Result<String, MemoryError> {
        if let Some(values) = embedding {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(MemoryError::InvalidEmbedding);
            }
        }

        let id = Uuid::new_v4().to_string();
        let now = now_millis();
        let embedding_blob = embedding.map(encode_embedding);

        self.connection.execute(
            "INSERT INTO memories
             (id, content, category, created_at, updated_at, embedding)
             VALUES (?1, ?2, ?3, ?4, ?4, ?5)",
            params![id, content, category, now, embedding_blob],
        )?;

        Ok(id)
    }

    pub fn search_hybrid(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<MemoryHit>, MemoryError> {
        if let Some(values) = query_embedding {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(MemoryError::InvalidEmbedding);
            }
        }

        let mut statement = self.connection.prepare(
            "SELECT id, content, category, created_at, embedding
             FROM memories
             ORDER BY updated_at DESC
             LIMIT 10000",
        )?;

        let rows = statement.query_map([], |row| {
            let bytes: Option<Vec<u8>> = row.get(4)?;
            Ok(MemoryRecord {
                id: row.get(0)?,
                content: row.get(1)?,
                category: row.get(2)?,
                created_at: row.get(3)?,
                embedding: bytes.and_then(decode_embedding),
            })
        })?;

        let query_terms = query
            .split(|character: char| !character.is_alphanumeric())
            .map(str::to_lowercase)
            .filter(|term| !term.is_empty())
            .collect::<Vec<_>>();

        let mut hits = Vec::new();
        for row in rows {
            let record = row?;
            let lexical = lexical_score(&record.content, &query_terms);
            let semantic = query_embedding
                .zip(record.embedding.as_deref())
                .and_then(|(left, right)| cosine_similarity(left, right));

            let score = match semantic {
                Some(vector_score) => {
                    self.lexical_weight * lexical + self.vector_weight * vector_score
                }
                None => lexical,
            };

            if score > 0.0 {
                hits.push(MemoryHit {
                    id: record.id,
                    content: record.content,
                    category: record.category,
                    created_at: record.created_at,
                    score,
                });
            }
        }

        hits.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| right.created_at.cmp(&left.created_at))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    pub fn delete(&self, id: &str) -> Result<bool, MemoryError> {
        let affected = self
            .connection
            .execute("DELETE FROM memories WHERE id = ?1", params![id])?;
        Ok(affected > 0)
    }

    pub fn clear(&self) -> Result<(), MemoryError> {
        self.connection.execute("DELETE FROM memories", [])?;
        Ok(())
    }

    pub fn count(&self) -> Result<u64, MemoryError> {
        let count: i64 =
            self.connection
                .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))?;
        Ok(count.max(0) as u64)
    }
}

fn validate_weights(lexical: f32, vector: f32) -> Result<(), MemoryError> {
    if !lexical.is_finite()
        || !vector.is_finite()
        || lexical < 0.0
        || vector < 0.0
        || (lexical + vector - 1.0).abs() > 0.001
    {
        return Err(MemoryError::InvalidWeights);
    }
    Ok(())
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(i64::MAX as u128) as i64
}

fn encode_embedding(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn decode_embedding(bytes: Vec<u8>) -> Option<Vec<f32>> {
    if bytes.len() % std::mem::size_of::<f32>() != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
    )
}

fn lexical_score(content: &str, query_terms: &[String]) -> f32 {
    if query_terms.is_empty() {
        return 0.0;
    }

    let content_terms = content
        .split(|character: char| !character.is_alphanumeric())
        .map(str::to_lowercase)
        .collect::<HashSet<_>>();
    let matched = query_terms
        .iter()
        .filter(|term| content_terms.contains(*term))
        .count();

    matched as f32 / query_terms.len() as f32
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> Option<f32> {
    if left.is_empty() || left.len() != right.len() {
        return None;
    }

    let mut dot = 0.0_f32;
    let mut left_norm = 0.0_f32;
    let mut right_norm = 0.0_f32;
    for (a, b) in left.iter().zip(right) {
        dot += a * b;
        left_norm += a * a;
        right_norm += b * b;
    }
    let denominator = left_norm.sqrt() * right_norm.sqrt();
    if denominator == 0.0 || !denominator.is_finite() {
        return None;
    }

    let cosine = (dot / denominator).clamp(-1.0, 1.0);
    Some(cosine.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::{MemoryError, MemoryStore};

    #[test]
    fn stores_and_searches_lexically() {
        let store = MemoryStore::in_memory().expect("memory store");
        store
            .remember("Numi uses a Unigram tokenizer", "architecture", None)
            .expect("insert memory");

        let hits = store
            .search_hybrid("unigram tokenizer", None, 10)
            .expect("search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].category, "architecture");
    }

    #[test]
    fn combines_text_and_vector_scores() {
        let store = MemoryStore::in_memory().expect("memory store");
        store
            .remember("Numi tokenizer design", "design", Some(&[1.0, 0.0]))
            .expect("insert matching memory");
        store
            .remember("Unrelated note", "other", Some(&[0.0, 1.0]))
            .expect("insert unrelated memory");

        let hits = store
            .search_hybrid("tokenizer", Some(&[1.0, 0.0]), 10)
            .expect("hybrid search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].category, "design");
    }

    #[test]
    fn deletes_and_counts_memories() {
        let store = MemoryStore::in_memory().expect("memory store");
        let id = store
            .remember("temporary", "test", None)
            .expect("insert memory");
        assert_eq!(store.count().expect("count"), 1);
        assert!(store.delete(&id).expect("delete"));
        assert_eq!(store.count().expect("count after delete"), 0);
    }

    #[test]
    fn rejects_non_finite_embeddings() {
        let store = MemoryStore::in_memory().expect("memory store");
        let result = store.remember("bad vector", "test", Some(&[f32::NAN]));
        assert!(matches!(result, Err(MemoryError::InvalidEmbedding)));
    }

    #[test]
    fn rejects_invalid_ranking_weights() {
        assert!(MemoryStore::in_memory_with_weights(0.7, 0.7).is_err());
        assert!(MemoryStore::in_memory_with_weights(0.4, 0.6).is_ok());
    }
}
