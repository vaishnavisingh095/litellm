//! A virtual key and the tags a request names, read through the auth cache, as the proxy's
//! `get_key_object` and `read_tag_objects_batch` read them: the cache, then the database on a
//! miss, which caches the row as Python does, for every pod when the cache has the shared Redis
//! attached. Nothing guards that write against an eviction that lands during the database read,
//! as nothing guards Python's.

use std::{collections::BTreeMap, future::Future, sync::Arc, time::Duration};

use litellm_auth_store::{Error, KeyDatabase, TagDatabase};
use litellm_gateway_auth_core::KeyHash;
use litellm_python_compat::Value as PyValue;
use litellm_redis_store::{
    FromValue, IntoValue,
    auth_cache::{AuthCache, AuthObject, KeyEntry, Settings, TagEntry, TagNames},
};
use litellm_repositories::{
    Database, KeyRepository, ObjectPermissionRepository, Side, TagRepository,
};
use tokio::sync::Mutex;

/// `TAG_REGISTRY_MAX_SIZE`.
const TAG_NAMES_MAX: usize = 5000;
/// `REGISTRY_ERROR_NEGATIVE_CACHE_TTL`.
const TAG_NAMES_ERROR_TTL: Duration = Duration::from_secs(30);
/// How long `bounded_db_lookup` gives an auth read, the default of
/// `PROXY_DB_LOOKUP_DEADLINE_SECONDS`, a variable the gateway does not read yet.
pub const LOOKUP_DEADLINE: Duration = Duration::from_secs(10);

pub struct AuthStore {
    cache: Arc<AuthCache>,
    keys: KeyDatabase,
    tags: Option<Tags>,
}

/// Where a tag is read from, with the lock that lets one request at a time load the tag names,
/// as `_TAG_REGISTRY_LOAD_LOCK` does, and how long each read may take.
pub struct Tags {
    database: TagDatabase,
    loading: Mutex<()>,
    deadline: Duration,
}

impl Tags {
    pub fn new(database: Database, deadline: Duration) -> Self {
        Self {
            database: TagDatabase::new(Arc::new(TagRepository::new(database))),
            loading: Mutex::new(()),
            deadline,
        }
    }

    /// `bounded_db_lookup`: `read`, or `None` when it fails or does not answer within the
    /// deadline, so a database that stalls holds no request, and no lock, longer than that.
    async fn bounded<T>(
        &self,
        lookup: &'static str,
        read: impl Future<Output = Result<T, Error>>,
    ) -> Option<T> {
        match tokio::time::timeout(self.deadline, read).await {
            Ok(Ok(read)) => Some(read),
            Ok(Err(error)) => {
                tracing::warn!(
                    error = %litellm_error::Report::new(&error),
                    lookup,
                    "an auth object was not read from the database"
                );
                None
            }
            Err(_) => {
                tracing::warn!(
                    lookup,
                    deadline = ?self.deadline,
                    "the database did not answer an auth read in time"
                );
                None
            }
        }
    }
}

/// What the store read of the tags a request names.
pub enum TagsRead {
    /// The row of every name that has one, under its name.
    Rows(BTreeMap<String, TagEntry>),
    /// The database did not give the rows the cache lacks, which is not the same as no rows.
    Unread,
}

impl AuthStore {
    /// The store over `database`, read as the Python proxy reads it.
    pub fn new(cache: Arc<AuthCache>, database: Database) -> Self {
        let keys = KeyDatabase::new(
            Arc::new(KeyRepository::new(database.clone())),
            Arc::new(ObjectPermissionRepository::new(database)),
        );
        Self {
            cache,
            keys,
            tags: None,
        }
    }

    pub fn with_tags(self, tags: Tags) -> Self {
        Self {
            tags: Some(tags),
            ..self
        }
    }

    /// The key the cache holds for `hash`. A cache that fails and an entry that does not decode
    /// are both a miss, as they are to `UserApiKeyCache`.
    pub async fn cached(&self, hash: &KeyHash) -> Option<KeyEntry> {
        decoded(&self.read(&object(hash)).await?)
    }

    async fn read(&self, object: &AuthObject) -> Option<PyValue> {
        self.cache
            .get(None, object)
            .await
            .inspect_err(|error| {
                tracing::warn!(
                    error = %litellm_error::Report::new(error),
                    key = object.key(),
                    "an object was not read from the auth cache"
                );
            })
            .ok()
            .flatten()
    }

    /// Cached for `ttl`, or for the cache's own TTL, as `get_management_object_ttl` names
    /// `default_in_memory_ttl`.
    async fn write(&self, object: &AuthObject, value: PyValue, ttl: Option<Duration>) {
        if let Err(error) = self.cache.set(None, object, value, ttl).await {
            tracing::warn!(
                error = %litellm_error::Report::new(&error),
                key = object.key(),
                "an object was not cached"
            );
        }
    }

    /// The key the database holds for `hash`, cached. A key the cache did not take is returned
    /// all the same.
    pub async fn loaded(&self, hash: &KeyHash) -> Result<Option<KeyEntry>, Error> {
        let Some(key) = Box::pin(self.keys.read(hash, Side::Read)).await? else {
            return Ok(None);
        };
        self.write(&object(hash), key.clone().into_value(), None)
            .await;
        Ok(Some(key))
    }

    /// `read_tag_objects_batch`: the cached row of each of `names`, and for the names the cache
    /// lacks the database's rows, read in one query and cached. `None` without the tag reads.
    ///
    /// A name the tag names leave out has no row, so a request that names such a tag costs no
    /// database read. A name with no row is never cached, as Python caches none.
    pub async fn tags(&self, names: &[String]) -> Option<TagsRead> {
        let tags = self.tags.as_ref()?;
        let mut rows = BTreeMap::new();
        let mut missed = Vec::new();
        for name in names {
            let cached = self.read(&AuthObject::Tag(name.clone())).await;
            match cached.as_ref().and_then(decoded::<TagEntry>) {
                Some(tag) => {
                    rows.insert(name.clone(), tag);
                }
                None => missed.push(name.clone()),
            }
        }
        if missed.is_empty() {
            return Some(TagsRead::Rows(rows));
        }
        let unread: Vec<String> = match self.tag_names(tags).await {
            TagNames::Listed(listed) => missed
                .into_iter()
                .filter(|name| listed.contains(name))
                .collect(),
            TagNames::Unusable => missed,
        };
        let Some(read) = tags.bounded("tag", tags.database.tags(&unread)).await else {
            return Some(TagsRead::Unread);
        };
        for tag in read {
            let object = AuthObject::Tag(tag.tag_name.clone());
            self.write(&object, tag.clone().into_value(), None).await;
            rows.insert(tag.tag_name.clone(), tag);
        }
        Some(TagsRead::Rows(rows))
    }

    /// `_load_tag_registry`: the name of every tag that has a row, cached whole and loaded by one
    /// request at a time. Unusable when there are more than the cache holds or the database did
    /// not list them in time, which the cache remembers too, so every tag is read by its name
    /// until that expires.
    async fn tag_names(&self, tags: &Tags) -> TagNames {
        let object = AuthObject::TagRegistry;
        let cached = async || {
            let cached = self.read(&object).await;
            cached.as_ref().and_then(decoded::<TagNames>)
        };
        if let Some(names) = cached().await {
            return names;
        }
        let _loading = match tags.loading.try_lock() {
            Ok(loading) => loading,
            Err(_) => {
                let loading = tags.loading.lock().await;
                if let Some(names) = cached().await {
                    return names;
                }
                loading
            }
        };
        let limit = i64::try_from(TAG_NAMES_MAX + 1).unwrap_or(i64::MAX);
        let listing = tags.database.names(limit);
        let (names, ttl) = match tags.bounded("tag_registry", listing).await {
            Some(names) if names.len() > TAG_NAMES_MAX => (TagNames::Unusable, None),
            Some(names) => (TagNames::Listed(names), None),
            None => (TagNames::Unusable, Some(TAG_NAMES_ERROR_TTL)),
        };
        self.write(&object, names.clone().into_value(), ttl).await;
        names
    }

    /// `_resize_the_auth_cache` on a reload: `entries` in each partition from the next write on,
    /// with the TTL startup set kept.
    pub(crate) fn resize(&self, entries: usize) {
        self.cache.reconfigure(Settings {
            memory_entries: entries,
            ..self.cache.settings()
        });
    }
}

/// An entry that does not decode is a miss, as it is to `UserApiKeyCache`.
fn decoded<T: FromValue>(value: &PyValue) -> Option<T> {
    T::from_value(value)
        .inspect_err(|error| {
            tracing::warn!(
                error = %litellm_error::Report::new(error),
                "a cached object does not decode and is read as a miss"
            );
        })
        .ok()
}

fn object(hash: &KeyHash) -> AuthObject {
    AuthObject::Key(hash.as_str().to_owned())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use rstest::rstest;

    use super::*;
    use crate::host::auth::keys::{self, Held};

    const ROWS: &str = r#"INSERT INTO "LiteLLM_TagTable" (tag_name, spend) VALUES
        ('tagged', 3), ('tagged-too', 4)"#;
    const A_LATER_TAG: &str =
        r#"INSERT INTO "LiteLLM_TagTable" (tag_name, spend) VALUES ('tagged-later', 5)"#;
    const AS_MANY_TAGS_AS_THE_CACHE_HOLDS: &str = r#"INSERT INTO "LiteLLM_TagTable" (tag_name, spend)
        SELECT 'many-' || n, 0 FROM generate_series(1, 4998) n"#;
    const NO_ROWS: &str = r#"DELETE FROM "LiteLLM_TagTable""#;
    /// What the tag repository names the query that lists the tag names, and the one that reads
    /// rows by name.
    const LISTING: &str = "find_many";
    const BATCH: &str = "get_tag_objects_batch";

    fn over(cache: Arc<AuthCache>, database: Database) -> AuthStore {
        let tags = Tags::new(database.clone(), Duration::from_millis(500));
        AuthStore::new(cache, database).with_tags(tags)
    }

    async fn stored() -> (AuthStore, Held) {
        let held = Held::start().await;
        held.execute(ROWS).await;
        (over(keys::memory_cache(), held.database()), held)
    }

    /// The store of [`stored`] over a cache whose clock reads the seconds the counter holds.
    async fn stored_at() -> (AuthStore, Held, Arc<AtomicU64>) {
        let held = Held::start().await;
        held.execute(ROWS).await;
        let seconds = Arc::new(AtomicU64::new(0));
        let now = seconds.clone();
        let cache = AuthCache::with_clock(
            None,
            Settings::default(),
            Arc::new(move || Duration::from_secs(now.load(Ordering::SeqCst))),
        );
        (over(Arc::new(cache), held.database()), held, seconds)
    }

    /// The spend of each row `store` reads for `names`, or an error when the database did not
    /// give the rows.
    async fn spends(store: &AuthStore, names: &[&str]) -> Result<Vec<(String, f64)>, ()> {
        let names: Vec<String> = names.iter().map(|&name| name.to_owned()).collect();
        match store.tags(&names).await.unwrap() {
            TagsRead::Rows(rows) => Ok(rows
                .into_iter()
                .map(|(name, tag)| (name, tag.spend))
                .collect()),
            TagsRead::Unread => Err(()),
        }
    }

    fn rows(spends: &[(&str, f64)]) -> Result<Vec<(String, f64)>, ()> {
        Ok(spends
            .iter()
            .map(|&(name, spend)| (name.to_owned(), spend))
            .collect())
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn the_names_the_cache_lacks_are_read_in_one_query_and_a_name_with_no_row_in_none() {
        let (store, held) = stored().await;

        let read = spends(&store, &["tagged", "untagged", "tagged-too"]).await;
        let of_no_row = spends(&store, &["untagged"]).await;

        assert_eq!(
            (read, of_no_row, held.queries(LISTING), held.queries(BATCH)),
            (
                rows(&[("tagged", 3.0), ("tagged-too", 4.0)]),
                rows(&[]),
                1,
                1
            )
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_request_that_names_no_tag_reads_nothing() {
        let (store, held) = stored().await;

        assert_eq!(
            (spends(&store, &[]).await, held.queries(LISTING)),
            (rows(&[]), 0)
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_row_and_the_tag_names_are_cached_once_read() {
        let (store, held) = stored().await;

        let from_database = spends(&store, &["tagged"]).await;
        held.execute(NO_ROWS).await;
        held.execute(A_LATER_TAG).await;

        assert_eq!(
            (
                from_database,
                spends(&store, &["tagged", "tagged-later"]).await,
                held.queries(LISTING),
                held.queries(BATCH)
            ),
            (rows(&[("tagged", 3.0)]), rows(&[("tagged", 3.0)]), 1, 1)
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn requests_that_arrive_together_list_the_tag_names_once() {
        let (store, held) = stored().await;

        let read = tokio::join!(
            spends(&store, &["tagged"]),
            spends(&store, &["tagged-too"]),
            spends(&store, &["untagged"])
        );

        assert_eq!(
            (read, held.queries(LISTING)),
            (
                (
                    rows(&[("tagged", 3.0)]),
                    rows(&[("tagged-too", 4.0)]),
                    rows(&[])
                ),
                1
            )
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn as_many_tag_names_as_the_cache_holds_still_spare_the_others_a_read() {
        let (store, held) = stored().await;
        held.execute(AS_MANY_TAGS_AS_THE_CACHE_HOLDS).await;

        assert_eq!(
            (
                spends(&store, &["tagged"]).await,
                spends(&store, &["untagged"]).await,
                held.queries(BATCH)
            ),
            (rows(&[("tagged", 3.0)]), rows(&[]), 1)
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn more_tag_names_than_the_cache_holds_read_every_name_and_are_not_listed_again() {
        let (store, held, seconds) = stored_at().await;
        held.execute(AS_MANY_TAGS_AS_THE_CACHE_HOLDS).await;
        held.execute(A_LATER_TAG).await;

        let by_name = spends(&store, &["tagged", "untagged"]).await;
        held.execute(NO_ROWS).await;
        seconds.store(31, Ordering::SeqCst);

        assert_eq!(
            (
                by_name,
                spends(&store, &["untagged"]).await,
                held.queries(LISTING),
                held.queries(BATCH)
            ),
            (rows(&[("tagged", 3.0)]), rows(&[]), 1, 2)
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_database_that_fails_is_unread_tags_and_never_missing_ones() {
        let store = over(keys::memory_cache(), keys::unreachable());

        assert_eq!(spends(&store, &["tagged"]).await, Err(()));
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn tag_names_that_were_not_listed_in_time_are_listed_again_only_after_thirty_seconds() {
        let (store, held, seconds) = stored_at().await;
        let stalled = held.locking("LiteLLM_TagTable").await;

        let while_stalled = spends(&store, &["tagged"]).await;
        stalled.rollback().await.unwrap();
        seconds.store(29, Ordering::SeqCst);
        let by_name = spends(&store, &["tagged"]).await;
        let listings_within_thirty_seconds = held.queries(LISTING);
        seconds.store(31, Ordering::SeqCst);
        let after = spends(&store, &["untagged"]).await;

        assert_eq!(
            (
                while_stalled,
                by_name,
                listings_within_thirty_seconds,
                after,
                held.queries(LISTING),
                held.queries(BATCH)
            ),
            (Err(()), rows(&[("tagged", 3.0)]), 0, rows(&[]), 1, 1)
        );
    }
}
