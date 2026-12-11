// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use lance::{Dataset, dataset::refs};

use crate::table::merge::lsm::ShardWriterCache;
use crate::{Error, error::Result, utils::background_cache::BackgroundCache};

/// A wrapper around a [Dataset] that provides consistency checks.
///
/// This can be cloned cheaply. Callers get an [`Arc<Dataset>`] from [`get()`](Self::get)
/// and call [`update()`](Self::update) after writes to store the new version.
#[derive(Debug, Clone)]
pub struct DatasetConsistencyWrapper {
    state: Arc<Mutex<DatasetState>>,
    consistency: ConsistencyMode,
    /// The single RTE `ShardWriter` for this dataset, co-located so it is
    /// cached for the session and shares the dataset's lifecycle. A dataset
    /// writes to one shard at a time. Shared by `Arc` across clones.
    shard_writer: Arc<ShardWriterCache>,
}

/// The current dataset and whether it is pinned to a specific version.
#[derive(Debug, Clone)]
struct DatasetState {
    dataset: Arc<Dataset>,
    /// `Some(version)` = pinned to a specific version (time travel),
    /// `None` = tracking latest.
    pinned_version: Option<u64>,
    /// Whether the pin is an internal query snapshot rather than user-visible
    /// time travel. Query snapshots remain read-only but preserve RTE read
    /// semantics.
    query_snapshot: bool,
}

#[derive(Debug, Clone)]
enum ConsistencyMode {
    /// Only update table state when explicitly asked.
    Lazy,
    /// Always check for a new version on every read.
    Strong,
    /// Periodically check for new version in the background. If the table is being
    /// regularly accessed, refresh will happen in the background. If the table is idle for a while,
    /// the next access will trigger a refresh before returning the dataset.
    ///
    /// read_consistency_interval = TTL
    /// refresh_window = min(3s, TTL/4)
    ///
    /// | t < TTL - refresh_window | t < TTL                           | t >= TTL            |
    /// |  Return value            | Background refresh & return value |  synchronous refresh |
    Eventual(BackgroundCache<Arc<Dataset>, Error>),
}

impl DatasetConsistencyWrapper {
    /// Create a new wrapper in the latest version mode.
    pub fn new_latest(dataset: Dataset, read_consistency_interval: Option<Duration>) -> Self {
        let dataset = Arc::new(dataset);
        let consistency = match read_consistency_interval {
            Some(d) if d == Duration::ZERO => ConsistencyMode::Strong,
            Some(d) => {
                let refresh_window = std::cmp::min(std::time::Duration::from_secs(3), d / 4);
                let cache = BackgroundCache::new(d, refresh_window).with_order(by_manifest_version);
                cache.seed(dataset.clone());
                ConsistencyMode::Eventual(cache)
            }
            None => ConsistencyMode::Lazy,
        };
        Self {
            state: Arc::new(Mutex::new(DatasetState {
                dataset,
                pinned_version: None,
                query_snapshot: false,
            })),
            consistency,
            shard_writer: Arc::new(ShardWriterCache::default()),
        }
    }

    /// Create a new wrapper pinned to the dataset's current version.
    ///
    /// `dataset` must already be checked out at the desired version; this pins
    /// to `dataset.version()` without re-resolving. The wrapper is read-only
    /// (time-travel) until [`as_latest`](Self::as_latest) re-attaches it to the
    /// latest version.
    pub fn new_time_travel(dataset: Dataset, read_consistency_interval: Option<Duration>) -> Self {
        let version = dataset.version().version;
        let wrapper = Self::new_latest(dataset, read_consistency_interval);
        wrapper
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pinned_version = Some(version);
        wrapper
    }

    /// Create an independent read-only wrapper pinned to the current dataset
    /// while retaining this wrapper's live RTE read context.
    pub async fn new_query_snapshot(&self) -> Result<Self> {
        // Apply the configured consistency policy before taking the snapshot.
        // The returned dataset is intentionally discarded: a checkout may race
        // after this await, so the dataset and its pin provenance must instead
        // be cloned together from one authoritative state sample below.
        self.get().await?;

        let (dataset, query_snapshot) = {
            let state = self.state.lock()?;
            // Preserve user time travel so the RTE safety guard still sees
            // it. Latest and already-internal snapshots remain internal pins.
            (
                state.dataset.clone(),
                state.query_snapshot || state.pinned_version.is_none(),
            )
        };
        let version = dataset.version().version;
        Ok(Self {
            state: Arc::new(Mutex::new(DatasetState {
                dataset,
                pinned_version: Some(version),
                query_snapshot,
            })),
            consistency: ConsistencyMode::Lazy,
            shard_writer: self.shard_writer.clone(),
        })
    }

    /// The RTE `ShardWriter` cache co-located with this dataset.
    pub(crate) fn shard_writer(&self) -> &Arc<ShardWriterCache> {
        &self.shard_writer
    }

    /// Get the current dataset.
    ///
    /// Behavior depends on the consistency mode:
    /// - **Lazy** (`None`): returns the cached dataset immediately.
    /// - **Strong** (`Some(ZERO)`): checks for a new version before returning.
    /// - **Eventual** (`Some(d)` where `d > 0`): returns a cached value immediately
    ///   while refreshing in the background when the TTL expires.
    ///
    /// If pinned to a specific version (time travel), always returns the
    /// pinned dataset regardless of consistency mode.
    pub async fn get(&self) -> Result<Arc<Dataset>> {
        {
            let state = self.state.lock()?;
            if state.pinned_version.is_some() {
                return Ok(state.dataset.clone());
            }
        }

        match &self.consistency {
            ConsistencyMode::Eventual(bg_cache) => {
                if let Some(dataset) = bg_cache.try_get() {
                    return Ok(dataset);
                }
                let state = self.state.clone();
                bg_cache
                    .get(move || refresh_latest(state))
                    .await
                    .map_err(unwrap_shared_error)
            }
            ConsistencyMode::Strong => refresh_latest(self.state.clone()).await,
            ConsistencyMode::Lazy => {
                let state = self.state.lock()?;
                Ok(state.dataset.clone())
            }
        }
    }

    /// Store a new dataset version after a write operation.
    ///
    /// Only stores the dataset if its version is at least as new as the current one.
    /// Same-version updates are accepted for operations like manifest path migration
    /// that modify the dataset without creating a new version.
    /// If the wrapper has since transitioned to time-travel mode (e.g. via a
    /// concurrent [`as_time_travel`](Self::as_time_travel) call), the update
    /// is silently ignored — the write already committed to storage.
    ///
    /// Under Eventual consistency the update INVALIDATES the background cache,
    /// as upstream does, so the next read probes `_versions/` and sees any
    /// commit another handle made after this write. It must not re-seed: the
    /// committed dataset is "latest" only as of this handle's own commit, and
    /// a re-seed would serve it for a whole interval, hiding later external
    /// commits from every unrefreshed read (knowdb #1174 reclaim-C class).
    /// Only `reload()` re-seeds, because it has just LISTed `_versions/`.
    pub fn update(&self, dataset: Dataset) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.pinned_version.is_some() {
            // A concurrent as_time_travel() beat us here. The write succeeded
            // in storage, but since we're now pinned we don't advance the
            // cached pointer.
            return;
        }
        if dataset.manifest().version >= state.dataset.manifest().version {
            state.dataset = Arc::new(dataset);
        }
        drop(state);
        if let ConsistencyMode::Eventual(bg_cache) = &self.consistency {
            bg_cache.invalidate();
        }
    }

    /// Checkout a branch and track its HEAD for new versions.
    pub async fn as_branch(&self, branch: impl Into<String>) -> Result<()> {
        let branch = branch.into();
        let dataset = { self.state.lock()?.dataset.clone() };
        let new_dataset = dataset.checkout_branch(&branch).await?;

        let mut state = self.state.lock()?;
        state.dataset = Arc::new(new_dataset);
        state.pinned_version = None;
        state.query_snapshot = false;
        drop(state);
        if let ConsistencyMode::Eventual(bg_cache) = &self.consistency {
            bg_cache.invalidate();
        }
        Ok(())
    }

    /// Check that the dataset is in a mutable mode (Latest).
    pub fn ensure_mutable(&self) -> Result<()> {
        let state = self.state.lock()?;
        if state.pinned_version.is_some() {
            Err(crate::Error::InvalidInput {
                message: "table cannot be modified when a specific version is checked out"
                    .to_string(),
            })
        } else {
            Ok(())
        }
    }

    /// The branch this wrapper is currently tracking, or `None` for `main`.
    pub fn current_branch(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dataset
            .manifest()
            .branch
            .clone()
    }

    /// Returns the version, if in time travel mode, or None otherwise.
    pub fn time_travel_version(&self) -> Option<u64> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (!state.query_snapshot)
            .then_some(state.pinned_version)
            .flatten()
    }

    /// Convert into a wrapper in latest version mode.
    pub async fn as_latest(&self) -> Result<()> {
        let dataset = {
            let state = self.state.lock()?;
            if state.pinned_version.is_none() {
                return Ok(());
            }
            state.dataset.clone()
        };

        let latest_version = dataset.latest_version_id().await?;
        let new_dataset = dataset.checkout_version(latest_version).await?;

        let mut state = self.state.lock()?;
        if state.pinned_version.is_some() {
            state.dataset = Arc::new(new_dataset);
            state.pinned_version = None;
            state.query_snapshot = false;
        }
        drop(state);
        if let ConsistencyMode::Eventual(bg_cache) = &self.consistency {
            bg_cache.invalidate();
        }
        Ok(())
    }

    pub async fn as_time_travel(&self, target_version: impl Into<refs::Ref>) -> Result<()> {
        let target_ref = target_version.into();

        let (should_checkout, dataset) = {
            let state = self.state.lock()?;
            let should = match state.pinned_version {
                None => true,
                Some(version) => match &target_ref {
                    refs::Ref::Version(_, Some(target_ver)) => version != *target_ver,
                    refs::Ref::Version(_, None) => true,
                    refs::Ref::VersionNumber(target_ver) => version != *target_ver,
                    refs::Ref::Tag(_) => true,
                },
            };
            (should, state.dataset.clone())
        };

        if !should_checkout {
            return Ok(());
        }

        let new_dataset = dataset.checkout_version(target_ref).await?;
        let version_value = new_dataset.version().version;

        let mut state = self.state.lock()?;
        state.dataset = Arc::new(new_dataset);
        state.pinned_version = Some(version_value);
        state.query_snapshot = false;
        Ok(())
    }

    pub async fn reload(&self) -> Result<()> {
        let (dataset, pinned_version) = {
            let state = self.state.lock()?;
            (state.dataset.clone(), state.pinned_version)
        };

        match pinned_version {
            None => {
                let refreshed = refresh_latest(self.state.clone()).await?;
                if let ConsistencyMode::Eventual(bg_cache) = &self.consistency {
                    // knowdb #1174 reclaim-C: re-seed the cache with the
                    // dataset this reload just resolved (latest as of now),
                    // instead of invalidating it and making the next read
                    // probe `_versions/` a second time. Only when the state
                    // still holds that very dataset: if a concurrent write,
                    // branch switch or pin replaced it, fall back to the old
                    // invalidate. Under the state lock (see `update`).
                    let state = self.state.lock()?;
                    if state.pinned_version.is_none() && Arc::ptr_eq(&state.dataset, &refreshed) {
                        bg_cache.reseed(refreshed);
                    } else {
                        bg_cache.invalidate();
                    }
                }
            }
            Some(version) => {
                if dataset.version().version == version {
                    return Ok(());
                }

                let new_dataset = dataset.checkout_version(version).await?;

                let mut state = self.state.lock()?;
                if state.pinned_version == Some(version) {
                    state.dataset = Arc::new(new_dataset);
                }
            }
        }

        Ok(())
    }
}

/// The Eventual cache's order: the newer manifest version wins a re-seed race.
fn by_manifest_version(a: &Arc<Dataset>, b: &Arc<Dataset>) -> std::cmp::Ordering {
    a.manifest().version.cmp(&b.manifest().version)
}

async fn refresh_latest(state: Arc<Mutex<DatasetState>>) -> Result<Arc<Dataset>> {
    let dataset = { state.lock()?.dataset.clone() };

    let mut ds = (*dataset).clone();
    ds.checkout_latest().await?;
    let new_arc = Arc::new(ds);

    {
        let mut state = state.lock()?;
        if state.pinned_version.is_none()
            && new_arc.manifest().version >= state.dataset.manifest().version
        {
            state.dataset = new_arc.clone();
        }
    }

    Ok(new_arc)
}

fn unwrap_shared_error(arc: Arc<Error>) -> Error {
    match Arc::try_unwrap(arc) {
        Ok(err) => err,
        Err(arc) => Error::Runtime {
            message: arc.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use lance::{
        dataset::{WriteMode, WriteParams},
        io::ObjectStoreParams,
    };

    use super::*;

    use crate::{
        connect, io::object_store::io_tracking::IoStatsHolder, table::WriteOptions,
        utils::background_cache::clock,
    };

    async fn create_test_dataset(uri: &str) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap()
    }

    async fn append_to_dataset(uri: &str) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![4, 5, 6]))],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn test_get_returns_dataset() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;
        let version = ds.version().version;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        let ds1 = wrapper.get().await.unwrap();
        let ds2 = wrapper.get().await.unwrap();

        assert_eq!(ds1.version().version, version);
        assert_eq!(ds2.version().version, version);

        // Arc<Dataset> is independent — not borrowing from wrapper
        drop(wrapper);
        assert_eq!(ds1.version().version, version);
    }

    #[tokio::test]
    async fn test_update_stores_newer_version() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds_v1 = create_test_dataset(uri).await;
        assert_eq!(ds_v1.version().version, 1);

        let wrapper = DatasetConsistencyWrapper::new_latest(ds_v1, None);

        let ds_v2 = append_to_dataset(uri).await;
        assert_eq!(ds_v2.version().version, 2);

        wrapper.update(ds_v2);

        let ds = wrapper.get().await.unwrap();
        assert_eq!(ds.version().version, 2);
    }

    #[tokio::test]
    async fn test_update_ignores_older_version() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds_v1 = create_test_dataset(uri).await;
        let ds_v2 = append_to_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds_v2, None);
        wrapper.update(ds_v1);

        let ds = wrapper.get().await.unwrap();
        assert_eq!(ds.version().version, 2);
    }

    #[tokio::test]
    async fn test_ensure_mutable_allows_latest() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        assert!(wrapper.ensure_mutable().is_ok());
    }

    #[tokio::test]
    async fn test_ensure_mutable_rejects_time_travel() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        wrapper.as_time_travel(1u64).await.unwrap();

        assert!(wrapper.ensure_mutable().is_err());
    }

    #[tokio::test]
    async fn test_time_travel_version() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        assert_eq!(wrapper.time_travel_version(), None);

        wrapper.as_time_travel(1u64).await.unwrap();
        assert_eq!(wrapper.time_travel_version(), Some(1));
    }

    #[tokio::test]
    async fn test_query_snapshot_samples_dataset_and_pin_together() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        wrapper.as_time_travel(1u64).await.unwrap();
        let stale_time_travel_dataset = wrapper.get().await.unwrap();

        append_to_dataset(uri).await;
        wrapper.as_latest().await.unwrap();

        let snapshot = wrapper.new_query_snapshot().await.unwrap();
        let snapshot_dataset = snapshot.get().await.unwrap();
        assert_eq!(snapshot_dataset.version().version, 2);
        assert_ne!(
            snapshot_dataset.version().version,
            stale_time_travel_dataset.version().version
        );
        assert_eq!(snapshot.time_travel_version(), None);
    }

    #[tokio::test]
    async fn test_as_latest_from_time_travel() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        wrapper.as_time_travel(1u64).await.unwrap();
        assert!(wrapper.ensure_mutable().is_err());

        wrapper.as_latest().await.unwrap();
        assert!(wrapper.ensure_mutable().is_ok());
        assert_eq!(wrapper.time_travel_version(), None);
    }

    #[tokio::test]
    async fn test_lazy_consistency_never_refreshes() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        let v1 = wrapper.get().await.unwrap().version().version;

        // External write
        append_to_dataset(uri).await;

        // Lazy consistency should not pick up external write
        let v_after = wrapper.get().await.unwrap().version().version;
        assert_eq!(v1, v_after);
    }

    #[tokio::test]
    async fn test_strong_consistency_always_refreshes() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, Some(Duration::ZERO));
        let v1 = wrapper.get().await.unwrap().version().version;

        // External write
        append_to_dataset(uri).await;

        // Strong consistency should pick up external write
        let v_after = wrapper.get().await.unwrap().version().version;
        assert_eq!(v_after, v1 + 1);
    }

    #[tokio::test]
    async fn test_eventual_consistency_background_refresh() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, Some(Duration::from_millis(200)));

        // Freeze `cached_at` on the mock clock so a slow external write below can't
        // expire the TTL before the explicit advance_by() does (flake on loaded CI).
        clock::pin();

        // Populate the cache
        let v1 = wrapper.get().await.unwrap().version().version;
        assert_eq!(v1, 1);

        // External write
        append_to_dataset(uri).await;

        // Should return cached value immediately (within TTL), regardless of how
        // long the external write above took on a slow CI runner.
        let v_cached = wrapper.get().await.unwrap().version().version;
        assert_eq!(v_cached, 1);

        // Advance the mock clock past the TTL so the next get() triggers a refresh.
        clock::advance_by(Duration::from_millis(300));
        let v_after = wrapper.get().await.unwrap().version().version;
        assert_eq!(v_after, 2);
    }

    #[tokio::test]
    async fn test_eventual_consistency_update_invalidates_cache() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds_v1 = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds_v1, Some(Duration::from_secs(60)));

        // Simulate a write that produces v2
        let ds_v2 = append_to_dataset(uri).await;
        wrapper.update(ds_v2);

        // get() should return v2 immediately (update invalidated the bg_cache,
        // and the mutex state was updated)
        let v = wrapper.get().await.unwrap().version().version;
        assert_eq!(v, 2);
    }

    #[tokio::test]
    async fn test_iops_open_strong_consistency() {
        let db = connect("memory://")
            .read_consistency_interval(Duration::ZERO)
            .execute()
            .await
            .expect("Failed to connect to database");
        let io_stats = IoStatsHolder::default();

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        let table = db
            .create_empty_table("test", schema)
            .write_options(WriteOptions {
                lance_write_params: Some(WriteParams {
                    store_params: Some(lance::io::ObjectStoreParams {
                        object_store_wrapper: Some(Arc::new(io_stats.clone())),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
            })
            .execute()
            .await
            .unwrap();

        io_stats.incremental_stats();

        // We should only need 1 read IOP to check the schema: looking for the
        // latest version.
        table.schema().await.unwrap();
        let stats = io_stats.incremental_stats();
        assert_eq!(stats.read_iops, 1);
    }

    /// Regression test: a write that races with as_time_travel() must not panic.
    ///
    /// Sequence: ensure_mutable() passes → as_time_travel() completes → write
    /// calls update().  Previously the assert!() in update() would fire.
    #[tokio::test]
    async fn test_update_after_concurrent_time_travel_does_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds_v1 = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds_v1, None);

        // Simulate: as_time_travel() completes just before the write's update().
        wrapper.as_time_travel(1u64).await.unwrap();
        assert_eq!(wrapper.time_travel_version(), Some(1));

        // The write already committed to storage; now it calls update().
        // This must not panic, and the wrapper must stay pinned.
        let ds_v2 = append_to_dataset(uri).await;
        wrapper.update(ds_v2);

        let ds = wrapper.get().await.unwrap();
        assert_eq!(ds.version().version, 1);
    }

    /// Regression test: before the fix, the reload fast-path (no version change)
    /// did not reset `last_consistency_check`, causing a list call on every
    /// subsequent query once the interval expired.
    #[tokio::test]
    async fn test_reload_resets_consistency_timer() {
        let db = connect("memory://")
            .read_consistency_interval(Duration::from_secs(1))
            .execute()
            .await
            .unwrap();
        let io_stats = IoStatsHolder::default();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let table = db
            .create_empty_table("test", schema)
            .write_options(WriteOptions {
                lance_write_params: Some(WriteParams {
                    store_params: Some(ObjectStoreParams {
                        object_store_wrapper: Some(Arc::new(io_stats.clone())),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
            })
            .execute()
            .await
            .unwrap();

        let start = Instant::now();
        io_stats.incremental_stats(); // reset

        // Step 1: within interval — no list
        table.schema().await.unwrap();
        let s = io_stats.incremental_stats();
        assert_eq!(s.read_iops, 0, "step 1, elapsed={:?}", start.elapsed());

        // Step 2: still within interval — no list
        table.schema().await.unwrap();
        let s = io_stats.incremental_stats();
        assert_eq!(s.read_iops, 0, "step 2, elapsed={:?}", start.elapsed());

        // Step 3: sleep past the 1s boundary
        tokio::time::sleep(Duration::from_secs(1)).await;

        // Step 4: interval expired — exactly 1 list, timer resets
        table.schema().await.unwrap();
        let s = io_stats.incremental_stats();
        assert_eq!(s.read_iops, 1, "step 4, elapsed={:?}", start.elapsed());

        // Step 5: 10 more calls — timer just reset, no lists (THIS is the regression test).
        for _ in 0..10 {
            table.schema().await.unwrap();
        }
        let s = io_stats.incremental_stats();
        assert_eq!(s.read_iops, 0, "step 5, elapsed={:?}", start.elapsed());
    }

    /// Requests a table made on its `_versions/` directory, split by kind.
    /// A manifest GET is not a probe: it is paid only when the version moved.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    struct VersionsRequests {
        lists: u64,
        heads: u64,
        other_gets: u64,
        manifest_gets: u64,
    }

    impl VersionsRequests {
        /// Requests spent finding the latest version (LIST, HEAD, hint GET).
        fn probes(&self) -> u64 {
            self.lists + self.heads + self.other_gets
        }
    }

    /// An object-store wrapper counting `_versions/` requests (knowdb #1174).
    #[derive(Debug, Default, Clone)]
    struct VersionsRequestCounter(Arc<Mutex<VersionsRequests>>);

    impl VersionsRequestCounter {
        fn take(&self) -> VersionsRequests {
            std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
        }
    }

    impl lance::io::WrappingObjectStore for VersionsRequestCounter {
        fn wrap(
            &self,
            _store_prefix: &str,
            target: Arc<dyn object_store::ObjectStore>,
        ) -> Arc<dyn object_store::ObjectStore> {
            Arc::new(VersionsCountingStore {
                target,
                counts: self.0.clone(),
            })
        }

        /// `None`: no pushed-down listing may walk past the counter.
        fn wrap_paginated(
            &self,
            _store_prefix: &str,
            _original: Arc<dyn object_store::list::PaginatedListStore>,
        ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
            None
        }
    }

    #[derive(Debug)]
    struct VersionsCountingStore {
        target: Arc<dyn object_store::ObjectStore>,
        counts: Arc<Mutex<VersionsRequests>>,
    }

    impl std::fmt::Display for VersionsCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "VersionsCountingStore({})", self.target)
        }
    }

    impl VersionsCountingStore {
        fn note(&self, path: Option<&object_store::path::Path>, bump: fn(&mut VersionsRequests)) {
            if path.is_some_and(|p| p.as_ref().contains("_versions")) {
                bump(&mut self.counts.lock().unwrap_or_else(|e| e.into_inner()));
            }
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for VersionsCountingStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            bytes: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.target.put_opts(location, bytes, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.target.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if options.head {
                self.note(Some(location), |c| c.heads += 1);
            } else if location.as_ref().ends_with(".manifest") {
                self.note(Some(location), |c| c.manifest_gets += 1);
            } else {
                self.note(Some(location), |c| c.other_gets += 1);
            }
            self.target.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.target.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.note(prefix, |c| c.lists += 1);
            self.target.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&object_store::path::Path>,
            offset: &object_store::path::Path,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.note(prefix, |c| c.lists += 1);
            self.target.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.note(prefix, |c| c.lists += 1);
            self.target.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.target.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::RenameOptions,
        ) -> object_store::Result<()> {
            self.target.rename_opts(from, to, options).await
        }
    }

    /// An Eventual-consistency table (60 s interval, so no TTL lapse can land
    /// inside a step) whose `_versions/` requests are counted.
    async fn counted_eventual_table() -> (crate::Connection, crate::Table, VersionsRequestCounter) {
        counted_eventual_table_at("memory://").await
    }

    async fn counted_eventual_table_at(
        uri: &str,
    ) -> (crate::Connection, crate::Table, VersionsRequestCounter) {
        let db = connect(uri)
            .read_consistency_interval(Duration::from_secs(60))
            .execute()
            .await
            .expect("connect");
        let counter = VersionsRequestCounter::default();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let table = db
            .create_empty_table("t1174", schema)
            .write_options(WriteOptions {
                lance_write_params: Some(WriteParams {
                    store_params: Some(ObjectStoreParams {
                        object_store_wrapper: Some(Arc::new(counter.clone())),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
            })
            .execute()
            .await
            .expect("create table");
        (db, table, counter)
    }

    fn one_row_batch(id: i32) -> Box<dyn arrow_array::RecordBatchReader + Send> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![id]))])
                .expect("batch");
        Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema))
    }

    async fn query_rows(table: &crate::Table) -> usize {
        use crate::query::ExecutableQuery;
        use futures::TryStreamExt;
        let batches: Vec<RecordBatch> = table
            .query()
            .execute()
            .await
            .expect("query")
            .try_collect()
            .await
            .expect("collect");
        batches.iter().map(|b| b.num_rows()).sum()
    }

    /// knowdb #1174 reclaim-C: `checkout_latest()` then one read costs ONE
    /// latest-version probe. Before the fix `reload()` invalidated the
    /// Eventual cache, so the read's `get()` probed again (2).
    #[tokio::test]
    async fn test_checkout_latest_then_query_probes_versions_once_1174() {
        let (_db, table, counter) = counted_eventual_table().await;
        table.add(one_row_batch(1)).execute().await.expect("add");
        counter.take();

        table.checkout_latest().await.expect("checkout_latest");
        assert_eq!(query_rows(&table).await, 1);
        let seen = counter.take();
        assert_eq!(seen.probes(), 1, "checkout_latest + query: {seen:?}");
    }

    /// knowdb #1174 PERF-R2-2: `version()` straight after `checkout_latest()`
    /// is answered from the dataset the checkout just seeded.
    #[tokio::test]
    async fn test_checkout_latest_then_version_probes_versions_once_1174() {
        let (_db, table, counter) = counted_eventual_table().await;
        table.add(one_row_batch(1)).execute().await.expect("add");
        counter.take();

        table.checkout_latest().await.expect("checkout_latest");
        let version = table.version().await.expect("version");
        let seen = counter.take();
        assert_eq!(version, 2);
        assert_eq!(seen.probes(), 1, "checkout_latest + version: {seen:?}");
    }

    /// knowdb #1174 reclaim-C: a write's `update()` INVALIDATES the cache (as
    /// upstream does; the re-seed-on-update saving was given up so an own
    /// write never hides a later external commit, see
    /// `test_own_write_does_not_hide_a_later_external_commit_1174`). `add()`
    /// reads its own version back through `get()` after the update, which
    /// probes `_versions/` (2 = the commit's own LIST + that one) and fills
    /// the cache, so the next query probes nothing.
    #[tokio::test]
    async fn test_write_then_query_reads_the_committed_dataset_1174() {
        let (_db, table, counter) = counted_eventual_table().await;
        counter.take();

        table.add(one_row_batch(1)).execute().await.expect("add");
        let write = counter.take();
        assert_eq!(query_rows(&table).await, 1);
        let read = counter.take();
        assert_eq!(
            (write.probes(), read.probes()),
            (2, 0),
            "update() + read: write {write:?}, query after it {read:?}"
        );
    }

    /// knowdb #1174 reclaim-C: the seeded dataset never hides a commit made
    /// by another handle: within the TTL the cache serves its version (no
    /// probe, as before), and `checkout_latest()` then a read sees the commit.
    #[tokio::test]
    async fn test_checkout_latest_sees_external_commit_1174() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 tempdir");
        let (db, table, _counter) = counted_eventual_table_at(uri).await;
        // A second handle on the same table, as another pod would hold.
        let other = db
            .open_table("t1174")
            .execute()
            .await
            .expect("second handle");
        other
            .add(one_row_batch(7))
            .execute()
            .await
            .expect("external add");

        assert_eq!(
            query_rows(&table).await,
            0,
            "within the TTL: cached version"
        );
        table.checkout_latest().await.expect("checkout_latest");
        assert_eq!(table.version().await.expect("version"), 2);
        assert_eq!(query_rows(&table).await, 1);
    }

    /// knowdb #1174 reclaim-C class fix: an own write must not hide another
    /// handle's later commit. Two handles (two connections, as two pods hold)
    /// on one table with the production 1 s interval: A writes, B writes, then
    /// A reads with NO explicit refresh. `update()` invalidates the Eventual
    /// cache (as upstream does), so A's read probes `_versions/` and sees B's
    /// commit. With the re-seed-on-update shape A served its own write for up
    /// to the interval and missed B's row.
    ///
    /// A's write is a `delete` (like `update` / `merge_insert`, it calls
    /// `update()` and does not read its version back). `add()` is not used for
    /// it: `add()` reads its own version back through `get()` after the
    /// commit, which LISTs and fills the cache at that moment, upstream too.
    #[tokio::test]
    async fn test_own_write_does_not_hide_a_later_external_commit_1174() {
        let dir = tempfile::tempdir().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 tempdir");
        let interval = Duration::from_secs(1);
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let db_a = connect(uri)
            .read_consistency_interval(interval)
            .execute()
            .await
            .expect("connect a");
        let a = db_a
            .create_empty_table("t1174x", schema)
            .execute()
            .await
            .expect("create table");
        a.add(one_row_batch(1)).execute().await.expect("a seed add");
        let db_b = connect(uri)
            .read_consistency_interval(interval)
            .execute()
            .await
            .expect("connect b");
        let b = db_b
            .open_table("t1174x")
            .execute()
            .await
            .expect("open on b");

        let start = std::time::Instant::now();
        a.delete("id = 1").await.expect("a delete");
        b.add(one_row_batch(2)).execute().await.expect("b add");
        let rows = query_rows(&a).await;
        let elapsed = start.elapsed();
        assert_eq!(
            rows, 1,
            "A's unrefreshed read after its own write missed B's commit (elapsed {elapsed:?}, interval {interval:?})"
        );
        assert_eq!(a.version().await.expect("version"), 4);
    }

    /// Helper: poison the mutex inside a DatasetConsistencyWrapper.
    fn poison_state(wrapper: &DatasetConsistencyWrapper) {
        let state = wrapper.state.clone();
        let handle = std::thread::spawn(move || {
            let _guard = state.lock().unwrap();
            panic!("intentional panic to poison mutex");
        });
        let _ = handle.join(); // join collects the panic
        assert!(wrapper.state.lock().is_err(), "mutex should be poisoned");
    }

    #[tokio::test]
    async fn test_get_returns_error_on_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        // get() should return Err, not panic
        let result = wrapper.get().await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_ensure_mutable_returns_error_on_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        let result = wrapper.ensure_mutable();
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_update_recovers_from_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;
        let ds_v2 = append_to_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        // update() returns (), should not panic
        wrapper.update(ds_v2);
    }

    #[tokio::test]
    async fn test_time_travel_version_recovers_from_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        // Should not panic, returns whatever was in the mutex
        let _version = wrapper.time_travel_version();
    }

    #[tokio::test]
    async fn test_as_latest_returns_error_on_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        let result = wrapper.as_latest().await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_as_time_travel_returns_error_on_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        let result = wrapper.as_time_travel(1u64).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_reload_returns_error_on_poisoned_lock() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let ds = create_test_dataset(uri).await;

        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        poison_state(&wrapper);

        let result = wrapper.reload().await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_as_branch_is_writable_and_tracked() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();

        // v1 on main, then shallow-clone a branch off it
        let mut ds = create_test_dataset(uri).await;
        let v1 = ds.version().version;
        ds.create_branch("exp", v1, None).await.unwrap();

        // wrapper starts on main: latest, writable, no branch
        let wrapper = DatasetConsistencyWrapper::new_latest(ds, None);
        assert_eq!(wrapper.current_branch(), None);

        // switch to the branch
        wrapper.as_branch("exp").await.unwrap();
        assert_eq!(wrapper.current_branch().as_deref(), Some("exp"));

        // a branch is writable (unlike a pinned/time-travel checkout)
        wrapper.ensure_mutable().unwrap();
        assert_eq!(wrapper.time_travel_version(), None);

        // get() returns the branch dataset
        let on_branch = wrapper.get().await.unwrap();
        assert_eq!(on_branch.manifest().branch.as_deref(), Some("exp"));
    }
}
