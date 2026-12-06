// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::HashMap,
    fmt,
    ops::Range,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use bytes::Bytes;
use futures::{FutureExt, StreamExt, TryStreamExt, stream::BoxStream};

use crate::object_store::{
    DEFAULT_CLOUD_IO_PARALLELISM, DEFAULT_LOCAL_BLOCK_SIZE, DEFAULT_MAX_IOP_SIZE, MutationBackend,
    ObjectStore, ObjectStoreParams, ObjectStoreProvider, StorageOptions,
};
use lance_core::error::Result;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as OSObjectStore, ObjectStoreExt as _, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as OSResult, UploadPart, memory::InMemory, path::Path,
};
use url::Url;

/// In-memory [`object_store::ObjectStore`] wrapper around [`InMemory`] with a
/// write-invalidated read cache so point-lookup range reads slice directly from
/// a shared `Bytes` without constructing `GetResult`, `ObjectMeta`, or boxed
/// futures/streams on every read.
#[derive(Debug, Default)]
pub(crate) struct FastMemoryStore {
    inner: InMemory,
    read_cache: Arc<RwLock<HashMap<Path, Bytes>>>,
    generation: Arc<AtomicU64>,
}

impl fmt::Display for FastMemoryStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FastMemoryStore({})", self.inner)
    }
}

impl FastMemoryStore {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn invalidate(&self, location: &Path) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut cache) = self.read_cache.write() {
            cache.remove(location);
        }
    }

    /// Synchronously slice `range` from the cached in-memory object.
    ///
    /// Out-of-bounds or missing objects delegate to [`InMemory`] so error
    /// variants and messages match `object_store::memory::InMemory` exactly.
    pub(crate) fn get_range_sync(&self, location: &Path, range: Range<u64>) -> OSResult<Bytes> {
        if range.start > range.end
            && let Some(res) = self.inner.get_range(location, range.clone()).now_or_never()
        {
            return res;
        }

        if let Ok(cache) = self.read_cache.read()
            && let Some(data) = cache.get(location)
        {
            if range.end <= data.len() as u64 {
                return Ok(data.slice(range.start as usize..range.end as usize));
            }
            drop(cache);
            if let Some(res) = self.inner.get_range(location, range.clone()).now_or_never() {
                return res;
            }
        }

        // Cache miss: load once from `InMemory` and populate the cache unless a
        // concurrent write bumped `generation` while we were reading.
        let gen_before = self.generation.load(Ordering::Acquire);
        let Some(get_res) = self
            .inner
            .get_opts(location, GetOptions::default())
            .now_or_never()
        else {
            return Err(object_store::Error::Generic {
                store: "FastMemoryStore",
                source: "InMemory::get_opts did not complete synchronously".into(),
            });
        };
        let get_result = get_res?;
        let Some(bytes_res) = get_result.bytes().now_or_never() else {
            return Err(object_store::Error::Generic {
                store: "FastMemoryStore",
                source: "InMemory::GetResult::bytes did not complete synchronously".into(),
            });
        };
        let data = bytes_res?;

        if let Ok(mut cache) = self.read_cache.write()
            && self.generation.load(Ordering::Acquire) == gen_before
        {
            cache.insert(location.clone(), data.clone());
        }

        if range.end <= data.len() as u64 {
            Ok(data.slice(range.start as usize..range.end as usize))
        } else if let Some(res) = self.inner.get_range(location, range).now_or_never() {
            res
        } else {
            Err(object_store::Error::Generic {
                store: "FastMemoryStore",
                source: "InMemory::get_range did not complete synchronously".into(),
            })
        }
    }
}

#[derive(Debug)]
struct FastMemoryMultipartUpload {
    inner: Box<dyn MultipartUpload>,
    location: Path,
    read_cache: Arc<RwLock<HashMap<Path, Bytes>>>,
    generation: Arc<AtomicU64>,
}

#[async_trait::async_trait]
impl MultipartUpload for FastMemoryMultipartUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.inner.put_part(data)
    }

    async fn complete(&mut self) -> OSResult<PutResult> {
        let res = self.inner.complete().await;
        self.generation.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut cache) = self.read_cache.write() {
            cache.remove(&self.location);
        }
        res
    }

    async fn abort(&mut self) -> OSResult<()> {
        self.inner.abort().await
    }
}

#[async_trait::async_trait]
#[deny(clippy::missing_trait_methods)]
impl OSObjectStore for FastMemoryStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        let res = self.inner.put_opts(location, payload, opts).await;
        self.invalidate(location);
        res
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        let inner = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(FastMemoryMultipartUpload {
            inner,
            location: location.clone(),
            read_cache: self.read_cache.clone(),
            generation: self.generation.clone(),
        }))
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        let mut out = Vec::with_capacity(ranges.len());
        for range in ranges {
            out.push(self.get_range_sync(location, range.clone())?);
        }
        Ok(out)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        let read_cache = self.read_cache.clone();
        let generation = self.generation.clone();
        self.inner
            .delete_stream(locations)
            .inspect_ok(move |path| {
                generation.fetch_add(1, Ordering::AcqRel);
                if let Ok(mut cache) = read_cache.write() {
                    cache.remove(path);
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> OSResult<()> {
        let res = self.inner.copy_opts(from, to, opts).await;
        self.invalidate(to);
        res
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> OSResult<()> {
        let res = self.inner.rename_opts(from, to, opts).await;
        self.invalidate(from);
        self.invalidate(to);
        res
    }
}

/// Provides a fresh in-memory object store for each call to `new_store`.
#[derive(Default, Debug)]
pub struct MemoryStoreProvider;

impl MemoryStoreProvider {
    pub(super) fn new_store_with_backend(
        &self,
        base_path: &Url,
        params: &ObjectStoreParams,
        backend: Arc<FastMemoryStore>,
    ) -> Result<ObjectStore> {
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let storage_options = StorageOptions(params.storage_options().cloned().unwrap_or_default());
        let download_retry_count = storage_options.download_retry_count();
        let inner: Arc<dyn object_store::ObjectStore> = backend.clone();
        Ok(ObjectStore {
            mutation_backend: Some((MutationBackend::ETag, Arc::downgrade(&inner))),
            fast_memory: Some((backend, Arc::downgrade(&inner))),
            inner,
            external_blob_inner: None,
            _external_blob_origin: None,
            local_dir_operations: None,
            local_fsync: false,
            scheme: String::from("memory"),
            block_size,
            max_iop_size: *DEFAULT_MAX_IOP_SIZE,
            use_constant_size_upload_parts: false,
            list_is_lexically_ordered: true,
            io_parallelism: params.resolved_io_parallelism(DEFAULT_CLOUD_IO_PARALLELISM)?,
            download_retry_count,
            scheduler_error_mode: Default::default(),
            io_tracker: Default::default(),
            store_prefix: self
                .calculate_object_store_prefix(base_path, params.storage_options())?,
            // Listed in full: the store is already in memory, so a page costs no less than
            // the directory does.
            paginated_lister: None,
            commit_handler_type: None,
        })
    }
}

#[async_trait::async_trait]
impl ObjectStoreProvider for MemoryStoreProvider {
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        self.new_store_with_backend(&base_path, params, Arc::new(FastMemoryStore::new()))
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        let mut output = String::new();
        if let Some(domain) = url.domain() {
            output.push_str(domain);
        }
        output.push_str(url.path());
        // The in-memory store uses the Path directly as a key with no HTTP layer,
        // so there is no re-encoding step and thus no double-encoding to avoid.
        // Path::from also tolerates the empty segments that local temp paths embed.
        Ok(Path::from(output))
    }

    fn calculate_object_store_prefix(
        &self,
        _url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Ok("memory".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_store_path() {
        let provider = MemoryStoreProvider;

        let url = Url::parse("memory://path/to/file").unwrap();
        let path = provider.extract_path(&url).unwrap();
        let expected_path = Path::from("path/to/file");
        assert_eq!(path, expected_path);
    }

    #[test]
    fn test_calculate_object_store_prefix() {
        let provider = MemoryStoreProvider;
        assert_eq!(
            "memory",
            provider
                .calculate_object_store_prefix(&Url::parse("memory://etc").unwrap(), None)
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_fast_memory_store_cache_invalidation() {
        let store = FastMemoryStore::new();
        let path = Path::from("data/file.bin");
        let other = Path::from("data/other.bin");

        // Missing object returns NotFound matching InMemory.
        assert!(matches!(
            store.get_range_sync(&path, 0..4),
            Err(object_store::Error::NotFound { .. })
        ));

        // Initial put + cache miss + cache hit.
        store
            .put(&path, PutPayload::from_static(b"abcdefghij"))
            .await
            .unwrap();
        assert_eq!(
            store.get_range_sync(&path, 2..6).unwrap(),
            Bytes::from_static(b"cdef")
        );
        assert_eq!(
            store.get_range_sync(&path, 0..3).unwrap(),
            Bytes::from_static(b"abc")
        );

        // Overwrite via put invalidates cache.
        store
            .put(&path, PutPayload::from_static(b"0123456789"))
            .await
            .unwrap();
        assert_eq!(
            store.get_range_sync(&path, 2..6).unwrap(),
            Bytes::from_static(b"2345")
        );

        // Multipart upload complete invalidates cache.
        let mut upload = store
            .put_multipart_opts(&path, PutMultipartOptions::default())
            .await
            .unwrap();
        upload
            .put_part(PutPayload::from_static(b"HELLO"))
            .await
            .unwrap();
        upload
            .put_part(PutPayload::from_static(b"WORLD"))
            .await
            .unwrap();
        upload.complete().await.unwrap();
        assert_eq!(
            store.get_range_sync(&path, 3..8).unwrap(),
            Bytes::from_static(b"LOWOR")
        );

        // Copy invalidates destination.
        store
            .put(&other, PutPayload::from_static(b"stale_data"))
            .await
            .unwrap();
        assert_eq!(
            store.get_range_sync(&other, 0..5).unwrap(),
            Bytes::from_static(b"stale")
        );
        store.copy(&path, &other).await.unwrap();
        assert_eq!(
            store.get_range_sync(&other, 0..5).unwrap(),
            Bytes::from_static(b"HELLO")
        );

        // Rename invalidates both source and destination.
        store
            .put(&path, PutPayload::from_static(b"NEW_SOURCE"))
            .await
            .unwrap();
        assert_eq!(
            store.get_range_sync(&path, 0..3).unwrap(),
            Bytes::from_static(b"NEW")
        );
        store.rename(&path, &other).await.unwrap();
        assert!(matches!(
            store.get_range_sync(&path, 0..3),
            Err(object_store::Error::NotFound { .. })
        ));
        assert_eq!(
            store.get_range_sync(&other, 0..10).unwrap(),
            Bytes::from_static(b"NEW_SOURCE")
        );

        // Delete invalidates cache.
        store.delete(&other).await.unwrap();
        assert!(matches!(
            store.get_range_sync(&other, 0..3),
            Err(object_store::Error::NotFound { .. })
        ));
    }
}
