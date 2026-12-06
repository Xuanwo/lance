// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Persistent per-column/per-page scheduler cache and direct single-batch take fast path.
//!
//! Ordinary [`crate::decoder::schedule_and_decode`] rebuilds the field/page scheduler
//! tree, recomputes `page_row_ends`, formats cache keys, allocates `mpsc` channels, and
//! routes every read through `StructuralBatchDecodeStream`. For repeated random-access
//! takes on an open file reader, that per-call setup dominates actual decode time by
//! 10x–100x.
//!
//! [`FastTakeCache`] caches each physical column's precomputed `page_row_ends` and
//! lazily-initialized `StructuralPageScheduler` instances (behind lock-free-on-read
//! `OnceLock` / `tokio::sync::OnceCell`), coalesces all multi-column/multi-page byte
//! ranges into a single I/O request, and executes completely synchronously whenever the
//! underlying [`EncodingsIo`] can serve the bytes without blocking (in-memory stores
//! and Linux page-cache hits).

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::{ArrayRef, RecordBatch, make_array};
use arrow_buffer::{Buffer, MutableBuffer};
use arrow_schema::{DataType, Schema as ArrowSchema};
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::cache::LanceCache;
use lance_core::datatypes::{Field, Schema, validate_fixed_size_list_dimensions};
use lance_core::{Error, Result};
use tokio::sync::OnceCell;

use crate::EncodingsIo;
use crate::compression::{DecompressionStrategy, DefaultDecompressionStrategy};
use crate::decoder::{
    ColumnInfo, DecodePageTask, DecodedPage, DecoderConfig, PageEncoding,
    StructuralDecodeArrayTask, with_column_context,
};
use crate::repdef::CompositeRepDefUnraveler;

use super::field::{
    StructuralCompositeDecodeArrayTask, StructuralPrimitiveFieldScheduler, cache_initialized_page,
    read_page_initialization_buffers,
};
use super::miniblock_decode::{
    primitive_array_from_slab, primitive_type_byte_width, single_null_primitive_array,
};
use super::{PageDataCacheKey, PlannedPageDecode, StructuralPageScheduler};

/// Outcome of [`FastTakeCache::try_take_single_batch`] or
/// [`FastTakeCache::try_take_plan_single_batch`].
pub enum FastTakeOutcome {
    /// All I/O and decoding completed synchronously on the caller's thread.
    Ready(RecordBatch),
    /// One or more pages required asynchronous I/O (e.g., cold NVMe miss or cloud storage);
    /// the returned future completes with the decoded batch without reconstructing schedulers.
    Async(BoxFuture<'static, Result<RecordBatch>>),
}

/// Pre-resolved column slice and Arrow batch schema for a fixed projection.
///
/// Storing a [`FastTakePlan`] alongside a cached base or projected plan removes
/// per-call schema eligibility checks, `LogicalType` parsing, and `OnceLock`
/// lookups from the point-lookup hot path.
#[derive(Debug)]
pub struct FastTakePlan {
    columns: Box<[Arc<CachedPrimitiveColumn>]>,
    /// Precomputed per-column byte widths when every column is a supported fixed-width
    /// primitive type, enabling single-slab multi-column 1-row decoding.
    primitive_widths: Option<Box<[usize]>>,
    batch_schema: Arc<ArrowSchema>,
}

#[derive(Debug)]
struct CachedPrimitiveColumn {
    column_info: Arc<ColumnInfo>,
    target_field: Field,
    arrow_data_type: DataType,
    page_row_ends: Box<[u64]>,
    pages: Box<[OnceCell<Arc<dyn StructuralPageScheduler>>]>,
    decompressors: Arc<dyn DecompressionStrategy>,
    cache_repetition_index: bool,
    target_data_type_tag: Arc<str>,
    has_sparse_planar: bool,
}

impl CachedPrimitiveColumn {
    fn try_new(
        column_info: Arc<ColumnInfo>,
        target_field: &Field,
        decompressors: Arc<dyn DecompressionStrategy>,
        cache_repetition_index: bool,
    ) -> Result<Self> {
        let page_row_ends =
            StructuralPrimitiveFieldScheduler::page_row_ends(&column_info)?.into_boxed_slice();
        let has_sparse_planar = column_info
            .page_infos
            .iter()
            .any(|p| matches!(&p.encoding, PageEncoding::Planar(l) if l.sparse().is_some()));
        let num_pages = column_info.page_infos.len();
        let mut pages = Vec::with_capacity(num_pages);
        pages.resize_with(num_pages, OnceCell::new);
        let arrow_data_type = target_field.data_type();
        let target_data_type_tag: Arc<str> = format!("{arrow_data_type:?}").into();
        Ok(Self {
            column_info,
            target_field: target_field.clone(),
            arrow_data_type,
            page_row_ends,
            pages: pages.into_boxed_slice(),
            decompressors,
            cache_repetition_index,
            target_data_type_tag,
            has_sparse_planar,
        })
    }

    #[inline]
    fn find_single_row_page(&self, row: u64) -> Option<(usize, u64)> {
        let len = self.page_row_ends.len();
        if len == 1 {
            if row < self.page_row_ends[0] {
                return Some((0, row));
            }
            return None;
        }
        let page_idx = self.page_row_ends.partition_point(|&end| end <= row);
        if page_idx >= len {
            return None;
        }
        let page_start = page_idx
            .checked_sub(1)
            .map_or(0, |prev| self.page_row_ends[prev]);
        Some((page_idx, row - page_start))
    }

    fn page_row_range(&self, page_index: usize) -> Range<u64> {
        let start = page_index
            .checked_sub(1)
            .map_or(0, |prev| self.page_row_ends[prev]);
        start..self.page_row_ends[page_index]
    }

    /// Return the initialized page scheduler for `page_index`, building and caching it once.
    async fn get_or_init_page(
        &self,
        page_index: usize,
        io: &Arc<dyn EncodingsIo>,
        cache: &Arc<LanceCache>,
    ) -> Result<&Arc<dyn StructuralPageScheduler>> {
        if let Some(existing) = self.pages[page_index].get() {
            return Ok(existing);
        }
        self.pages[page_index]
            .get_or_try_init(|| async move {
                let page_info = self.column_info.page_infos.get(page_index).ok_or_else(|| {
                    Error::internal(format!(
                        "Page {page_index} is out of bounds for column {} with {} pages",
                        self.column_info.index,
                        self.column_info.page_infos.len()
                    ))
                })?;
                let mut built = StructuralPrimitiveFieldScheduler::page_info_to_scheduler(
                    page_info,
                    page_index,
                    self.page_row_range(page_index),
                    self.decompressors.as_ref(),
                    self.cache_repetition_index,
                    &self.target_field,
                    None,
                )?;
                built.scheduler.set_cache(cache.clone());
                if built.scheduler.needs_initialization() {
                    let page_idx_u32 = u32::try_from(page_index).map_err(|_| {
                        Error::invalid_input_source(
                            format!("Page index does not fit u32: {page_index}").into(),
                        )
                    })?;
                    let cache_key = PageDataCacheKey {
                        column_index: self.column_info.index,
                        page_index: page_idx_u32,
                        view: built.scheduler.cache_view(),
                        target_data_type_tag: self.target_data_type_tag.clone(),
                    };
                    let loaded_from_cache =
                        if let Some(cached_page) = cache.get_with_key(&cache_key).await {
                            built.scheduler.try_load(&cached_page.data).is_ok()
                        } else {
                            false
                        };
                    if !loaded_from_cache {
                        let initialization = built.scheduler.init_layout()?;
                        let ranges: Vec<Range<u64>> =
                            initialization.required_ranges().cloned().collect();
                        let buffers = read_page_initialization_buffers(io, ranges).await?;
                        let page_buffers = initialization.with_buffers(buffers)?;
                        let cached = built.scheduler.init_from_buffers(page_buffers, io).await?;
                        built.scheduler.try_load(&cached)?;
                        cache_initialized_page(cache.clone(), cache_key, cached).await;
                    }
                }
                let scheduler: Arc<dyn StructuralPageScheduler> = Arc::from(built.scheduler);
                Ok::<_, Error>(scheduler)
            })
            .await
    }
}

/// Reusable, thread-safe per-file cache of primitive structural page schedulers.
#[derive(Debug)]
pub struct FastTakeCache {
    columns: Box<[OnceLock<Option<Arc<CachedPrimitiveColumn>>>]>,
    column_infos: Vec<Arc<ColumnInfo>>,
    decompressors: Arc<dyn DecompressionStrategy>,
    cache_repetition_index: bool,
    validate_on_decode: bool,
}

/// Whether `field` maps directly to a single structural primitive column supported by
/// [`FastTakeCache`], matching `CoreFieldDecoderStrategy::is_structural_primitive`.
fn is_structural_primitive_type(data_type: &DataType) -> bool {
    if data_type.is_primitive() {
        return true;
    }
    match data_type {
        DataType::Dictionary(_, value_type) => is_structural_primitive_type(value_type),
        DataType::Boolean
        | DataType::Null
        | DataType::FixedSizeBinary(_)
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::Utf8
        | DataType::LargeUtf8 => true,
        DataType::FixedSizeList(inner, _) => is_structural_primitive_type(inner.data_type()),
        _ => false,
    }
}

fn is_direct_primitive_field(field: &Field) -> bool {
    if field.is_blob() || field.is_packed_struct() {
        return false;
    }
    let dt = field.data_type();
    is_structural_primitive_type(&dt)
        && validate_fixed_size_list_dimensions(&field.name, &dt).is_ok()
}

fn decoded_page_to_array(
    decoded: DecodedPage,
    data_type: DataType,
    should_validate: bool,
) -> Result<ArrayRef> {
    let array = make_array(decoded.data.into_arrow(data_type, should_validate)?);
    let mut repdef = CompositeRepDefUnraveler::new(vec![decoded.repdef]);
    StructuralCompositeDecodeArrayTask::restore_validity(array, &mut repdef)
}

struct PreparedPageDecodeTask(DecodedPage);

impl std::fmt::Debug for PreparedPageDecodeTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedPageDecodeTask").finish()
    }
}

impl DecodePageTask for PreparedPageDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedPage> {
        Ok(self.0)
    }
}

/// Map sorted top-level `row_ranges` onto `(page_index, local_ranges)` pairs.
fn map_ranges_to_pages(
    page_row_ends: &[u64],
    row_ranges: &[Range<u64>],
) -> Result<Vec<(usize, Vec<Range<u64>>)>> {
    let mut result: Vec<(usize, Vec<Range<u64>>)> = Vec::new();
    let mut page_idx = 0usize;
    let num_pages = page_row_ends.len();

    for range in row_ranges {
        let mut cur = range.start;
        let end = range.end;
        if cur >= end {
            continue;
        }
        if page_idx >= num_pages || page_row_ends[page_idx] <= cur {
            page_idx = page_row_ends.partition_point(|&page_end| page_end <= cur);
        }
        while cur < end {
            if page_idx >= num_pages {
                return Err(Error::invalid_input(format!(
                    "Requested row {cur} is out of bounds for column"
                )));
            }
            let page_start = page_idx
                .checked_sub(1)
                .map_or(0, |prev| page_row_ends[prev]);
            let page_end = page_row_ends[page_idx];
            let take_end = end.min(page_end);
            let local = (cur - page_start)..(take_end - page_start);
            if let Some((last_page, last_ranges)) = result.last_mut()
                && *last_page == page_idx
            {
                last_ranges.push(local);
            } else {
                result.push((page_idx, vec![local]));
            }
            cur = take_end;
            if cur >= page_end {
                page_idx += 1;
            }
        }
    }
    Ok(result)
}

struct PlannedColumnDecode {
    field_name: String,
    field_id: i32,
    data_type: DataType,
    pages: Vec<PlannedPageDecode>,
}

struct CoalescedBatchPlan {
    columns: Vec<PlannedColumnDecode>,
    sorted_ranges: Vec<Range<u64>>,
    order: Option<Vec<usize>>,
}

impl CoalescedBatchPlan {
    fn from_columns(columns: Vec<PlannedColumnDecode>) -> Self {
        let total_ranges: usize = columns
            .iter()
            .flat_map(|c| c.pages.iter())
            .map(|p| p.byte_ranges.len())
            .sum();
        let mut flat = Vec::with_capacity(total_ranges);
        let mut already_sorted = true;
        let mut prev_start = 0u64;
        let mut prev_end = 0u64;
        for col in &columns {
            for page in &col.pages {
                for r in &page.byte_ranges {
                    if !flat.is_empty() && (r.start, r.end) < (prev_start, prev_end) {
                        already_sorted = false;
                    }
                    prev_start = r.start;
                    prev_end = r.end;
                    flat.push(r.clone());
                }
            }
        }
        if already_sorted {
            Self {
                columns,
                sorted_ranges: flat,
                order: None,
            }
        } else {
            let mut indexed: Vec<(usize, Range<u64>)> = flat.into_iter().enumerate().collect();
            indexed.sort_unstable_by_key(|(_, r)| (r.start, r.end));
            let mut sorted_ranges = Vec::with_capacity(indexed.len());
            let mut order = Vec::with_capacity(indexed.len());
            for (orig_idx, r) in indexed {
                order.push(orig_idx);
                sorted_ranges.push(r);
            }
            Self {
                columns,
                sorted_ranges,
                order: Some(order),
            }
        }
    }

    fn finish(
        self,
        fetched_sorted: Vec<Bytes>,
        arrow_schema: Arc<ArrowSchema>,
        validate_on_decode: bool,
    ) -> Result<RecordBatch> {
        let mut flat_bytes: Vec<Option<Bytes>> = if let Some(order) = self.order {
            let mut slots = vec![None; order.len()];
            for (orig_idx, buf) in order.into_iter().zip(fetched_sorted) {
                slots[orig_idx] = Some(buf);
            }
            slots
        } else {
            fetched_sorted.into_iter().map(Some).collect()
        };

        let mut cursor = 0usize;
        let mut arrays = Vec::with_capacity(self.columns.len());
        for col in self.columns {
            let field_name = col.field_name;
            let field_id = col.field_id;
            let data_type = col.data_type;
            if col.pages.len() == 1 {
                let page = col.pages.into_iter().next().unwrap();
                let n = page.byte_ranges.len();
                let mut page_bufs = Vec::with_capacity(n);
                for slot in &mut flat_bytes[cursor..cursor + n] {
                    page_bufs
                        .push(slot.take().ok_or_else(|| {
                            Error::internal("coalesced fast-take buffer missing")
                        })?);
                }
                cursor += n;
                let decoded = (page.decode)(page_bufs)
                    .map_err(|err| with_column_context(&field_name, field_id, err))?;
                let array = decoded_page_to_array(decoded, data_type, validate_on_decode)
                    .map_err(|err| with_column_context(&field_name, field_id, err))?;
                arrays.push(array);
            } else {
                let mut tasks: Vec<Box<dyn DecodePageTask>> = Vec::with_capacity(col.pages.len());
                for page in col.pages {
                    let n = page.byte_ranges.len();
                    let mut page_bufs = Vec::with_capacity(n);
                    for slot in &mut flat_bytes[cursor..cursor + n] {
                        page_bufs.push(slot.take().ok_or_else(|| {
                            Error::internal("coalesced fast-take buffer missing")
                        })?);
                    }
                    cursor += n;
                    let decoded = (page.decode)(page_bufs)
                        .map_err(|err| with_column_context(&field_name, field_id, err))?;
                    tasks.push(Box::new(PreparedPageDecodeTask(decoded)));
                }
                let composite =
                    StructuralCompositeDecodeArrayTask::new(tasks, validate_on_decode, data_type);
                let decoded = Box::new(composite)
                    .decode()
                    .map_err(|err| with_column_context(&field_name, field_id, err))?;
                arrays.push(decoded.array);
            }
        }
        Ok(RecordBatch::try_new(arrow_schema, arrays)?)
    }
}

impl FastTakeCache {
    /// Create a new cache for a file's physical columns.
    pub fn new(column_infos: Vec<Arc<ColumnInfo>>, decoder_config: &DecoderConfig) -> Option<Self> {
        if !decoder_config.list_structure.is_empty() {
            return None;
        }
        let mut columns = Vec::with_capacity(column_infos.len());
        columns.resize_with(column_infos.len(), OnceLock::new);
        Some(Self {
            columns: columns.into_boxed_slice(),
            column_infos,
            decompressors: Arc::new(DefaultDecompressionStrategy::default()),
            cache_repetition_index: decoder_config.cache_repetition_index,
            validate_on_decode: decoder_config.validate_on_decode,
        })
    }

    fn get_or_init_column(
        &self,
        col_idx: usize,
        field: &Field,
    ) -> Result<Option<&Arc<CachedPrimitiveColumn>>> {
        let slot = match self.columns.get(col_idx) {
            Some(slot) => slot,
            None => return Ok(None),
        };
        if let Some(entry) = slot.get() {
            return Ok(entry.as_ref().filter(|col| {
                col.target_field.logical_type == field.logical_type
                    && col.target_field.nullable == field.nullable
            }));
        }
        let col_info = &self.column_infos[col_idx];
        if !col_info.is_structural() || col_info.page_infos.is_empty() {
            let _ = slot.set(None);
            return Ok(None);
        }
        let cached = Arc::new(CachedPrimitiveColumn::try_new(
            col_info.clone(),
            field,
            self.decompressors.clone(),
            self.cache_repetition_index,
        )?);
        let _ = slot.set(Some(cached));
        Ok(slot.get().and_then(|entry| {
            entry.as_ref().filter(|col| {
                col.target_field.logical_type == field.logical_type
                    && col.target_field.nullable == field.nullable
            })
        }))
    }

    /// Check whether `target_schema` + `column_indices` is eligible for direct fast take.
    fn is_eligible(target_schema: &Schema, column_indices: &[u32]) -> bool {
        !target_schema.fields.is_empty()
            && target_schema.fields.len() == column_indices.len()
            && target_schema.fields.iter().all(is_direct_primitive_field)
    }

    /// Build a reusable [`FastTakePlan`] for a fixed projection so repeated reads
    /// bypass eligibility checks, `LogicalType` parsing, and per-column `OnceLock` lookups.
    pub fn build_plan(
        &self,
        column_indices: &[u32],
        target_schema: &Schema,
        batch_schema: Arc<ArrowSchema>,
    ) -> Result<Option<Arc<FastTakePlan>>> {
        if !Self::is_eligible(target_schema, column_indices) {
            return Ok(None);
        }
        let mut columns = Vec::with_capacity(column_indices.len());
        for (field, &col_idx) in target_schema.fields.iter().zip(column_indices) {
            let Some(col) = self.get_or_init_column(col_idx as usize, field)? else {
                return Ok(None);
            };
            columns.push(col.clone());
        }
        let primitive_widths: Option<Vec<usize>> = columns
            .iter()
            .map(|col| primitive_type_byte_width(&col.arrow_data_type))
            .collect();
        Ok(Some(Arc::new(FastTakePlan {
            columns: columns.into_boxed_slice(),
            primitive_widths: primitive_widths.map(Vec::into_boxed_slice),
            batch_schema,
        })))
    }

    /// Resolve the uniform row count for `target_schema` + `column_indices` from cached
    /// per-column `page_row_ends`, returning `Ok(None)` if any column is ineligible or
    /// requires the standard `prepare` path.
    pub fn try_resolved_read_len(
        &self,
        column_indices: &[u32],
        target_schema: &Schema,
    ) -> Result<Option<u64>> {
        if !Self::is_eligible(target_schema, column_indices) {
            return Ok(None);
        }
        let mut expected: Option<u64> = None;
        for (field, &col_idx) in target_schema.fields.iter().zip(column_indices) {
            let Some(col) = self.get_or_init_column(col_idx as usize, field)? else {
                return Ok(None);
            };
            if col.has_sparse_planar {
                return Ok(None);
            }
            let col_rows = col.page_row_ends.last().copied().unwrap_or(0);
            if let Some(prev) = expected {
                if prev != col_rows {
                    return Ok(None);
                }
            } else {
                expected = Some(col_rows);
            }
        }
        Ok(expected)
    }

    /// Ultra-fast zero-boxing single-row path when every column in `plan` has its
    /// target page already initialized and supports direct single-row primitive decode.
    pub fn try_take_single_row_sync(
        &self,
        plan: &FastTakePlan,
        row: u64,
        io: &dyn EncodingsIo,
    ) -> Option<Result<RecordBatch>> {
        self.try_take_single_row_flat_sync(plan, row, io)
    }

    fn try_take_single_row_flat_sync(
        &self,
        plan: &FastTakePlan,
        row: u64,
        io: &dyn EncodingsIo,
    ) -> Option<Result<RecordBatch>> {
        let cols = &plan.columns;
        if cols.len() == 1 {
            let col = &cols[0];
            let (page_idx, local_row) = col.find_single_row_page(row)?;
            let page_sched = col.pages[page_idx].get()?;
            let (byte_range, items_in_chunk, offset_in_chunk) =
                page_sched.plan_single_row_flat(local_row)?;
            let fetched = match io.try_submit_single_range_sync(byte_range, 0)? {
                Ok(b) => b,
                Err(err) => return Some(Err(err)),
            };
            let arr = match page_sched.decode_single_row_array(
                &fetched,
                items_in_chunk,
                offset_in_chunk,
                &col.arrow_data_type,
            )? {
                Ok(a) => a,
                Err(err) => {
                    return Some(Err(with_column_context(
                        &col.target_field.name,
                        col.target_field.id,
                        err,
                    )));
                }
            };
            return Some(
                RecordBatch::try_new(plan.batch_schema.clone(), vec![arr]).map_err(Error::from),
            );
        }

        // Multi-column 1-row flat path: zero Box<dyn FnOnce>, zero String clones,
        // single coalesced I/O request, and a single shared Arrow Buffer slab for
        // all fixed-width primitive columns (1 heap allocation instead of N).
        let widths = plan.primitive_widths.as_deref()?;
        let num_cols = cols.len();
        let mut entries: Vec<(
            &CachedPrimitiveColumn,
            &dyn StructuralPageScheduler,
            u64,
            u64,
        )> = Vec::with_capacity(num_cols);
        let mut ranges: Vec<Range<u64>> = Vec::with_capacity(num_cols);
        let mut already_sorted = true;
        let mut prev_start = 0u64;
        let mut prev_end = 0u64;

        for col in cols.iter() {
            let (page_idx, local_row) = col.find_single_row_page(row)?;
            let page_sched = col.pages[page_idx].get()?;
            let (byte_range, items_in_chunk, offset_in_chunk) =
                page_sched.plan_single_row_flat(local_row)?;
            if !ranges.is_empty() && (byte_range.start, byte_range.end) < (prev_start, prev_end) {
                already_sorted = false;
            }
            prev_start = byte_range.start;
            prev_end = byte_range.end;
            ranges.push(byte_range);
            entries.push((
                col.as_ref(),
                page_sched.as_ref(),
                items_in_chunk,
                offset_in_chunk,
            ));
        }

        let mut slab = MutableBuffer::from_len_zeroed(num_cols * 8);
        let slab_slice = slab.as_slice_mut();
        let mut valid_words = vec![0u64; num_cols.div_ceil(64)];

        if already_sorted {
            let fetched = match io.try_submit_request_sync(&ranges, 0)? {
                Ok(v) => v,
                Err(err) => return Some(Err(err)),
            };
            for (col_idx, (((col, page_sched, items, offset), buf), &width)) in entries
                .iter()
                .zip(fetched.iter())
                .zip(widths.iter())
                .enumerate()
            {
                let slot = &mut slab_slice[col_idx * 8..col_idx * 8 + width];
                let is_valid =
                    match page_sched.decode_single_row_raw(buf, *items, *offset, width, slot)? {
                        Ok(v) => v,
                        Err(err) => {
                            return Some(Err(with_column_context(
                                &col.target_field.name,
                                col.target_field.id,
                                err,
                            )));
                        }
                    };
                if is_valid {
                    valid_words[col_idx / 64] |= 1u64 << (col_idx % 64);
                }
            }
        } else {
            let mut indexed: Vec<(usize, Range<u64>)> = ranges.into_iter().enumerate().collect();
            indexed.sort_unstable_by_key(|(_, r)| (r.start, r.end));
            let sorted_ranges: Vec<Range<u64>> = indexed.iter().map(|(_, r)| r.clone()).collect();
            let fetched = match io.try_submit_request_sync(&sorted_ranges, 0)? {
                Ok(v) => v,
                Err(err) => return Some(Err(err)),
            };
            for ((orig_idx, _), buf) in indexed.into_iter().zip(fetched.iter()) {
                let (col, page_sched, items, offset) = entries[orig_idx];
                let width = widths[orig_idx];
                let slot = &mut slab_slice[orig_idx * 8..orig_idx * 8 + width];
                let is_valid =
                    match page_sched.decode_single_row_raw(buf, items, offset, width, slot)? {
                        Ok(v) => v,
                        Err(err) => {
                            return Some(Err(with_column_context(
                                &col.target_field.name,
                                col.target_field.id,
                                err,
                            )));
                        }
                    };
                if is_valid {
                    valid_words[orig_idx / 64] |= 1u64 << (orig_idx % 64);
                }
            }
        }

        let slab_buf: Buffer = slab.into();
        let mut arrays = Vec::with_capacity(num_cols);
        for (col_idx, col) in cols.iter().enumerate() {
            let is_valid = (valid_words[col_idx / 64] >> (col_idx % 64)) & 1 != 0;
            let arr = if is_valid {
                primitive_array_from_slab(slab_buf.clone(), col_idx, &col.arrow_data_type)?
            } else {
                single_null_primitive_array(&col.arrow_data_type)?
            };
            arrays.push(arr);
        }

        Some(RecordBatch::try_new(plan.batch_schema.clone(), arrays).map_err(Error::from))
    }

    /// Purely synchronous single-batch take using a pre-resolved [`FastTakePlan`].
    pub fn try_take_plan_single_batch_sync(
        &self,
        plan: &FastTakePlan,
        row_ranges: &[Range<u64>],
        io: &dyn EncodingsIo,
    ) -> Option<Result<RecordBatch>> {
        if row_ranges.is_empty() {
            return None;
        }
        // Zero-allocation single-row flat fast path (1..N columns).
        if row_ranges.len() == 1 && row_ranges[0].end == row_ranges[0].start + 1 {
            if let Some(res) = self.try_take_single_row_flat_sync(plan, row_ranges[0].start, io) {
                return Some(res);
            }
        }

        // Single-column, single-range, single-page fallback (e.g., strings / FullZip / multi-row).
        let cols = &plan.columns;
        if cols.len() == 1 && row_ranges.len() == 1 {
            let col = &cols[0];
            let range = &row_ranges[0];
            let page_idx = col.page_row_ends.partition_point(|&end| end <= range.start);
            if page_idx < col.page_row_ends.len() && range.end <= col.page_row_ends[page_idx] {
                let page_sched = col.pages[page_idx].get()?;
                let page_start = page_idx
                    .checked_sub(1)
                    .map_or(0, |prev| col.page_row_ends[prev]);
                let local = (range.start - page_start)..(range.end - page_start);
                let decoded =
                    match page_sched.try_decode_ranges_sync(std::slice::from_ref(&local), io)? {
                        Ok(d) => d,
                        Err(err) => {
                            return Some(Err(with_column_context(
                                &col.target_field.name,
                                col.target_field.id,
                                err,
                            )));
                        }
                    };
                let array = match decoded_page_to_array(
                    decoded,
                    col.arrow_data_type.clone(),
                    self.validate_on_decode,
                ) {
                    Ok(a) => a,
                    Err(err) => {
                        return Some(Err(with_column_context(
                            &col.target_field.name,
                            col.target_field.id,
                            err,
                        )));
                    }
                };
                return Some(
                    RecordBatch::try_new(plan.batch_schema.clone(), vec![array])
                        .map_err(Error::from),
                );
            }
        }

        // General coalesced multi-column / multi-page synchronous path.
        let is_single_range = row_ranges.len() == 1;
        let mut planned_cols = Vec::with_capacity(cols.len());
        for col in cols.iter() {
            let mut planned_pages = Vec::new();
            if is_single_range {
                let range = &row_ranges[0];
                let page_idx = col.page_row_ends.partition_point(|&end| end <= range.start);
                if page_idx < col.page_row_ends.len() && range.end <= col.page_row_ends[page_idx] {
                    let page_sched = col.pages[page_idx].get()?;
                    let page_start = page_idx
                        .checked_sub(1)
                        .map_or(0, |prev| col.page_row_ends[prev]);
                    let local = (range.start - page_start)..(range.end - page_start);
                    let plan =
                        match page_sched.plan_decode_ranges_sync(std::slice::from_ref(&local))? {
                            Ok(p) => p,
                            Err(err) => {
                                return Some(Err(with_column_context(
                                    &col.target_field.name,
                                    col.target_field.id,
                                    err,
                                )));
                            }
                        };
                    planned_pages.push(plan);
                }
            }
            if planned_pages.is_empty() {
                let page_mappings = match map_ranges_to_pages(&col.page_row_ends, row_ranges) {
                    Ok(m) => m,
                    Err(err) => return Some(Err(err)),
                };
                planned_pages.reserve(page_mappings.len());
                for (page_idx, local_ranges) in &page_mappings {
                    let page_sched = col.pages[*page_idx].get()?;
                    let plan = match page_sched.plan_decode_ranges_sync(local_ranges)? {
                        Ok(p) => p,
                        Err(err) => {
                            return Some(Err(with_column_context(
                                &col.target_field.name,
                                col.target_field.id,
                                err,
                            )));
                        }
                    };
                    planned_pages.push(plan);
                }
            }
            planned_cols.push(PlannedColumnDecode {
                field_name: col.target_field.name.clone(),
                field_id: col.target_field.id,
                data_type: col.arrow_data_type.clone(),
                pages: planned_pages,
            });
        }

        let batch_plan = CoalescedBatchPlan::from_columns(planned_cols);
        let fetched = if batch_plan.sorted_ranges.is_empty() {
            Vec::new()
        } else {
            match io.try_submit_request_sync(&batch_plan.sorted_ranges, 0)? {
                Ok(bufs) => bufs,
                Err(err) => return Some(Err(err)),
            }
        };
        Some(batch_plan.finish(fetched, plan.batch_schema.clone(), self.validate_on_decode))
    }

    /// Execute a single-batch take using a pre-resolved [`FastTakePlan`].
    pub async fn try_take_plan_single_batch(
        &self,
        plan: &FastTakePlan,
        row_ranges: &[Range<u64>],
        io: &Arc<dyn EncodingsIo>,
        cache: &Arc<LanceCache>,
    ) -> Result<Option<FastTakeOutcome>> {
        if row_ranges.is_empty() {
            return Ok(None);
        }

        // Fast synchronous probe first.
        if let Some(sync_res) = self.try_take_plan_single_batch_sync(plan, row_ranges, io.as_ref())
        {
            return Ok(Some(FastTakeOutcome::Ready(sync_res?)));
        }

        // Initialize any uncached touched pages, then retry fast single-row sync path
        // or coalesce across all columns/pages into a single I/O request.
        let cols = &plan.columns;
        let is_single_range = row_ranges.len() == 1;
        if is_single_range && row_ranges[0].end == row_ranges[0].start + 1 {
            let row = row_ranges[0].start;
            let mut all_valid = true;
            for col in cols.iter() {
                if let Some((page_idx, _)) = col.find_single_row_page(row) {
                    col.get_or_init_page(page_idx, io, cache).await?;
                } else {
                    all_valid = false;
                    break;
                }
            }
            if all_valid
                && let Some(sync_res) = self.try_take_single_row_flat_sync(plan, row, io.as_ref())
            {
                return Ok(Some(FastTakeOutcome::Ready(sync_res?)));
            }
        }

        let mut planned_cols = Vec::with_capacity(cols.len());
        for col in cols.iter() {
            let mut planned_pages = Vec::new();
            if is_single_range {
                let range = &row_ranges[0];
                let page_idx = col.page_row_ends.partition_point(|&end| end <= range.start);
                if page_idx < col.page_row_ends.len() && range.end <= col.page_row_ends[page_idx] {
                    let page_sched = col.get_or_init_page(page_idx, io, cache).await?;
                    let page_start = page_idx
                        .checked_sub(1)
                        .map_or(0, |prev| col.page_row_ends[prev]);
                    let local = (range.start - page_start)..(range.end - page_start);
                    let Some(plan_res) =
                        page_sched.plan_decode_ranges_sync(std::slice::from_ref(&local))
                    else {
                        return Ok(None);
                    };
                    planned_pages.push(plan_res.map_err(|err| {
                        with_column_context(&col.target_field.name, col.target_field.id, err)
                    })?);
                }
            }
            if planned_pages.is_empty() {
                let page_mappings = map_ranges_to_pages(&col.page_row_ends, row_ranges)?;
                planned_pages.reserve(page_mappings.len());
                for (page_idx, local_ranges) in &page_mappings {
                    let page_sched = col.get_or_init_page(*page_idx, io, cache).await?;
                    let Some(plan_res) = page_sched.plan_decode_ranges_sync(local_ranges) else {
                        return Ok(None);
                    };
                    planned_pages.push(plan_res.map_err(|err| {
                        with_column_context(&col.target_field.name, col.target_field.id, err)
                    })?);
                }
            }
            planned_cols.push(PlannedColumnDecode {
                field_name: col.target_field.name.clone(),
                field_id: col.target_field.id,
                data_type: col.arrow_data_type.clone(),
                pages: planned_pages,
            });
        }

        let batch_plan = CoalescedBatchPlan::from_columns(planned_cols);
        if batch_plan.sorted_ranges.is_empty() {
            let batch = batch_plan.finish(
                Vec::new(),
                plan.batch_schema.clone(),
                self.validate_on_decode,
            )?;
            return Ok(Some(FastTakeOutcome::Ready(batch)));
        }

        if let Some(sync_res) = io.try_submit_request_sync(&batch_plan.sorted_ranges, 0) {
            let batch = batch_plan.finish(
                sync_res?,
                plan.batch_schema.clone(),
                self.validate_on_decode,
            )?;
            return Ok(Some(FastTakeOutcome::Ready(batch)));
        }

        let io = io.clone();
        let arrow_schema = plan.batch_schema.clone();
        let validate_on_decode = self.validate_on_decode;
        let fut = async move {
            let ranges = batch_plan.sorted_ranges.clone();
            let fetched = io.submit_request(ranges, 0).await?;
            batch_plan.finish(fetched, arrow_schema, validate_on_decode)
        }
        .boxed();

        Ok(Some(FastTakeOutcome::Async(fut)))
    }
}
