// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::env;
use std::fs::File;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{ArrayRef, FixedSizeListArray, Float16Array};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use half::f16;
use lance_arrow::FixedSizeListArrayExt;
use lance_index::vector::flat::storage::FlatFloatStorage;
use lance_index::vector::hnsw::builder::{HNSW, HnswBuildParams, HnswQueryParams};
use lance_index::vector::storage::{DistCalculator, VectorStore};
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_linalg::distance::DistanceType;
use lance_linalg::distance::dot_f16::{amx_fp16_available, amx_fp16_supported};
use rand::{Rng, SeedableRng, rngs::SmallRng};

const ROWS: usize = 12_000;
const DIM: usize = 768;
const QUERY_COUNT: usize = 200;
const CLUSTERS: usize = 32;
const K: usize = 10;
const EF: usize = 128;

fn fixture() -> (FlatFloatStorage, Vec<ArrayRef>) {
    let mut rng = SmallRng::seed_from_u64(7933);
    let bases: Vec<_> = (0..CLUSTERS * DIM)
        .map(|_| rng.random_range(-1.0f32..1.0))
        .collect();
    let mut vectors = Vec::with_capacity(ROWS * DIM);
    let mut queries: Vec<ArrayRef> = Vec::with_capacity(QUERY_COUNT);
    for row in 0..ROWS + QUERY_COUNT {
        let cluster = row % CLUSTERS;
        let base = &bases[cluster * DIM..(cluster + 1) * DIM];
        let values: Vec<_> = base
            .iter()
            .map(|value| value + rng.random_range(-1.25f32..1.25))
            .collect();
        let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        let normalized = values.into_iter().map(|value| f16::from_f32(value / norm));
        if row < ROWS {
            vectors.extend(normalized);
        } else {
            queries.push(Arc::new(Float16Array::from_iter_values(normalized)));
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float16Array::from(vectors), DIM as i32).unwrap();
    (FlatFloatStorage::new(fsl, DistanceType::Dot), queries)
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let mode = args.get(1).expect("expected build, probe, or measure");
    let path = args.get(2).expect("expected graph path");
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid_count;
        println!(
            "cpuid_amx_tile={} cpuid_amx_fp16={} avx512fp16={}",
            (__cpuid_count(7, 0).edx >> 24) & 1,
            (__cpuid_count(7, 1).eax >> 21) & 1,
            is_x86_feature_detected!("avx512fp16"),
        );
    }
    println!(
        "mode={mode} amx_fp16_supported={} amx_fp16_available={} rows={ROWS} dim={DIM} queries={QUERY_COUNT} ef={EF} k={K}",
        amx_fp16_supported(),
        amx_fp16_available(),
    );
    let (storage, queries) = fixture();
    if mode == "build" {
        let params = HnswBuildParams {
            m: 20,
            ef_construction: 150,
            ..HnswBuildParams::default()
        };
        let graph = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| HNSW::index_vectors(&storage, params))
            .unwrap();
        let batch = graph.to_batch().unwrap();
        let mut writer = FileWriter::try_new(File::create(path).unwrap(), &batch.schema()).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        return;
    }
    let batch = FileReader::try_new(File::open(path).unwrap(), None)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let graph = HNSW::load(batch).unwrap();
    assert_eq!(graph.len(), ROWS);
    let params = HnswQueryParams {
        ef: EF,
        lower_bound: None,
        upper_bound: None,
        dist_q_c: 0.0,
        use_acorn: false,
        rq_graph_scoring: Default::default(),
    };
    let search = |query: &ArrayRef| {
        graph
            .search_basic(query.clone(), K, &params, None, &storage)
            .unwrap()
    };
    if mode == "probe" {
        black_box(search(&queries[0]));
        return;
    }
    assert_eq!(mode, "measure");
    let rounds: usize = args.get(3).expect("expected passes").parse().unwrap();
    let mut hits = 0;
    let mut comparisons = 0;
    let mut result_digest = blake3::Hasher::new();
    for query in &queries {
        let (results, count) = search(query);
        assert_eq!(results.len(), K);
        comparisons += count;
        let calculator = storage.dist_calculator(query.clone(), 0.0);
        let mut exact: Vec<_> = (0..ROWS as u32)
            .map(|id| (calculator.distance(id), id))
            .collect();
        exact.select_nth_unstable_by(K, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        hits += results
            .iter()
            .filter(|node| exact[..K].iter().any(|&(_, id)| id == node.id))
            .count();
        for node in results {
            result_digest.update(&node.id.to_le_bytes());
            result_digest.update(&node.dist.0.to_bits().to_le_bytes());
        }
        result_digest.update(&count.to_le_bytes());
    }
    let recall = hits as f64 / (K * QUERY_COUNT) as f64;
    println!(
        "recall@{K}={recall:.4} comparisons={comparisons} comparisons_per_query={:.3} digest={}",
        comparisons as f64 / QUERY_COUNT as f64,
        result_digest.finalize(),
    );
    assert!(recall >= 0.50);
    let start = Instant::now();
    let mut timed_comparisons = 0;
    for _ in 0..rounds {
        for query in &queries {
            let (_, count) = black_box(search(black_box(query)));
            timed_comparisons += count;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let samples = rounds * QUERY_COUNT;
    assert_eq!(timed_comparisons, rounds * comparisons);
    println!(
        "samples={samples} elapsed_s={elapsed:.6} qps={:.2}",
        samples as f64 / elapsed,
    );
}
