//! Single-thread speed of the batched (prefill) GEMM kernels per weight format, on random tiles.
//! Run: cargo test --release --test kernel_bench -- --ignored --nocapture

use beebit::iq_fast::*;
use beebit::simd::*;
use std::time::Instant;

fn fill<T: Copy>(n: usize, seed: u64, fix: impl Fn(&mut T)) -> Vec<T> {
    let mut v: Vec<T> = (0..n).map(|_| unsafe { std::mem::zeroed() }).collect();
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
    let mut s = seed;
    for b in bytes.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (s >> 33) as u8;
    }
    v.iter_mut().for_each(fix);
    v
}

const H: u16 = 0x2000; // f16 ~0.0078

/// `H` in the shape of a tile's `d_f16` entry (one scale, or one per row of a sub-block).
trait Half {
    fn half() -> Self;
}
impl Half for u16 {
    fn half() -> Self {
        H
    }
}
impl Half for [u16; 4] {
    fn half() -> Self {
        [H; 4]
    }
}
fn half<T: Half>() -> T {
    T::half()
}

#[test]
#[ignore]
fn bench_prefill_gemm_kernels() {
    let shape: Vec<usize> = std::env::var("KB_SHAPE").unwrap_or("256,8,64".into()).split(",").map(|v| v.parse().unwrap()).collect();
    let (n_rg, bpr, b_cnt) = (shape[0], shape[1], shape[2]); // row groups of 4 rows, 256-col blocks, tokens
    let acts = fill::<Q8KBlock>(bpr * b_cnt, 7, |a| a.d = 0.01);
    let mut out = vec![[0.0f32; 4]; n_rg * b_cnt];
    let n = n_rg * bpr;
    let macs = (n_rg * 4 * bpr * 256 * b_cnt) as f64;
    // Small shapes are repeated: one run of them is too short to time.
    let reps = (2e8 / macs).ceil() as usize;
    // Best of 5 (the laptop throttles, the best run is the least disturbed one).
    let mut time = |name: &str, f: &mut dyn FnMut(&mut [[f32; 4]])| {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..reps {
                f(&mut out);
            }
            best = best.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        println!("{name:8} {:6.1} GMAC/s", macs / best / 1e9);
    };
    let q4 = fill::<Tile4x256Q4>(n, 1, |t| { t.d_f16 = [H; 4]; t.dmin_f16 = [H; 4]; });
    time("Q4_K", &mut |o| gemm_tile4_q4_batch_flat(&q4, bpr, b_cnt, &acts, o));
    let q5 = fill::<Tile4x256Q5K>(n, 2, |t| { t.d_f16 = [H; 4]; t.dmin_f16 = [H; 4]; });
    time("Q5_K", &mut |o| gemm_tile4_q5k_batch_flat(&q5, bpr, b_cnt, &acts, o));
    let q6 = fill::<Tile4x256Q6>(n, 3, |t| t.d_f16 = [H; 4]);
    time("Q6_K", &mut |o| gemm_tile4_q6_batch_flat(&q6, bpr, b_cnt, &acts, o));
    let q3 = fill::<Tile4x256Q3K>(n, 4, |t| t.d_f16 = [H; 4]);
    time("Q3_K", &mut |o| gemm_tile4_q3k_batch_flat(&q3, bpr, b_cnt, &acts, o));
    let q2 = fill::<Tile4x256Q2K>(n, 5, |t| { t.d_f16 = [H; 4]; t.dmin_f16 = [H; 4]; });
    time("Q2_K", &mut |o| gemm_tile4_q2k_batch_flat(&q2, bpr, b_cnt, &acts, o));
    let i4 = fill::<Tile4x256IQ4XS>(n, 6, |t| t.d_f16 = [H; 4]);
    time("IQ4_XS", &mut |o| gemm_tile4_iq4xs_batch_flat(&i4, bpr, b_cnt, &acts, o));
    let i3 = fill::<Tile4x256IQ3XXS>(n, 8, |t| t.d_f16 = [H; 4]);
    time("IQ3_XXS", &mut |o| gemm_tile4_iq3_batch_flat(&i3, bpr, b_cnt, &acts, o));
    let i3s = fill::<Tile4x256IQ3<true>>(n, 9, |t| t.d_f16 = [H; 4]);
    time("IQ3_S", &mut |o| gemm_tile4_iq3_batch_flat(&i3s, bpr, b_cnt, &acts, o));
    let i2 = fill::<Tile4x256IQ2XXS>(n, 10, |t| t.d_f16 = [H; 4]);
    time("IQ2_XXS", &mut |o| gemm_tile4_iq2_batch_flat(&i2, bpr, b_cnt, &acts, o));
    let i2x = fill::<Tile4x256IQ2XS>(n, 11, |t| t.d_f16 = [H; 4]);
    time("IQ2_XS", &mut |o| gemm_tile4_iq2_batch_flat(&i2x, bpr, b_cnt, &acts, o));
    let i2s = fill::<Tile4x256IQ2S>(n, 12, |t| t.d_f16 = [H; 4]);
    time("IQ2_S", &mut |o| gemm_tile4_iq2_batch_flat(&i2s, bpr, b_cnt, &acts, o));

    let u2 = fill::<Tile4x256IQ2U>(n, 16, |t| t.d_f16 = [H; 4]);
    time("IQ2 f", &mut |o| gemm_iq2u_batch_flat(&u2, bpr, b_cnt, &acts, o));
    let i1s = fill::<Tile4x256IQ1S>(n, 18, |t| t.d_f16 = [H; 4]);
    time("IQ1_S", &mut |o| gemm_tile4_iq2_batch_flat(&i1s, bpr, b_cnt, &acts, o));
    let u1 = fill::<Tile4x256IQ1U>(n, 19, |t| t.d_f16 = [H; 4]);
    time("IQ1 f", &mut |o| gemm_iq2u_batch_flat(&u1, bpr, b_cnt, &acts, o));
    let u3 = fill::<Tile4x256IQ3U<true>>(n, 17, |t| t.d_f16 = [H; 4]);
    time("IQ3 f", &mut |o| gemm_iq3u_batch_flat(&u3, bpr, b_cnt, &acts, o));

    // Q8_0-activation formats: batched kernel vs one GEMV per token (the old prefill path).
    let a0 = fill::<Q8_0SuperBlock>(bpr * b_cnt, 13, |a| a.d = [0.01; 8]);
    let mut tok = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
    for bi in 0..b_cnt {
        for b in 0..bpr {
            tok[bi * bpr + b] = a0[b * b_cnt + bi];
        }
    }
    let nl = fill::<Tile4x256IQ4NL>(n, 14, |t| t.d_f16 = [[H; 4]; 8]);
    time("IQ4_NL", &mut |o| gemm_tile4_iq4nl_batch_flat(&nl, bpr, b_cnt, &a0, o));
    time("IQ4_NL/1", &mut |o| {
        for j in 0..n_rg {
            for bi in 0..b_cnt {
                o[j * b_cnt + bi] = gemv_tile4_iq4nl(&nl[j * bpr..(j + 1) * bpr], &tok[bi * bpr..(bi + 1) * bpr]);
            }
        }
    });
    let q8 = fill::<Tile4x256Q8_0>(n, 15, |t| t.d_f16 = [[H; 4]; 8]);
    time("Q8_0", &mut |o| gemm_tile4_q8_0_batch_flat(&q8, bpr, b_cnt, &a0, o));
    time("Q8_0/1", &mut |o| {
        for j in 0..n_rg {
            for bi in 0..b_cnt {
                o[j * b_cnt + bi] = gemv_tile4_q8_0(&q8[j * bpr..(j + 1) * bpr], &tok[bi * bpr..(bi + 1) * bpr]);
            }
        }
    });
}

/// Single-thread decode (one token) speed of the packed and unpacked `IQ2` / `IQ3` kernels.
#[test]
#[ignore]
fn bench_decode_iq_kernels() {
    let (n_rg, bpr) = (2048usize, 8usize);
    let n = n_rg * bpr;
    let act = fill::<Q8KBlock>(bpr, 7, |a| a.d = 0.01);
    let macs = (n * 1024) as f64;
    let time = |name: &str, bytes: usize, f: &dyn Fn(usize) -> [f32; 4]| {
        let mut best = f64::MAX;
        let mut s = 0.0f32;
        for _ in 0..9 {
            let t = Instant::now();
            for j in 0..n_rg {
                s += f(j)[0];
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        std::hint::black_box(s);
        println!("{name:10} {:6.1} GMAC/s  {:5.1} GB/s  {bytes} B/tile", macs / best / 1e9, (n * bytes) as f64 / best / 1e9);
    };
    macro_rules! go {
        ($name:expr, $t:ty, $f:expr) => {{
            let v = fill::<$t>(n, 3, |t| t.d_f16 = std::array::from_fn(|_| half()));
            time($name, std::mem::size_of::<$t>(), &|j| $f(&v[j * bpr..(j + 1) * bpr], &act));
        }};
    }
    go!("Q4_K", Tile4x256Q4, gemv_tile4_q4);
    go!("Q5_K", Tile4x256Q5K, gemv_tile4_q5k);
    go!("Q6_K", Tile4x256Q6, gemv_tile4_q6);
    go!("Q2_K", Tile4x256Q2K, gemv_tile4_q2k);
    go!("Q3_K", Tile4x256Q3K, gemv_tile4_q3k);
    go!("IQ4_XS", Tile4x256IQ4XS, gemv_tile4_iq4xs);
    go!("IQ1_S", Tile4x256IQ1S, gemv_tile4_iq2);
    go!("IQ1_M", Tile4x256IQ1M, gemv_tile4_iq2);
    go!("IQ1 fast", Tile4x256IQ1U, gemv_iq2u);
    go!("IQ2_XXS", Tile4x256IQ2XXS, gemv_tile4_iq2);
    go!("IQ2_XS", Tile4x256IQ2XS, gemv_tile4_iq2);
    go!("IQ2_S", Tile4x256IQ2S, gemv_tile4_iq2);
    go!("IQ2 fast", Tile4x256IQ2U, gemv_iq2u);
    go!("IQ3_XXS", Tile4x256IQ3XXS, gemv_tile4_iq3);
    go!("IQ3_S", Tile4x256IQ3S, gemv_tile4_iq3);
    go!("IQ3XXS f", Tile4x256IQ3U<false>, gemv_iq3u);
    go!("IQ3S f", Tile4x256IQ3U<true>, gemv_iq3u);
    let act = fill::<Q8_0SuperBlock>(bpr, 7, |a| a.d = [0.01; 8]);
    macro_rules! go0 {
        ($name:expr, $t:ty, $f:expr) => {{
            let v = fill::<$t>(n, 3, |t| t.d_f16 = [[H; 4]; 8]);
            time($name, std::mem::size_of::<$t>(), &|j| $f(&v[j * bpr..(j + 1) * bpr], &act));
        }};
    }
    go0!("Q4_0", Tile4x256Q4_0, gemv_tile4_q4_0);
    go0!("Q5_0", Tile4x256Q5_0, gemv_tile4_q5_0);
    go0!("IQ4_NL", Tile4x256IQ4NL, gemv_tile4_iq4nl);
    go0!("Q8_0", Tile4x256Q8_0, gemv_tile4_q8_0);
}
