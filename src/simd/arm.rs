//! ARM kernels: one for `Q8_K` activations, one for `Q8_0` activations. A weight format only says how
//! its values are unpacked. One token and a batch run the same code, so both give the same bits, and
//! they equal the scalar kernels (exact integer sums, same float order). CPUs with the `dotprod`
//! instruction (Apple M1, Neoverse N1, Cortex-A76 and newer) are picked at run time.

use super::*;
use crate::iq_fast::{Tile4x256U3, IQ1_VALUES, IQ2_VALUES, IQ3S_VALUES, IQ3XXS_VALUES};

/// Tokens that share one unpacked piece of weights.
const TOKENS: usize = 16;

/// 32 weights of four rows: `[first or last 16 values][row]`.
type Rows = [[int8x16_t; 4]; 2];

/// Scales as `[piece][row]`, two pieces of 16 values or one of 32 (see [`ArmQ8k::HALVES`]).
type ScaleTable = [[u8; 4]; 16];

/// Minimums of four rows: a float scale and one integer per 32 values; for formats with one per 16
/// values that is the minimum of the last 16, and `first` is what the first 16 have more.
pub(crate) struct Mins {
    d: float32x4_t,
    all: [int16x8_t; 4],
    first: Option<[int16x8_t; 4]>,
}

pub(crate) trait ArmTile {
    /// Weights `32 s .. 32 s + 32` of the four rows; `ODD = s % 2`, known when compiling.
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows;
}

/// Integer scales per piece and one float scale per row (`Q8_K` activations).
pub(crate) trait ArmQ8k: ArmTile {
    /// Each 16 values have a scale of their own, not each 32.
    const HALVES: bool;
    /// Constant part of the float scale.
    const D_MUL: f32 = 1.0;
    /// Scales in the order the kernel reads them, for tiles that keep them row by row.
    #[inline(always)]
    unsafe fn table(&self) -> ScaleTable {
        [[0; 4]; 16]
    }
    /// Scales of piece `s`; `table` is what [`ArmQ8k::table`] gave.
    unsafe fn scales(&self, table: &ScaleTable, s: usize) -> [int32x4_t; 2];
    fn d(&self) -> &[u16; 4];
    #[inline(always)]
    unsafe fn mins(&self) -> Option<Mins> {
        None
    }
}

/// One float scale per 32 values and row (`Q8_0` activations).
pub(crate) trait ArmQ80: ArmTile {
    /// The pieces of a block are summed as a tree, not one after the other.
    const TREE: bool;
    fn d(&self) -> &[[u16; 4]; 8];
    fn mins(&self) -> Option<&[[u16; 4]; 8]> {
        None
    }
}

#[inline(always)]
unsafe fn f16x4(h: &[u16; 4]) -> float32x4_t {
    vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h.as_ptr())))
}

#[inline(always)]
unsafe fn u8x4(v: &[u8; 4]) -> int32x4_t {
    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(u32::from_le_bytes(*v) as u64)))))
}

#[inline(always)]
unsafe fn i8x4(v: &[i8; 4]) -> int32x4_t {
    let v = [v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8];
    vmovl_s16(vget_low_s16(vmovl_s8(vcreate_s8(u32::from_le_bytes(v) as u64))))
}

#[inline(always)]
unsafe fn load32(p: *const u8) -> [uint8x16_t; 2] {
    [vld1q_u8(p), vld1q_u8(p.add(16))]
}

/// The low or (`ODD`) high 4-bit values of bytes that hold two of them.
#[inline(always)]
unsafe fn nibble<const ODD: bool>(raw: uint8x16_t) -> uint8x16_t {
    if ODD {
        vshrq_n_u8::<4>(raw)
    } else {
        vandq_u8(raw, vdupq_n_u8(0x0F))
    }
}

// Macros, not closures: a closure may stay a real call in builds with many codegen units.

/// `[f(0), f(1)]`.
macro_rules! both {
    ($i:ident, $e:expr) => {
        [{ let $i = 0usize; $e }, { let $i = 1usize; $e }]
    };
}

/// `[f(0), f(1), f(2), f(3)]`.
macro_rules! four {
    ($i:ident, $e:expr) => {
        [{ let $i = 0usize; $e }, { let $i = 1usize; $e }, { let $i = 2usize; $e }, { let $i = 3usize; $e }]
    };
}

/// Builds [`Rows`] from `f(row) = 32 values`.
macro_rules! rows {
    ($r:ident, $e:expr) => {{
        let v: [[int8x16_t; 2]; 4] = four!($r, $e);
        both!(h, four!(i, v[i][h]))
    }};
}

#[inline(always)]
unsafe fn sum4(v: [int32x4_t; 4]) -> int32x4_t {
    vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]))
}

/// Dot products of four rows with 16 activations.
#[inline(always)]
unsafe fn dot16<const DOT: bool>(w: &[int8x16_t; 4], x: int8x16_t) -> int32x4_t {
    macro_rules! row {
        ($r:expr) => {
            if DOT {
                vdotq_s32(vdupq_n_s32(0), w[$r], x)
            } else {
                let lo = vmull_s8(vget_low_s8(w[$r]), vget_low_s8(x));
                vpadalq_s16(vpaddlq_s16(lo), vmull_high_s8(w[$r], x))
            }
        };
    }
    sum4([row!(0), row!(1), row!(2), row!(3)])
}

/// Dot products of four rows with 32 activations. Without `dotprod` two products are added in 16 bits:
/// activations are in `-127..=127`, so at most `2 * 128 * 127 = 32512`.
#[inline(always)]
unsafe fn dot32<const DOT: bool>(w: &Rows, xa: int8x16_t, xb: int8x16_t) -> int32x4_t {
    macro_rules! row {
        ($r:expr) => {
            if DOT {
                vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0][$r], xa), w[1][$r], xb)
            } else {
                let lo = vmull_s8(vget_low_s8(w[0][$r]), vget_low_s8(xa));
                let lo = vmlal_s8(lo, vget_low_s8(w[1][$r]), vget_low_s8(xb));
                let hi = vmlal_high_s8(vmull_high_s8(w[0][$r], xa), w[1][$r], xb);
                vpadalq_s16(vpaddlq_s16(lo), hi)
            }
        };
    }
    sum4([row!(0), row!(1), row!(2), row!(3)])
}

/// Dot products of four rows of 8 values with `x`.
#[inline(always)]
unsafe fn dot4_i16(w: &[int16x8_t; 4], x: int16x8_t) -> int32x4_t {
    sum4(four!(r, vmlal_high_s16(vmull_s16(vget_low_s16(w[r]), vget_low_s16(x)), w[r], x)))
}

/// Sum of the first 16 activations of each piece of 32.
#[inline(always)]
unsafe fn sums_of_first_16(a: &Q8KBlock) -> int16x8_t {
    macro_rules! two {
        ($s:expr) => {
            vpaddq_s16(
                vpaddlq_s8(vld1q_s8(a.qs.as_ptr().add(32 * $s))),
                vpaddlq_s8(vld1q_s8(a.qs.as_ptr().add(32 * $s + 32))),
            )
        };
    }
    vpaddq_s16(vpaddq_s16(two!(0), two!(2)), vpaddq_s16(two!(4), two!(6)))
}

#[inline(always)]
unsafe fn add_to(out: *mut [f32; 4], v: float32x4_t) {
    let out = out as *mut f32;
    vst1q_f32(out, vaddq_f32(vld1q_f32(out), v));
}

#[inline(always)]
unsafe fn q8k_body<T: ArmQ8k, const DOT: bool, const N: usize>(
    tiles: &[T],
    bpr: usize,
    b_cnt: usize,
    acts: &[Q8KBlock],
    out: &mut [[f32; 4]],
) {
    for b in 0..bpr {
        for j in 0..tiles.len() / bpr {
            let tile = tiles.get_unchecked(j * bpr + b);
            let mut d = f16x4(tile.d());
            if T::D_MUL != 1.0 {
                d = vmulq_n_f32(d, T::D_MUL);
            }
            let mins = tile.mins();
            let table = tile.table();
            // The entry function checked that both slices hold all `b_cnt` tokens.
            let (acts, out) = (acts.as_ptr().add(b * b_cnt), out.as_mut_ptr().add(j * b_cnt));
            let mut first = 0;
            while first < b_cnt {
                let n = if b_cnt - first < N { b_cnt - first } else { N };
                let (acts, out) = (acts.add(first), out.add(first));
                first += n;
                let mut isum = [vdupq_n_s32(0); N];
                macro_rules! piece {
                    ($s:expr, $odd:expr) => {{
                        let s: usize = $s;
                        let w = tile.weights::<$odd>(s);
                        let sc = tile.scales(&table, s);
                        for t in 0..n {
                            let i = isum.as_mut_ptr().add(t);
                            let x = (*acts.add(t)).qs.as_ptr().add(32 * s);
                            let (xa, xb) = (vld1q_s8(x), vld1q_s8(x.add(16)));
                            *i = if T::HALVES {
                                let lo = vmlaq_s32(*i, dot16::<DOT>(&w[0], xa), sc[0]);
                                vmlaq_s32(lo, dot16::<DOT>(&w[1], xb), sc[1])
                            } else {
                                vmlaq_s32(*i, dot32::<DOT>(&w, xa, xb), sc[0])
                            };
                        }
                    }};
                }
                for pair in 0..4 {
                    piece!(2 * pair, false);
                    piece!(2 * pair + 1, true);
                }
                for t in 0..n {
                    let a = &*acts.add(t);
                    if a.d == 0.0 {
                        continue;
                    }
                    let mut v = vmulq_f32(vmulq_n_f32(d, a.d), vcvtq_f32_s32(*isum.as_ptr().add(t)));
                    if let Some(mn) = &mins {
                        let mut m = dot4_i16(&mn.all, vld1q_s16(a.bsums.as_ptr()));
                        if let Some(first) = &mn.first {
                            m = vaddq_s32(m, dot4_i16(first, sums_of_first_16(a)));
                        }
                        v = vsubq_f32(v, vmulq_f32(vmulq_n_f32(mn.d, a.d), vcvtq_f32_s32(m)));
                    }
                    add_to(out.add(t), v);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn q80_body<T: ArmQ80, const DOT: bool, const N: usize>(
    tiles: &[T],
    bpr: usize,
    b_cnt: usize,
    acts: &[Q8_0SuperBlock],
    out: &mut [[f32; 4]],
) {
    for b in 0..bpr {
        for j in 0..tiles.len() / bpr {
            let tile = tiles.get_unchecked(j * bpr + b);
            // The entry function checked that both slices hold all `b_cnt` tokens.
            let (acts, out) = (acts.as_ptr().add(b * b_cnt), out.as_mut_ptr().add(j * b_cnt));
            let mut first = 0;
            while first < b_cnt {
                let n = if b_cnt - first < N { b_cnt - first } else { N };
                let (acts, out) = (acts.add(first), out.add(first));
                first += n;
                let mut v = [[vdupq_n_f32(0.0); 8]; N];
                macro_rules! piece {
                    ($s:expr, $odd:expr) => {{
                        let s: usize = $s;
                        let w = tile.weights::<$odd>(s);
                        let d = f16x4(&tile.d()[s]);
                        let m = match tile.mins() {
                            Some(m) => Some(f16x4(&m[s])),
                            None => None,
                        };
                        for t in 0..n {
                            let (a, v) = (&*acts.add(t), &mut *v.as_mut_ptr().add(t));
                            let x = a.qs.as_ptr().add(32 * s);
                            let dot = dot32::<DOT>(&w, vld1q_s8(x), vld1q_s8(x.add(16)));
                            v[s] = vmulq_f32(vmulq_n_f32(d, a.d[s]), vcvtq_f32_s32(dot));
                            if let Some(m) = m {
                                v[s] = vaddq_f32(v[s], vmulq_n_f32(vmulq_n_f32(m, a.d[s]), a.bsums[s] as f32));
                            }
                        }
                    }};
                }
                for pair in 0..4 {
                    piece!(2 * pair, false);
                    piece!(2 * pair + 1, true);
                }
                for t in 0..n {
                    let (v, o) = (&*v.as_ptr().add(t), out.add(t));
                    if T::TREE {
                        let even = vaddq_f32(vaddq_f32(v[0], v[4]), vaddq_f32(v[2], v[6]));
                        let odd = vaddq_f32(vaddq_f32(v[1], v[5]), vaddq_f32(v[3], v[7]));
                        add_to(o, vaddq_f32(even, odd));
                    } else {
                        for s in 0..8 {
                            add_to(o, v[s]);
                        }
                    }
                }
            }
        }
    }
}

macro_rules! entry {
    ($gemm:ident, $gemv:ident, $body:ident, $tile:ident, $act:ty) => {
        /// `out[j * b_cnt + t]` = row group `j` (`bpr` tiles) times token `t`, `acts[b * b_cnt + t]`.
        pub(crate) fn $gemm<T: $tile>(tiles: &[T], bpr: usize, b_cnt: usize, acts: &[$act], out: &mut [[f32; 4]]) {
            #[target_feature(enable = "neon,dotprod")]
            unsafe fn dot<T: $tile, const N: usize>(t: &[T], bpr: usize, n: usize, a: &[$act], o: &mut [[f32; 4]]) {
                $body::<T, true, N>(t, bpr, n, a, o)
            }
            if b_cnt == 0 {
                return;
            }
            let out = &mut out[..tiles.len() / bpr * b_cnt];
            assert!(tiles.len() % bpr == 0 && acts.len() >= bpr * b_cnt);
            out.fill([0.0; 4]);
            unsafe {
                match (std::arch::is_aarch64_feature_detected!("dotprod"), b_cnt) {
                    (true, 1) => dot::<T, 1>(tiles, bpr, 1, acts, out),
                    (true, _) => dot::<T, TOKENS>(tiles, bpr, b_cnt, acts, out),
                    (false, 1) => $body::<T, false, 1>(tiles, bpr, 1, acts, out),
                    (false, _) => $body::<T, false, TOKENS>(tiles, bpr, b_cnt, acts, out),
                }
            }
        }

        /// One row group times one token.
        #[inline]
        pub(crate) fn $gemv<T: $tile>(tiles: &[T], act: &[$act]) -> [f32; 4] {
            let n = tiles.len().min(act.len());
            let mut out = [[0.0f32; 4]];
            if n > 0 {
                $gemm(&tiles[..n], n, 1, &act[..n], &mut out);
            }
            out[0]
        }
    };
}
entry!(gemm_q8k_arm, gemv_q8k_arm, q8k_body, ArmQ8k, Q8KBlock);
entry!(gemm_q80_arm, gemv_q80_arm, q80_body, ArmQ80, Q8_0SuperBlock);

/// Bit `s` of each byte, moved to bit 4.
#[inline(always)]
unsafe fn bit_at_4(h: uint8x16_t, s: usize) -> uint8x16_t {
    vandq_u8(vshlq_u8(h, vdupq_n_s8(4 - s as i8)), vdupq_n_u8(0x10))
}

/// `$q(raw 16 bytes, high-bit bytes, piece) -> 16 weights` for formats with two 4-bit values per byte.
macro_rules! nibble_tile {
    ($t:ty, $self:ident, $r:ident, $high:expr, |$n:ident, $h:ident, $s:ident| $q:expr) => {
        impl ArmTile for $t {
            #[inline(always)]
            unsafe fn weights<const ODD: bool>(&$self, $s: usize) -> Rows {
                rows!($r, {
                    let raw = load32($self.qs[$s / 2][$r].as_ptr());
                    let high: [uint8x16_t; 2] = $high;
                    both!(i, {
                        let ($n, $h) = (nibble::<ODD>(raw[i]), high[i]);
                        $q
                    })
                })
            }
        }
    };
}
nibble_tile!(Tile4x256Q4, self, r, [vdupq_n_u8(0); 2], |n, _h, s| vreinterpretq_s8_u8(n));
nibble_tile!(Tile4x256Q4_1, self, r, [vdupq_n_u8(0); 2], |n, _h, s| vreinterpretq_s8_u8(n));
nibble_tile!(Tile4x256Q4_0, self, r, [vdupq_n_u8(0); 2], |n, _h, s| {
    vsubq_s8(vreinterpretq_s8_u8(n), vdupq_n_s8(8))
});
nibble_tile!(Tile4x256IQ4NL, self, r, [vdupq_n_u8(0); 2], |n, _h, s| {
    vqtbl1q_s8(vld1q_s8(crate::gguf::KVALUES_IQ4NL.as_ptr()), n)
});
nibble_tile!(Tile4x256Q5K, self, r, load32(self.qh[r].as_ptr()), |n, h, s| {
    vreinterpretq_s8_u8(vorrq_u8(n, bit_at_4(h, s)))
});
nibble_tile!(Tile4x256Q5_0, self, r, load32(self.qh[r].as_ptr()), |n, h, s| {
    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(n, bit_at_4(h, s))), vdupq_n_s8(16))
});

impl ArmTile for Tile4x256Q6 {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        let shift = vdupq_n_s8(4 - 2 * (s % 4) as i8);
        rows!(r, {
            let (lo, hi) = (load32(self.ql[s / 2][r].as_ptr()), load32(self.qh[s / 4][r].as_ptr()));
            both!(i, {
                let h = vandq_u8(vshlq_u8(hi[i], shift), vdupq_n_u8(0x30));
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(nibble::<ODD>(lo[i]), h)), vdupq_n_s8(32))
            })
        })
    }
}

macro_rules! byte_tile {
    ($($t:ty),*) => {$(
        impl ArmTile for $t {
            #[inline(always)]
            unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
                rows!(r, {
                    let p = self.qs[s][r].as_ptr();
                    [vld1q_s8(p), vld1q_s8(p.add(16))]
                })
            }
        }
    )*};
}
byte_tile!(Tile4x256Q8, Tile4x256Q8_0);

macro_rules! q8k_mins {
    ($($t:ty),*) => {$(
        impl ArmQ8k for $t {
            const HALVES: bool = false;
            #[inline(always)]
            unsafe fn scales(&self, _table: &ScaleTable, s: usize) -> [int32x4_t; 2] {
                [u8x4(&self.sc[s]), vdupq_n_s32(0)]
            }
            #[inline(always)]
            fn d(&self) -> &[u16; 4] {
                &self.d_f16
            }
            #[inline(always)]
            unsafe fn mins(&self) -> Option<Mins> {
                let all = four!(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(self.mn[r].as_ptr()))));
                Some(Mins { d: f16x4(&self.dmin_f16), all, first: None })
            }
        }
    )*};
}
q8k_mins!(Tile4x256Q4, Tile4x256Q5K);

macro_rules! q8k_halves {
    ($($t:ty),*) => {$(
        impl ArmQ8k for $t {
            const HALVES: bool = true;
            #[inline(always)]
            unsafe fn scales(&self, _table: &ScaleTable, s: usize) -> [int32x4_t; 2] {
                [i8x4(&self.sc[2 * s]), i8x4(&self.sc[2 * s + 1])]
            }
            #[inline(always)]
            fn d(&self) -> &[u16; 4] {
                &self.d_f16
            }
        }
    )*};
}
q8k_halves!(Tile4x256Q6, Tile4x256Q8);

// 2-bit and 3-bit formats and `IQ4_XS`. Their tiles keep the scales row by row.

/// `v` moved right by `$n` bits (left if negative), then masked.
macro_rules! bits {
    ($v:expr, $n:expr, $mask:expr) => {
        vandq_u8(vshlq_u8($v, vdupq_n_s8(-($n as i8))), vdupq_n_u8($mask))
    };
}

/// `[row][piece]` bytes to `[piece][row]`.
#[inline(always)]
unsafe fn by_piece(r: [uint8x16_t; 4]) -> ScaleTable {
    let (a, b) = (vzip1q_u8(r[0], r[2]), vzip1q_u8(r[1], r[3]));
    let (c, d) = (vzip2q_u8(r[0], r[2]), vzip2q_u8(r[1], r[3]));
    let mut t = [[0u8; 4]; 16];
    let p = t.as_mut_ptr() as *mut u8;
    vst1q_u8(p, vzip1q_u8(a, b));
    vst1q_u8(p.add(16), vzip2q_u8(a, b));
    vst1q_u8(p.add(32), vzip1q_u8(c, d));
    vst1q_u8(p.add(48), vzip2q_u8(c, d));
    t
}

/// The odd scales `2 s + 1` of 4-bit `s`, low half of each byte first.
#[inline(always)]
unsafe fn odd_scales(v: uint8x8_t) -> uint8x16_t {
    let v = vcombine_u8(v, v);
    let s = vzip1q_u8(nibble::<false>(v), nibble::<true>(v));
    vorrq_u8(vshlq_n_u8::<1>(s), vdupq_n_u8(1))
}

#[inline(always)]
unsafe fn low8(p: *const u8) -> uint8x16_t {
    vcombine_u8(vld1_u8(p), vdup_n_u8(0))
}

/// `$scale` reads four scales, signed or not; `$table` is the tile's [`ArmQ8k::table`].
macro_rules! q8k_by_row {
    ($t:ty $(, const $s:ident: $st:ty)*; $halves:expr, $mul:expr, $scale:ident, |$self:ident| $table:expr $(, $mins:item)?) => {
        impl$(<const $s: $st>)* ArmQ8k for $t {
            const HALVES: bool = $halves;
            const D_MUL: f32 = $mul;
            #[inline(always)]
            unsafe fn table(&$self) -> ScaleTable {
                $table
            }
            #[inline(always)]
            unsafe fn scales(&self, table: &ScaleTable, s: usize) -> [int32x4_t; 2] {
                if $halves {
                    [$scale(&table[2 * s]), $scale(&table[2 * s + 1])]
                } else {
                    [$scale(&table[s]), vdupq_n_s32(0)]
                }
            }
            #[inline(always)]
            fn d(&self) -> &[u16; 4] {
                &self.d_f16
            }
            $($mins)?
        }
    };
}

#[inline(always)]
unsafe fn s8x4(v: &[u8; 4]) -> int32x4_t {
    vmovl_s16(vget_low_s16(vmovl_s8(vcreate_s8(u32::from_le_bytes(*v) as u64))))
}

q8k_by_row!(Tile4x256Q2K; true, 1.0, u8x4, |self| {
    by_piece(four!(r, nibble::<false>(vld1q_u8(self.sc[r].as_ptr()))))
}, #[inline(always)]
unsafe fn mins(&self) -> Option<Mins> {
    let m = four!(r, nibble::<true>(vld1q_u8(self.sc[r].as_ptr())));
    let all = four!(r, vreinterpretq_s16_u16(vshrq_n_u16::<8>(vreinterpretq_u16_u8(m[r]))));
    let first = four!(r, {
        let even = vandq_u16(vreinterpretq_u16_u8(m[r]), vdupq_n_u16(0xFF));
        vsubq_s16(vreinterpretq_s16_u16(even), all[r])
    });
    Some(Mins { d: f16x4(&self.dmin_f16), all, first: Some(first) })
});
q8k_by_row!(Tile4x256Q3K; true, 1.0, s8x4, |self| {
    by_piece(four!(r, vld1q_u8(self.sc[r].as_ptr() as *const u8)))
});
q8k_by_row!(Tile4x256IQ4XS; false, 1.0, s8x4, |self| {
    by_piece(four!(r, low8(self.sc[r].as_ptr() as *const u8)))
});
q8k_by_row!(Tile4x256U3<ONE>, const ONE: bool; true, 0.125, u8x4, |self| {
    by_piece(four!(r, odd_scales(vld1_u8(self.sc[r].as_ptr()))))
});
q8k_by_row!(Tile4x256IQ3U<S>, const S: bool; false, iq3_d_mul::<S>(), u8x4, |self| {
    by_piece(four!(r, odd_scales(vcreate_u8(u32::from_le_bytes(self.sc[r]) as u64))))
});
q8k_by_row!(Tile4x256IQ3<S>, const S: bool; false, iq3_d_mul::<S>(), u8x4, |self| {
    by_piece(four!(r, low8(self.sc[r].as_ptr())))
});

impl<const F: u8, const N: usize> ArmQ8k for Tile4x256IQ2<F, N> {
    const HALVES: bool = true;
    const D_MUL: f32 = 0.125;
    #[inline(always)]
    unsafe fn table(&self) -> ScaleTable {
        let mut t = [[0; 4]; 16];
        for r in 0..4 {
            for s in 0..8 {
                let sc = iq2_parts(self, r, s).2;
                t[2 * s][r] = sc[0];
                t[2 * s + 1][r] = sc[1];
            }
        }
        t
    }
    #[inline(always)]
    unsafe fn scales(&self, table: &ScaleTable, s: usize) -> [int32x4_t; 2] {
        [u8x4(&table[2 * s]), u8x4(&table[2 * s + 1])]
    }
    #[inline(always)]
    fn d(&self) -> &[u16; 4] {
        &self.d_f16
    }
}

impl ArmTile for Tile4x256Q2K {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        rows!(r, {
            let raw = load32(self.qs[r].as_ptr().add(s / 4 * 32));
            both!(i, vreinterpretq_s8_u8(bits!(raw[i], 2 * (s % 4), 3)))
        })
    }
}

impl ArmTile for Tile4x256Q3K {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        rows!(r, {
            let (raw, high) = (load32(self.qs[r].as_ptr().add(s / 4 * 32)), load32(self.hm[r].as_ptr()));
            both!(i, {
                let q = vorrq_u8(bits!(raw[i], 2 * (s % 4), 3), bits!(high[i], s as i8 - 2, 4));
                vsubq_s8(vreinterpretq_s8_u8(q), vdupq_n_s8(4))
            })
        })
    }
}

impl ArmTile for Tile4x256IQ4XS {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        let values = vld1q_s8(crate::gguf::KVALUES_IQ4NL.as_ptr());
        rows!(r, {
            let raw = load32(self.qs[r].as_ptr().add(s / 2 * 32));
            both!(i, vqtbl1q_s8(values, nibble::<ODD>(raw[i])))
        })
    }
}

impl<const ONE: bool> ArmTile for Tile4x256U3<ONE> {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        let values = vld1q_s8(if ONE { IQ1_VALUES.as_ptr() } else { IQ2_VALUES.as_ptr() });
        rows!(r, {
            let (raw, neg) = (load32(self.qs[r].as_ptr().add(s / 4 * 32)), load32(self.neg[r].as_ptr()));
            both!(i, vqtbl1q_s8(values, vorrq_u8(bits!(raw[i], 2 * (s % 4), 3), bits!(neg[i], s as i8 - 2, 4))))
        })
    }
}

impl<const S: bool> ArmTile for Tile4x256IQ3U<S> {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        let values = vld1q_s8(if S { IQ3S_VALUES.as_ptr() } else { IQ3XXS_VALUES.as_ptr() });
        rows!(r, {
            let raw = load32(self.qs[r].as_ptr().add(s / 2 * 32));
            both!(i, vqtbl1q_s8(values, nibble::<ODD>(raw[i])))
        })
    }
}

/// 32 magnitudes with a sign bit each (set = negative).
#[inline(always)]
unsafe fn signed32(p: *const u8, mask: u32) -> [int8x16_t; 2] {
    let (v, bit) = (load32(p), vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201)));
    let m = vreinterpretq_u8_u32(vdupq_n_u32(mask));
    let index = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
    both!(i, {
        let neg = vtstq_u8(vqtbl1q_u8(m, vaddq_u8(index, vdupq_n_u8(2 * i as u8))), bit);
        vreinterpretq_s8_u8(vsubq_u8(veorq_u8(v[i], neg), neg))
    })
}

impl<const F: u8, const N: usize> ArmTile for Tile4x256IQ2<F, N> {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        rows!(r, {
            let (grid, mask, _) = iq2_parts(self, r, s);
            signed32(grid.as_ptr() as *const u8, mask)
        })
    }
}

impl<const S: bool> ArmTile for Tile4x256IQ3<S> {
    #[inline(always)]
    unsafe fn weights<const ODD: bool>(&self, s: usize) -> Rows {
        rows!(r, {
            let mut grid = [0u32; 8];
            for k in 0..8 {
                grid[k] = iq3_grid(self, r, s, k);
            }
            signed32(grid.as_ptr() as *const u8, self.signs[r][s])
        })
    }
}

macro_rules! q80_tile {
    ($t:ty, $tree:expr $(, $m:ident)?) => {
        impl ArmQ80 for $t {
            const TREE: bool = $tree;
            #[inline(always)]
            fn d(&self) -> &[[u16; 4]; 8] {
                &self.d_f16
            }
            $(
                #[inline(always)]
                fn mins(&self) -> Option<&[[u16; 4]; 8]> {
                    Some(&self.$m)
                }
            )?
        }
    };
}
q80_tile!(Tile4x256Q4_0, false);
q80_tile!(Tile4x256Q4_1, false, m_f16);
q80_tile!(Tile4x256Q5_0, false);
q80_tile!(Tile4x256Q8_0, true);
q80_tile!(Tile4x256IQ4NL, true);

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    fn values(seed: &mut u32) -> ([i8; 256], [i32; 8]) {
        let qs: [i8; 256] = std::array::from_fn(|_| (random(seed) % 255) as u8 as i32 - 127).map(|v| v as i8);
        (qs, std::array::from_fn(|s| qs[32 * s..32 * s + 32].iter().map(|&v| v as i32).sum()))
    }

    fn scale(seed: &mut u32) -> f32 {
        if random(seed) % 9 == 0 { 0.0 } else { (random(seed) % 1000) as f32 * 1e-4 }
    }

    /// Every ARM kernel gives the bits of the scalar one, for one token and for a batch.
    #[test]
    fn arm_kernels_equal_scalar() {
        const ROWS: usize = 3;
        const BLOCKS: usize = 2;
        let mut seed = 0x1234_5678u32;
        let q8k: Vec<Q8KBlock> = (0..BLOCKS * 40)
            .map(|_| {
                let (qs, sums) = values(&mut seed);
                Q8KBlock { qs, bsums: sums.map(|v| v as i16), d: scale(&mut seed) }
            })
            .collect();
        let q80: Vec<Q8_0SuperBlock> = (0..BLOCKS * 40)
            .map(|_| {
                let (qs, bsums) = values(&mut seed);
                Q8_0SuperBlock { qs, bsums, d: std::array::from_fn(|_| scale(&mut seed)) }
            })
            .collect();
        macro_rules! check {
            ($t:ty, $acts:ident, $gemm:ident, $gemv:ident, $scalar:expr $(, $f16:ident)+; $fix:expr) => {{
                let tiles: Vec<$t> = (0..ROWS * BLOCKS)
                    .map(|_| {
                        let mut tile = std::mem::MaybeUninit::<$t>::uninit();
                        // Any bytes are a valid tile; only the f16 scales must be finite.
                        let mut tile = unsafe {
                            let p = tile.as_mut_ptr() as *mut u8;
                            for i in 0..std::mem::size_of::<$t>() {
                                p.add(i).write(random(&mut seed) as u8);
                            }
                            tile.assume_init()
                        };
                        $(for d in unsafe {
                            let n = std::mem::size_of_val(&tile.$f16) / 2;
                            std::slice::from_raw_parts_mut(&mut tile.$f16 as *mut _ as *mut u16, n)
                        } {
                            *d = f32_to_f16((random(&mut seed) % 2000) as f32 * 1e-3 - 1.0);
                        })+
                        let fix: fn(&mut $t) = $fix;
                        fix(&mut tile);
                        tile
                    })
                    .collect();
                for n in [1usize, 2, 16, 37] {
                    let acts = &$acts[..BLOCKS * n];
                    let mut out = vec![[f32::NAN; 4]; ROWS * n];
                    $gemm(&tiles, BLOCKS, n, acts, &mut out);
                    for j in 0..ROWS {
                        let row = &tiles[j * BLOCKS..(j + 1) * BLOCKS];
                        for t in 0..n {
                            let act: Vec<_> = (0..BLOCKS).map(|b| acts[b * n + t]).collect();
                            let want = $scalar(row, &act).map(f32::to_bits);
                            assert_eq!(out[j * n + t].map(f32::to_bits), want, "{} batch {n}", stringify!($t));
                            assert_eq!($gemv(row, &act).map(f32::to_bits), want, "{} one token", stringify!($t));
                        }
                    }
                }
            }};
        }
        check!(Tile4x256Q4, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_q4_scalar, d_f16, dmin_f16; |_| ());
        check!(Tile4x256Q5K, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_q5k_scalar, d_f16, dmin_f16; |_| ());
        check!(Tile4x256Q6, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_q6_scalar, d_f16; |_| ());
        check!(Tile4x256Q8, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_q8_scalar, d_f16; |_| ());
        check!(Tile4x256Q4_0, q80, gemm_q80_arm, gemv_q80_arm, gemv_tile4_q4_0_scalar, d_f16; |_| ());
        check!(Tile4x256Q4_1, q80, gemm_q80_arm, gemv_q80_arm, gemv_tile4_q4_1_scalar, d_f16, m_f16; |_| ());
        check!(Tile4x256Q5_0, q80, gemm_q80_arm, gemv_q80_arm, gemv_tile4_q5_0_scalar, d_f16; |_| ());
        check!(Tile4x256Q8_0, q80, gemm_q80_arm, gemv_q80_arm, gemv_tile4_q8_0_scalar, d_f16; |_| ());
        check!(Tile4x256IQ4NL, q80, gemm_q80_arm, gemv_q80_arm, gemv_tile4_iq4nl_scalar, d_f16; |_| ());
        check!(Tile4x256Q2K, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_q2k_scalar, d_f16, dmin_f16; |_| ());
        check!(Tile4x256Q3K, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_q3k_scalar, d_f16; |_| ());
        check!(Tile4x256IQ4XS, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq4xs_scalar, d_f16; |_| ());
        check!(Tile4x256IQ2U, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_iq2u_scalar, d_f16; |t| {
            // Magnitude code 3 does not exist.
            t.qs.iter_mut().flatten().for_each(|q| *q &= !(*q & (*q >> 1) & 0x55));
        });
        check!(Tile4x256IQ1U, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_iq2u_scalar, d_f16; |t| {
            t.qs.iter_mut().flatten().for_each(|q| *q &= !(*q & (*q >> 1) & 0x55));
        });
        check!(Tile4x256IQ1S, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq2_scalar, d_f16; |_| ());
        check!(Tile4x256IQ1M, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq2_scalar, d_f16; |_| ());
        check!(Tile4x256IQ3U<false>, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_iq3u_scalar::<false>, d_f16; |_| ());
        check!(Tile4x256IQ3U<true>, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_iq3u_scalar::<true>, d_f16; |_| ());
        check!(Tile4x256IQ2XXS, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq2xxs_scalar, d_f16; |_| ());
        check!(Tile4x256IQ2XS, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq2xs_scalar, d_f16; |_| ());
        check!(Tile4x256IQ2S, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq2s_scalar, d_f16; |_| ());
        check!(Tile4x256IQ3XXS, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq3xxs_scalar, d_f16; |_| ());
        check!(Tile4x256IQ3S, q8k, gemm_q8k_arm, gemv_q8k_arm, gemv_tile4_iq3s_scalar, d_f16; |_| ());
    }
}
