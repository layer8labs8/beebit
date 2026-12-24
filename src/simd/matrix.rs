//! [`TiledMatrix`]: a weight matrix in any tile format, with packing from GGUF bytes and the
//! matrix-vector (`gemv`) and matrix-batch (`gemm`) entry points.

use super::*;

/// Repacked 2D Matrix stored in contiguous cache-aligned `Tile4x256Q3`, `Tile4x256Q4`,
/// `Tile4x256Q6` or `Tile4x256Q8` slabs.
#[derive(Clone)]
pub enum TiledMatrix {
    I2S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        scale: f32,
        data: AlignedBytes,
    },
    Q3 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q4_0 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q4_1 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q4 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q5_0 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `Q5_1`: `w = d * q + m = d * (q - 16) + (m + 16 d)`, kept as `Q5_0` tiles plus one
    /// offset `m + 16 d` per `[tile][32-value sub-block][row]`.
    Q5_1 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
        offsets: Vec<[[f32; 4]; 8]>,
    },
    /// Exact GGUF `Q3_K` (original bits and scales), dotted with `Q8_K` activations.
    Q3K {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `Q2_K` (original bits and scales), dotted with `Q8_K` activations.
    Q2K {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ4_XS` (grid indices and scales kept), dotted with `Q8_K` activations.
    IQ4XS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ1_S` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ1S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ1_M` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ1M {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ2_XXS` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ2XXS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ2_XS` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ2XS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ2_S` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ2S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ3_XXS` (grid indices, signs and scales kept), dotted with `Q8_K` activations.
    IQ3XXS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ3_S` (grid indices, signs and scales kept), dotted with `Q8_K` activations.
    IQ3S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// `IQ1_S` or `IQ1_M` with the weights unpacked to 3-bit codes (same values, faster decode).
    IQ1U {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Any `IQ2` format with the weights unpacked to 3-bit codes (same values, faster decode).
    IQ2U {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// `IQ3_XXS` with the weights unpacked to 4-bit codes (same values, faster decode).
    IQ3XXSU {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// `IQ3_S` with the weights unpacked to 4-bit codes (same values, faster decode).
    IQ3SU {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ4_NL` (grid indices and scales kept), dotted with `Q8_0` activations.
    IQ4NL {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `Q8_0` (scales and int8 weights kept), dotted with `Q8_0` activations.
    Q8_0 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q5K {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q6 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q8 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
}

impl TiledMatrix {
    #[inline]
    pub fn empty() -> Self {
        Self::Q4 {
            rows: 0,
            cols: 0,
            padded_rows: 0,
            blocks_per_row: 0,
            data: AlignedBytes::zeroed(0),
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match *self {
            Self::I2S { rows, .. }
            | Self::Q3 { rows, .. }
            | Self::Q4_0 { rows, .. }
            | Self::Q4_1 { rows, .. }
            | Self::Q4 { rows, .. }
            | Self::Q5_0 { rows, .. }
            | Self::Q5_1 { rows, .. }
            | Self::Q8_0 { rows, .. }
            | Self::IQ4NL { rows, .. }
            | Self::Q3K { rows, .. }
            | Self::Q2K { rows, .. }
            | Self::IQ4XS { rows, .. }
            | Self::IQ2XXS { rows, .. }
            | Self::IQ2XS { rows, .. }
            | Self::IQ2S { rows, .. }
            | Self::IQ1S { rows, .. }
            | Self::IQ1M { rows, .. }
            | Self::IQ3XXS { rows, .. }
            | Self::IQ3S { rows, .. }
            | Self::IQ2U { rows, .. }
            | Self::IQ1U { rows, .. }
            | Self::IQ3XXSU { rows, .. }
            | Self::IQ3SU { rows, .. }
            | Self::Q5K { rows, .. }
            | Self::Q6 { rows, .. }
            | Self::Q8 { rows, .. } => rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match *self {
            Self::I2S { cols, .. }
            | Self::Q3 { cols, .. }
            | Self::Q4_0 { cols, .. }
            | Self::Q4_1 { cols, .. }
            | Self::Q4 { cols, .. }
            | Self::Q5_0 { cols, .. }
            | Self::Q5_1 { cols, .. }
            | Self::Q8_0 { cols, .. }
            | Self::IQ4NL { cols, .. }
            | Self::Q3K { cols, .. }
            | Self::Q2K { cols, .. }
            | Self::IQ4XS { cols, .. }
            | Self::IQ2XXS { cols, .. }
            | Self::IQ2XS { cols, .. }
            | Self::IQ2S { cols, .. }
            | Self::IQ1S { cols, .. }
            | Self::IQ1M { cols, .. }
            | Self::IQ3XXS { cols, .. }
            | Self::IQ3S { cols, .. }
            | Self::IQ2U { cols, .. }
            | Self::IQ1U { cols, .. }
            | Self::IQ3XXSU { cols, .. }
            | Self::IQ3SU { cols, .. }
            | Self::Q5K { cols, .. }
            | Self::Q6 { cols, .. }
            | Self::Q8 { cols, .. } => cols,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Q5_1 { data, offsets, .. } => data.len() + std::mem::size_of_val(offsets.as_slice()),
            Self::I2S { data, .. }
            | Self::Q3 { data, .. }
            | Self::Q4_0 { data, .. }
            | Self::Q4_1 { data, .. }
            | Self::Q4 { data, .. }
            | Self::Q5_0 { data, .. }
            | Self::Q8_0 { data, .. }
            | Self::IQ4NL { data, .. }
            | Self::Q3K { data, .. }
            | Self::Q2K { data, .. }
            | Self::IQ4XS { data, .. }
            | Self::IQ2XXS { data, .. }
            | Self::IQ2XS { data, .. }
            | Self::IQ2S { data, .. }
            | Self::IQ1S { data, .. }
            | Self::IQ1M { data, .. }
            | Self::IQ3XXS { data, .. }
            | Self::IQ3S { data, .. }
            | Self::IQ2U { data, .. }
            | Self::IQ1U { data, .. }
            | Self::IQ3XXSU { data, .. }
            | Self::IQ3SU { data, .. }
            | Self::Q5K { data, .. }
            | Self::Q6 { data, .. }
            | Self::Q8 { data, .. } => data.len(),
        }
    }

    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        match *self {
            Self::I2S { blocks_per_row, .. }
            | Self::Q3 { blocks_per_row, .. }
            | Self::Q4_0 { blocks_per_row, .. }
            | Self::Q4_1 { blocks_per_row, .. }
            | Self::Q4 { blocks_per_row, .. }
            | Self::Q5_0 { blocks_per_row, .. }
            | Self::Q5_1 { blocks_per_row, .. }
            | Self::Q8_0 { blocks_per_row, .. }
            | Self::IQ4NL { blocks_per_row, .. }
            | Self::Q3K { blocks_per_row, .. }
            | Self::Q2K { blocks_per_row, .. }
            | Self::IQ4XS { blocks_per_row, .. }
            | Self::IQ2XXS { blocks_per_row, .. }
            | Self::IQ2XS { blocks_per_row, .. }
            | Self::IQ2S { blocks_per_row, .. }
            | Self::IQ1S { blocks_per_row, .. }
            | Self::IQ1M { blocks_per_row, .. }
            | Self::IQ3XXS { blocks_per_row, .. }
            | Self::IQ3S { blocks_per_row, .. }
            | Self::IQ2U { blocks_per_row, .. }
            | Self::IQ1U { blocks_per_row, .. }
            | Self::IQ3XXSU { blocks_per_row, .. }
            | Self::IQ3SU { blocks_per_row, .. }
            | Self::Q5K { blocks_per_row, .. }
            | Self::Q6 { blocks_per_row, .. }
            | Self::Q8 { blocks_per_row, .. } => blocks_per_row,
        }
    }

    #[inline]
    pub fn uses_q8_0_act(&self) -> bool {
        matches!(self, Self::Q4_0 { .. } | Self::Q4_1 { .. } | Self::Q5_0 { .. } | Self::Q5_1 { .. } | Self::Q8_0 { .. } | Self::IQ4NL { .. })
    }

    #[inline]
    pub fn supports_q8_0_act(&self) -> bool {
        matches!(
            self,
            Self::Q4_0 { .. } | Self::Q4_1 { .. } | Self::Q4 { .. } | Self::Q5_0 { .. } | Self::Q5_1 { .. } | Self::Q8_0 { .. } | Self::IQ4NL { .. }
        )
    }

    /// No kernel reads the transposed copies since `Q4_K` has the lane order.
    #[inline]
    pub fn needs_transposed_q8k(&self) -> bool {
        false
    }

    #[inline]
    pub fn same_tile_kind(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Self::Q4 { .. }, Self::Q4 { .. })
                | (Self::Q4_0 { .. }, Self::Q4_0 { .. })
                | (Self::Q4_1 { .. }, Self::Q4_1 { .. })
                | (Self::Q5_0 { .. }, Self::Q5_0 { .. })
                | (Self::Q8_0 { .. }, Self::Q8_0 { .. })
                | (Self::IQ4NL { .. }, Self::IQ4NL { .. })
                | (Self::Q3K { .. }, Self::Q3K { .. })
                | (Self::Q2K { .. }, Self::Q2K { .. })
                | (Self::IQ4XS { .. }, Self::IQ4XS { .. })
                | (Self::IQ2XXS { .. }, Self::IQ2XXS { .. })
                | (Self::IQ2XS { .. }, Self::IQ2XS { .. })
                | (Self::IQ2S { .. }, Self::IQ2S { .. })
                | (Self::IQ1S { .. }, Self::IQ1S { .. })
                | (Self::IQ1M { .. }, Self::IQ1M { .. })
                | (Self::IQ3XXS { .. }, Self::IQ3XXS { .. })
                | (Self::IQ3S { .. }, Self::IQ3S { .. })
                | (Self::IQ2U { .. }, Self::IQ2U { .. })
                | (Self::IQ1U { .. }, Self::IQ1U { .. })
                | (Self::IQ3XXSU { .. }, Self::IQ3XXSU { .. })
                | (Self::IQ3SU { .. }, Self::IQ3SU { .. })
                | (Self::Q5K { .. }, Self::Q5K { .. })
                | (Self::Q3 { .. }, Self::Q3 { .. })
        )
    }

    #[inline]
    pub fn num_row_groups(&self) -> usize {
        match *self {
            Self::I2S { padded_rows, .. }
            | Self::Q3 { padded_rows, .. }
            | Self::Q4_0 { padded_rows, .. }
            | Self::Q4_1 { padded_rows, .. }
            | Self::Q4 { padded_rows, .. }
            | Self::Q5_0 { padded_rows, .. }
            | Self::Q5_1 { padded_rows, .. }
            | Self::Q8_0 { padded_rows, .. }
            | Self::IQ4NL { padded_rows, .. }
            | Self::Q3K { padded_rows, .. }
            | Self::Q2K { padded_rows, .. }
            | Self::IQ4XS { padded_rows, .. }
            | Self::IQ2XXS { padded_rows, .. }
            | Self::IQ2XS { padded_rows, .. }
            | Self::IQ2S { padded_rows, .. }
            | Self::IQ1S { padded_rows, .. }
            | Self::IQ1M { padded_rows, .. }
            | Self::IQ3XXS { padded_rows, .. }
            | Self::IQ3S { padded_rows, .. }
            | Self::IQ2U { padded_rows, .. }
            | Self::IQ1U { padded_rows, .. }
            | Self::IQ3XXSU { padded_rows, .. }
            | Self::IQ3SU { padded_rows, .. }
            | Self::Q5K { padded_rows, .. }
            | Self::Q6 { padded_rows, .. }
            | Self::Q8 { padded_rows, .. } => padded_rows / 4,
        }
    }

    /// Packs a raw GGUF tensor into 4x256 tiles (zero-padding trailing columns when `cols % 256 != 0`,
    /// e.g. Qwen2.5-0.5B `hidden_size = 896`). Native BitNet `I2_S` (type 36) is kept in 2.0-bit
    /// `Tile4x256I2S`; native `Q4_0` / `Q4_1` are kept in exact `Tile4x256Q4_0` / `Tile4x256Q4_1`.
    pub fn from_gguf_raw(
        raw: &[u8],
        dtype: GgmlType,
        rows: usize,
        cols: usize,
        prefer_q4: bool,
    ) -> Self {
        assert_eq!(cols % 32, 0, "TiledMatrix cols ({cols}) must be divisible by 32");
        if dtype == GgmlType::I2S && cols % 256 == 0 {
            let (data, padded_rows, blocks_per_row, scale) =
                crate::tmac::pack_i2s_from_raw(raw, rows, cols);
            Self::I2S {
                rows,
                cols,
                padded_rows,
                blocks_per_row,
                scale,
                data,
            }
        } else if dtype == GgmlType::Q4_0 {
            Self::pack_q4_0_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::IQ4NL && !prefer_q4 {
            Self::pack_iq4nl_tiles_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q4_1 {
            Self::pack_q4_1_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q5_0 {
            Self::pack_q5_0_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q5_1 {
            Self::pack_q5_1_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q3K && cols % 256 == 0 {
            Self::pack_q3k_tiles_from_raw(raw, rows, cols)
        } else if cols % 256 == 0 && is_iq123(dtype) && iq_unpack() {
            match dtype {
                GgmlType::IQ1S => Self::unpack_iq1_from_raw::<false>(raw, rows, cols),
                GgmlType::IQ1M => Self::unpack_iq1_from_raw::<true>(raw, rows, cols),
                GgmlType::IQ2XXS => Self::unpack_iq2_from_raw::<0>(raw, rows, cols),
                GgmlType::IQ2XS => Self::unpack_iq2_from_raw::<1>(raw, rows, cols),
                GgmlType::IQ2S => Self::unpack_iq2_from_raw::<2>(raw, rows, cols),
                GgmlType::IQ3XXS => Self::unpack_iq3_from_raw::<false>(raw, rows, cols),
                _ => Self::unpack_iq3_from_raw::<true>(raw, rows, cols),
            }
        } else if dtype == GgmlType::IQ1S && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<3, 48>(raw, rows, cols)
        } else if dtype == GgmlType::IQ1M && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<4, 56>(raw, rows, cols)
        } else if dtype == GgmlType::IQ2XXS && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<0, 64>(raw, rows, cols)
        } else if dtype == GgmlType::IQ2XS && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<1, 72>(raw, rows, cols)
        } else if dtype == GgmlType::IQ2S && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<2, 80>(raw, rows, cols)
        } else if dtype == GgmlType::IQ3XXS && cols % 256 == 0 {
            Self::pack_iq3_tiles_from_raw::<false>(raw, rows, cols)
        } else if dtype == GgmlType::IQ3S && cols % 256 == 0 {
            Self::pack_iq3_tiles_from_raw::<true>(raw, rows, cols)
        } else if dtype == GgmlType::IQ4XS && cols % 256 == 0 {
            Self::pack_iq4xs_tiles_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q2K && cols % 256 == 0 {
            Self::pack_q2k_tiles_from_raw(raw, rows, cols)
        } else if !prefer_q4 && dtype == GgmlType::Q8_0 {
            Self::pack_q8_0_tiles_from_raw(raw, rows, cols)
        } else if !prefer_q4 && dtype == GgmlType::Q5K && cols % 256 == 0 {
            Self::pack_q5k_from_raw(raw, rows, cols)
        } else if !prefer_q4 && dtype == GgmlType::Q6K && cols % 256 == 0 {
            Self::pack_q6_from_raw(raw, rows, cols)
        } else if !prefer_q4
            && matches!(
                dtype,
                GgmlType::Q8_0 | GgmlType::Q6K | GgmlType::F16 | GgmlType::BF16 | GgmlType::F32
            )
        {
            Self::pack_q8_from_raw(raw, dtype, rows, cols)
        } else {
            Self::pack_q4_from_raw(raw, dtype, rows, cols)
        }
    }

    /// Exact repack of GGUF `Q4_0` rows into `Tile4x256Q4_0` (preserves every original FP16 scale
    /// and 4-bit nibble; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    pub fn pack_q4_0_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 18;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4_0>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4_0, n_tiles)
        };

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let row_base = r * row_raw_bytes;
                    for pair in 0..4 {
                        let s0 = 2 * pair;
                        let s1 = s0 + 1;
                        let g0 = b * 8 + s0;
                        let g1 = b * 8 + s1;
                        let mut n0 = [0u8; 32];
                        let mut n1 = [0u8; 32];
                        if g0 < total_sub {
                            let blk = &raw[row_base + g0 * 18..row_base + g0 * 18 + 18];
                            tile.d_f16[s0][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qs = &blk[2..18];
                            for j in 0..16 {
                                n0[j] = qs[j] & 0x0F;
                                n0[j + 16] = qs[j] >> 4;
                            }
                        }
                        if g1 < total_sub {
                            let blk = &raw[row_base + g1 * 18..row_base + g1 * 18 + 18];
                            tile.d_f16[s1][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qs = &blk[2..18];
                            for j in 0..16 {
                                n1[j] = qs[j] & 0x0F;
                                n1[j + 16] = qs[j] >> 4;
                            }
                        }
                        for j in 0..32 {
                            tile.qs[pair][r_local][j] = (n0[j] & 0x0F) | ((n1[j] & 0x0F) << 4);
                        }
                    }
                }
            }
        }
        Self::Q4_0 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q4_1` rows into `Tile4x256Q4_1` (preserves every original FP16
    /// scale, FP16 min, and 4-bit nibble; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    pub fn pack_q4_1_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 20;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4_1>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4_1, n_tiles)
        };

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let row_base = r * row_raw_bytes;
                    for pair in 0..4 {
                        let s0 = 2 * pair;
                        let s1 = s0 + 1;
                        let g0 = b * 8 + s0;
                        let g1 = b * 8 + s1;
                        let mut n0 = [0u8; 32];
                        let mut n1 = [0u8; 32];
                        if g0 < total_sub {
                            let blk = &raw[row_base + g0 * 20..row_base + g0 * 20 + 20];
                            tile.d_f16[s0][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            tile.m_f16[s0][r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                            let qs = &blk[4..20];
                            for j in 0..16 {
                                n0[j] = qs[j] & 0x0F;
                                n0[j + 16] = qs[j] >> 4;
                            }
                        }
                        if g1 < total_sub {
                            let blk = &raw[row_base + g1 * 20..row_base + g1 * 20 + 20];
                            tile.d_f16[s1][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            tile.m_f16[s1][r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                            let qs = &blk[4..20];
                            for j in 0..16 {
                                n1[j] = qs[j] & 0x0F;
                                n1[j + 16] = qs[j] >> 4;
                            }
                        }
                        for j in 0..32 {
                            tile.qs[pair][r_local][j] = (n0[j] & 0x0F) | ((n1[j] & 0x0F) << 4);
                        }
                    }
                }
            }
        }
        Self::Q4_1 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q5_0` rows into `Tile4x256Q5_0` (preserves every original FP16 scale
    /// and 5-bit unsigned weight; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    pub fn pack_q5_0_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 22;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q5_0>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q5_0, n_tiles)
        };

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let row_base = r * row_raw_bytes;
                    let mut hi_bytes = [0u8; 32];
                    for pair in 0..4 {
                        let s0 = 2 * pair;
                        let s1 = s0 + 1;
                        let g0 = b * 8 + s0;
                        let g1 = b * 8 + s1;
                        let mut n0 = [0u8; 32];
                        let mut n1 = [0u8; 32];
                        if g0 < total_sub {
                            let blk = &raw[row_base + g0 * 22..row_base + g0 * 22 + 22];
                            tile.d_f16[s0][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                            let qs = &blk[6..22];
                            for j in 0..16 {
                                n0[j] = qs[j] & 0x0F;
                                n0[j + 16] = qs[j] >> 4;
                                hi_bytes[j] |= (((qh >> j) & 1) as u8) << s0;
                                hi_bytes[j + 16] |= (((qh >> (j + 16)) & 1) as u8) << s0;
                            }
                        }
                        if g1 < total_sub {
                            let blk = &raw[row_base + g1 * 22..row_base + g1 * 22 + 22];
                            tile.d_f16[s1][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                            let qs = &blk[6..22];
                            for j in 0..16 {
                                n1[j] = qs[j] & 0x0F;
                                n1[j + 16] = qs[j] >> 4;
                                hi_bytes[j] |= (((qh >> j) & 1) as u8) << s1;
                                hi_bytes[j + 16] |= (((qh >> (j + 16)) & 1) as u8) << s1;
                            }
                        }
                        for j in 0..32 {
                            tile.qs[pair][r_local][j] = (n0[j] & 0x0F) | ((n1[j] & 0x0F) << 4);
                        }
                    }
                    tile.qh[r_local] = hi_bytes;
                }
            }
        }
        Self::Q5_0 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q5_1` rows: the 5-bit values and scales as `Q5_0` tiles, the mins as
    /// offsets (see [`TiledMatrix::Q5_1`]).
    pub fn pack_q5_1_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        // `Q5_1` blocks are `Q5_0` blocks with `m` after `d`.
        let mut q5_0 = Vec::with_capacity(raw.len() / 24 * 22);
        for blk in raw.chunks_exact(24) {
            q5_0.extend_from_slice(&blk[..2]);
            q5_0.extend_from_slice(&blk[4..]);
        }
        let Self::Q5_0 { rows, cols, padded_rows, blocks_per_row, data } = Self::pack_q5_0_from_raw(&q5_0, rows, cols) else {
            unreachable!()
        };
        let total_sub = cols / 32;
        let mut offsets = vec![[[0.0f32; 4]; 8]; padded_rows / 4 * blocks_per_row];
        for (i, blk) in raw.chunks_exact(24).take(rows * total_sub).enumerate() {
            let (r, sub) = (i / total_sub, i % total_sub);
            let d = crate::gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let m = crate::gguf::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            offsets[r / 4 * blocks_per_row + sub / 8][sub % 8][r % 4] = m + 16.0 * d;
        }
        Self::Q5_1 { rows, cols, padded_rows, blocks_per_row, data, offsets }
    }

    /// Exact repack of GGUF `Q3_K` rows (110 bytes per 256) into `Tile4x256Q3K`.
    pub fn pack_q3k_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q3K>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q3K, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * 110;
                    let blk = &raw[o..o + 110];
                    q3k_pack_row(blk, tile, r_local);
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[108], blk[109]]);
                }
            }
        }
        Self::Q3K { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `IQ2_XXS` (`F = 0`), `IQ2_XS` (`F = 1`), `IQ2_S` (`F = 2`), `IQ1_S` (`F = 3`) or `IQ1_M`
    /// (`F = 4`) rows into `Tile4x256IQ2<F, N>`: each row's block bytes after `d` are kept unchanged.
    pub fn pack_iq2_tiles_from_raw<const F: u8, const N: usize>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let bs = if F == 4 { N } else { N + 2 };
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ2<F, N>>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ2<F, N>, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * bs;
                    let blk = &raw[o..o + bs];
                    tile.d_f16[r_local] = if F == 4 { crate::gguf::iq1m_d(blk) } else { u16::from_le_bytes([blk[0], blk[1]]) };
                    tile.body[r_local].copy_from_slice(&blk[bs - N..]);
                }
            }
        }
        match F {
            0 => Self::IQ2XXS { rows, cols, padded_rows, blocks_per_row, data },
            1 => Self::IQ2XS { rows, cols, padded_rows, blocks_per_row, data },
            3 => Self::IQ1S { rows, cols, padded_rows, blocks_per_row, data },
            4 => Self::IQ1M { rows, cols, padded_rows, blocks_per_row, data },
            _ => Self::IQ2S { rows, cols, padded_rows, blocks_per_row, data },
        }
    }

    /// Exact repack of GGUF `IQ3_XXS` (`S = false`, 98 bytes per 256) or `IQ3_S` (`S = true`, 110
    /// bytes per 256) rows into `Tile4x256IQ3<S>`: grid indices kept, the sign bits of each 32-value
    /// sub-block expanded to one 32-bit mask (bit `v` = value `v` is negative), scales kept as `2s + 1`.
    pub fn pack_iq3_tiles_from_raw<const S: bool>(raw: &[u8], rows: usize, cols: usize) -> Self {
        use crate::iq_tables::KSIGNS_IQ2XS;
        assert_eq!(cols % 256, 0);
        let bs = if S { 110 } else { 98 };
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ3<S>>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ3<S>, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * bs;
                    let blk = &raw[o..o + bs];
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                    tile.qs[r_local].copy_from_slice(&blk[2..66]);
                    for ib in 0..8 {
                        if S {
                            tile.qh[r_local][ib] = blk[66 + ib];
                            let sg = &blk[74 + 4 * ib..78 + 4 * ib];
                            tile.signs[r_local][ib] = u32::from_le_bytes([sg[0], sg[1], sg[2], sg[3]]);
                            tile.sc[r_local][ib] = 2 * ((blk[106 + ib / 2] >> (4 * (ib % 2))) & 0x0F) + 1;
                        } else {
                            let a = &blk[66 + 4 * ib..70 + 4 * ib];
                            let aux = u32::from_le_bytes([a[0], a[1], a[2], a[3]]);
                            let mut m = 0u32;
                            for l in 0..4 {
                                m |= (KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32) << (8 * l);
                            }
                            tile.signs[r_local][ib] = m;
                            tile.sc[r_local][ib] = (2 * (aux >> 28) + 1) as u8;
                        }
                    }
                }
            }
        }
        if S {
            Self::IQ3S { rows, cols, padded_rows, blocks_per_row, data }
        } else {
            Self::IQ3XXS { rows, cols, padded_rows, blocks_per_row, data }
        }
    }

    /// Unpacked tiles from GGUF rows with `bs` bytes per 256 columns; `f` fills one row of a tile.
    fn iq_tiles_from_raw<T>(raw: &[u8], bs: usize, rows: usize, bpr: usize, f: impl Fn(&[u8], &mut T, usize)) -> AlignedBytes {
        let n_tiles = rows.div_ceil(4) * bpr;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<T>());
        // SAFETY: the buffer holds `n_tiles` zeroed plain-data tiles and is 64-byte aligned.
        let tiles = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut T, n_tiles) };
        for r in 0..rows {
            for b in 0..bpr {
                let o = (r * bpr + b) * bs;
                f(&raw[o..o + bs], &mut tiles[r / 4 * bpr + b], r % 4);
            }
        }
        data
    }

    /// `IQ2_XXS` (`F = 0`), `IQ2_XS` (`F = 1`) or `IQ2_S` (`F = 2`) rows as `Tile4x256IQ2U`.
    pub fn unpack_iq2_from_raw<const F: u8>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let bpr = cols / 256;
        let data = Self::iq_tiles_from_raw(raw, 66 + 8 * F as usize, rows, bpr, crate::iq_fast::unpack_iq2_block::<F>);
        Self::IQ2U { rows, cols, padded_rows: (rows + 3) & !3, blocks_per_row: bpr, data }
    }

    /// `IQ1_S` or `IQ1_M` (`M`) rows as `Tile4x256IQ1U`.
    pub fn unpack_iq1_from_raw<const M: bool>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let bpr = cols / 256;
        let data = Self::iq_tiles_from_raw(raw, if M { 56 } else { 50 }, rows, bpr, crate::iq_fast::unpack_iq1_block::<M>);
        Self::IQ1U { rows, cols, padded_rows: (rows + 3) & !3, blocks_per_row: bpr, data }
    }

    /// `IQ3_XXS` (`S = false`) or `IQ3_S` (`S = true`) rows as `Tile4x256IQ3U<S>`.
    pub fn unpack_iq3_from_raw<const S: bool>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let (bpr, padded_rows) = (cols / 256, (rows + 3) & !3);
        let bs = if S { 110 } else { 98 };
        let data = Self::iq_tiles_from_raw(raw, bs, rows, bpr, crate::iq_fast::unpack_iq3_block::<S>);
        if S {
            Self::IQ3SU { rows, cols, padded_rows, blocks_per_row: bpr, data }
        } else {
            Self::IQ3XXSU { rows, cols, padded_rows, blocks_per_row: bpr, data }
        }
    }

    /// Exact repack of GGUF `IQ4_XS` rows (136 bytes per 256) into `Tile4x256IQ4XS`.
    pub fn pack_iq4xs_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ4XS>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ4XS, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * 136;
                    let blk = &raw[o..o + 136];
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                    tile.sc[r_local] = crate::gguf::unpack_iq4xs_scales(&blk[2..8]);
                    iq4xs_pack_row(&blk[8..136], &mut tile.qs[r_local]);
                }
            }
        }
        Self::IQ4XS { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `Q2_K` rows (84 bytes per 256) into `Tile4x256Q2K`.
    pub fn pack_q2k_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q2K>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q2K, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * 84;
                    let blk = &raw[o..o + 84];
                    q2k_pack_row(blk, tile, r_local);
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[80], blk[81]]);
                    tile.dmin_f16[r_local] = u16::from_le_bytes([blk[82], blk[83]]);
                }
            }
        }
        Self::Q2K { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `Q8_0` rows into `Tile4x256Q8_0` (every FP16 scale and int8 weight
    /// kept; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    /// Exact repack of GGUF `IQ4_NL` rows (18 bytes per 32) into `Tile4x256IQ4NL`.
    pub fn pack_iq4nl_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols.div_ceil(256);
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 18;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ4NL>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ4NL, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    for s in 0..8 {
                        let g = b * 8 + s;
                        if g >= total_sub {
                            break;
                        }
                        let o = r * row_raw_bytes + g * 18;
                        tile.d_f16[s][r_local] = u16::from_le_bytes([raw[o], raw[o + 1]]);
                        iq4_pack_sub_block(&raw[o + 2..o + 18], &mut tile.qs[s / 2][r_local], s % 2);
                    }
                }
            }
        }
        Self::IQ4NL { rows, cols, padded_rows, blocks_per_row, data }
    }

    pub fn pack_q8_0_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols.div_ceil(256);
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 34;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q8_0>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q8_0, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    for s in 0..8 {
                        let g = b * 8 + s;
                        if g >= total_sub {
                            break;
                        }
                        let o = r * row_raw_bytes + g * 34;
                        let blk = &raw[o..o + 34];
                        tile.d_f16[s][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                        let qs = tile.qs.as_flattened_mut().as_flattened_mut();
                        for j in (0..32).step_by(4) {
                            let at = Tile4x256Q8_0::place(s, r_local, j);
                            qs[at..at + 4].copy_from_slice(&[blk[2 + j] as i8, blk[3 + j] as i8, blk[4 + j] as i8, blk[5 + j] as i8]);
                        }
                    }
                }
            }
        }
        Self::Q8_0 { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `Q5_K` rows into `Tile4x256Q5K`.
    pub fn pack_q5k_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q5K>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q5K, n_tiles)
        };
        let row_raw_bytes = blocks_per_row * 176;

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let blk_off = r * row_raw_bytes + b * 176;
                    q5k_pack_row(&raw[blk_off..blk_off + 176], tile, r_local);
                }
            }
        }
        Self::Q5K {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q6_K` rows into `Tile4x256Q6`.
    pub fn pack_q6_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q6>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q6, n_tiles)
        };
        let row_bytes = blocks_per_row * 210;
        for r in 0..rows {
            let (rg, r_local) = (r / 4, r % 4);
            for b in 0..blocks_per_row {
                let blk = &raw[r * row_bytes + b * 210..r * row_bytes + (b + 1) * 210];
                q6k_pack_row(blk, &mut tiles[rg * blocks_per_row + b], r_local);
            }
        }
        Self::Q6 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    pub fn pack_q4_from_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4, n_tiles)
        };

        let row_raw_bytes = dtype.byte_size(cols);
        let mut f32_rows = [[0.0f32; 256]; 4];

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                if dtype == GgmlType::Q4K && cols % 256 == 0 {
                    // Exact fast repack from GGUF Q4_K
                    for r_local in 0..4 {
                        let r = rg * 4 + r_local;
                        if r >= rows {
                            continue;
                        }
                        let blk_off = r * row_raw_bytes + b * 144;
                        let blk = &raw[blk_off..blk_off + 144];
                        tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                        tile.dmin_f16[r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                        let (sc, mn) = unpack_q4k_scales(&blk[4..16]);
                        for s in 0..8 {
                            tile.sc[s][r_local] = sc[s];
                            tile.mn[r_local][s] = mn[s];
                        }
                        tile.set_row(r_local, &blk[16..144]);
                    }
                } else if dtype == GgmlType::Q4_0 {
                    // Exact sign-folded repack of up to 8 x Q4_0 blocks into Tile4x256Q4
                    // (trailing sub-blocks beyond `cols` are zero-padded with `sc = mn = 0`).
                    let total_q4_sub = cols / 32;
                    for r_local in 0..4 {
                        let r = rg * 4 + r_local;
                        if r >= rows {
                            continue;
                        }
                        let mut abs_d = [0.0f32; 8];
                        let mut m_val = [0.0f32; 8];
                        let mut nibbles = [[0u8; 32]; 8];

                        for s in 0..8 {
                            let sub_idx = b * 8 + s;
                            if sub_idx >= total_q4_sub {
                                continue;
                            }
                            let blk_off = r * row_raw_bytes + sub_idx * 18;
                            let blk = &raw[blk_off..blk_off + 18];
                            let d_orig = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                            let qs = &blk[2..18];
                            if d_orig >= 0.0 {
                                abs_d[s] = d_orig;
                                m_val[s] = 8.0 * d_orig;
                                for j in 0..16 {
                                    nibbles[s][j] = qs[j] & 0x0F;
                                    nibbles[s][j + 16] = qs[j] >> 4;
                                }
                            } else {
                                let ad = -d_orig;
                                abs_d[s] = ad;
                                m_val[s] = 7.0 * ad;
                                for j in 0..16 {
                                    nibbles[s][j] = 15 - (qs[j] & 0x0F);
                                    nibbles[s][j + 16] = 15 - (qs[j] >> 4);
                                }
                            }
                        }

                        let max_d = abs_d.iter().copied().fold(0.0f32, f32::max);
                        let max_m = m_val.iter().copied().fold(0.0f32, f32::max);
                        let super_d = if max_d > 0.0 { max_d / 127.0 } else { 0.0 };
                        let super_m = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };
                        let d_h = f32_to_f16(super_d);
                        let m_h = f32_to_f16(super_m);
                        let eff_d = f16_to_f32(d_h);
                        let eff_m = f16_to_f32(m_h);

                        tile.d_f16[r_local] = d_h;
                        tile.dmin_f16[r_local] = m_h;

                        for s in 0..8 {
                            tile.sc[s][r_local] = if eff_d > 0.0 {
                                (abs_d[s] / eff_d).round().clamp(0.0, 127.0) as u8
                            } else {
                                0
                            };
                            tile.mn[r_local][s] = if eff_m > 0.0 {
                                (m_val[s] / eff_m).round().clamp(0.0, 127.0) as u8
                            } else {
                                0
                            };
                        }
                        tile.set_codes(r_local, &nibbles);
                    }
                } else {
                    // General asymmetric Q4_K-style quantizer for F32/F16/BF16/Q5_K/Q6_K/Q8_0
                    let (blk_elems, blk_bytes) = dtype.block_geometry();
                    let valid_elems = (cols - b * 256).min(256);
                    let valid_raw_len = (valid_elems / blk_elems) * blk_bytes;
                    let block_raw_off = (b * 256 / blk_elems) * blk_bytes;
                    for r_local in 0..4 {
                        let r = rg * 4 + r_local;
                        if r >= rows {
                            continue;
                        }
                        if valid_elems < 256 {
                            f32_rows[r_local][valid_elems..].fill(0.0);
                        }
                        let off = r * row_raw_bytes + block_raw_off;
                        dequantize_row_slice(
                            &raw[off..off + valid_raw_len],
                            dtype,
                            &mut f32_rows[r_local][..valid_elems],
                        );
                        quantize_f32_256_into_tile_row(&f32_rows[r_local], tile, r_local);
                    }
                }
            }
        }

        Self::Q4 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    pub fn pack_q8_from_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q8>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q8, n_tiles)
        };

        let row_raw_bytes = dtype.byte_size(cols);
        let mut f32_buf = [0.0f32; 256];

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                let valid_elems = (cols - b * 256).min(256);
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    if dtype == GgmlType::Q6K && cols % 256 == 0 {
                        // Exact unpack of Q6_K directly into Tile4x256Q8
                        let off = r * row_raw_bytes + b * 210;
                        let blk = &raw[off..off + 210];
                        let ql = &blk[0..128];
                        let qh = &blk[128..192];
                        let sc = &blk[192..208];
                        tile.d_f16[r_local] = u16::from_le_bytes([blk[208], blk[209]]);

                        let mut q_vals = [0i8; 256];
                        for n_half in 0..2 {
                            let ql_p = &ql[n_half * 64..n_half * 64 + 64];
                            let qh_p = &qh[n_half * 32..n_half * 32 + 32];
                            let base = n_half * 128;
                            for l in 0..32 {
                                q_vals[base + l] =
                                    (((ql_p[l] & 0x0F) | ((qh_p[l] & 0x03) << 4)) as i8) - 32;
                                q_vals[base + l + 32] = (((ql_p[l + 32] & 0x0F)
                                    | (((qh_p[l] >> 2) & 0x03) << 4))
                                    as i8)
                                    - 32;
                                q_vals[base + l + 64] =
                                    (((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 0x03) << 4)) as i8) - 32;
                                q_vals[base + l + 96] = (((ql_p[l + 32] >> 4)
                                    | (((qh_p[l] >> 6) & 0x03) << 4))
                                    as i8)
                                    - 32;
                            }
                        }
                        for is in 0..16 {
                            // Clamp -128 -> -127 just in case to prevent vpabsb overflow
                            let s_i8 = (sc[is] as i8).max(-127);
                            tile.sc[is][r_local] = s_i8;
                        }
                        for chunk in 0..8 {
                            tile.qs[chunk][r_local]
                                .copy_from_slice(&q_vals[chunk * 32..chunk * 32 + 32]);
                        }
                    } else {
                        let (blk_elems, blk_bytes) = dtype.block_geometry();
                        let valid_raw_len = (valid_elems / blk_elems) * blk_bytes;
                        let off = r * row_raw_bytes + (b * 256 / blk_elems) * blk_bytes;
                        if valid_elems < 256 {
                            f32_buf[valid_elems..].fill(0.0);
                        }
                        dequantize_row_slice(
                            &raw[off..off + valid_raw_len],
                            dtype,
                            &mut f32_buf[..valid_elems],
                        );
                        quantize_f32_256_into_q8_tile_row(&f32_buf, tile, r_local);
                    }
                }
            }
        }

        Self::Q8 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    pub fn from_f32_slice(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(weights.len(), rows * cols);
        assert!(cols > 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4, n_tiles)
        };
        let mut pad_buf = [0.0f32; 256];

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                let valid = (cols - b * 256).min(256);
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r < rows {
                        let off = r * cols + b * 256;
                        if valid == 256 {
                            quantize_f32_256_into_tile_row(&weights[off..off + 256], tile, r_local);
                        } else {
                            pad_buf[..valid].copy_from_slice(&weights[off..off + valid]);
                            pad_buf[valid..].fill(0.0);
                            quantize_f32_256_into_tile_row(&pad_buf, tile, r_local);
                        }
                    }
                }
            }
        }

        Self::Q4 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Concatenates multiple equal-format `TiledMatrix` (`Q4`, `Q4_0`, or `Q4_1`) vertically (e.g. `[W_Q; W_K; W_V]`)
    /// so all rows share a single L1-cached activation vector and single spin-pool dispatch!
    pub fn concat_rows_q4(parts: &[Self]) -> Self {
        let cols = parts[0].cols();
        let blocks_per_row = parts[0].blocks_per_row();
        let mut total_rows = 0usize;
        for p in parts {
            assert_eq!(p.cols(), cols);
            assert_eq!(
                p.rows() % 4,
                0,
                "concat_rows_q4 requires part rows divisible by 4"
            );
            total_rows += p.rows();
        }
        let slab_refs: Vec<(&AlignedBytes, usize)> = parts
            .iter()
            .map(|p| {
                assert!(p.same_tile_kind(&parts[0]), "concat_rows_q4 expects uniform parts");
                let (Self::Q4_0 { data, .. }
                | Self::Q4_1 { data, .. }
                | Self::Q4 { data, .. }
                | Self::Q5_0 { data, .. }
                | Self::Q8_0 { data, .. }
                | Self::IQ4NL { data, .. }
                | Self::Q3K { data, .. }
                | Self::Q2K { data, .. }
                | Self::IQ4XS { data, .. }
                | Self::IQ2XXS { data, .. }
                | Self::IQ2XS { data, .. }
                | Self::IQ2S { data, .. }
                | Self::IQ1S { data, .. }
                | Self::IQ1M { data, .. }
                | Self::IQ3XXS { data, .. }
                | Self::IQ3S { data, .. }
                | Self::IQ2U { data, .. }
                | Self::IQ1U { data, .. }
                | Self::IQ3XXSU { data, .. }
                | Self::IQ3SU { data, .. }
                | Self::Q5K { data, .. }
                | Self::Q3 { data, .. }) = p
                else {
                    panic!("concat_rows_q4 expects uniform Q4, Q4_0, Q4_1, Q5_0, Q5K, or Q3 parts");
                };
                (data, p.num_row_groups())
            })
            .collect();
        match parts[0] {
            Self::Q4_0 { .. } => Self::Q4_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q4_0>(&slab_refs, blocks_per_row),
            },
            Self::Q4_1 { .. } => Self::Q4_1 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q4_1>(&slab_refs, blocks_per_row),
            },
            Self::Q4 { .. } => Self::Q4 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q4>(&slab_refs, blocks_per_row),
            },
            Self::Q5_0 { .. } => Self::Q5_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q5_0>(&slab_refs, blocks_per_row),
            },
            Self::Q8_0 { .. } => Self::Q8_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q8_0>(&slab_refs, blocks_per_row),
            },
            Self::IQ4NL { .. } => Self::IQ4NL {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ4NL>(&slab_refs, blocks_per_row),
            },
            Self::Q3K { .. } => Self::Q3K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q3K>(&slab_refs, blocks_per_row),
            },
            Self::Q2K { .. } => Self::Q2K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q2K>(&slab_refs, blocks_per_row),
            },
            Self::IQ4XS { .. } => Self::IQ4XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ4XS>(&slab_refs, blocks_per_row),
            },
            Self::IQ2XXS { .. } => Self::IQ2XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2XXS>(&slab_refs, blocks_per_row),
            },
            Self::IQ2XS { .. } => Self::IQ2XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2XS>(&slab_refs, blocks_per_row),
            },
            Self::IQ2S { .. } => Self::IQ2S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2S>(&slab_refs, blocks_per_row),
            },
            Self::IQ1S { .. } => Self::IQ1S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ1S>(&slab_refs, blocks_per_row),
            },
            Self::IQ1M { .. } => Self::IQ1M {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ1M>(&slab_refs, blocks_per_row),
            },
            Self::IQ3XXS { .. } => Self::IQ3XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3XXS>(&slab_refs, blocks_per_row),
            },
            Self::IQ3S { .. } => Self::IQ3S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3S>(&slab_refs, blocks_per_row),
            },
            Self::IQ2U { .. } => Self::IQ2U {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2U>(&slab_refs, blocks_per_row),
            },
            Self::IQ1U { .. } => Self::IQ1U {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ1U>(&slab_refs, blocks_per_row),
            },
            Self::IQ3XXSU { .. } => Self::IQ3XXSU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3U<false>>(&slab_refs, blocks_per_row),
            },
            Self::IQ3SU { .. } => Self::IQ3SU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3U<true>>(&slab_refs, blocks_per_row),
            },
            Self::Q5K { .. } => Self::Q5K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q5K>(&slab_refs, blocks_per_row),
            },
            Self::Q3 { .. } => Self::Q3 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q3>(&slab_refs, blocks_per_row),
            },
            _ => panic!("concat_rows_q4 expects uniform Q4, Q4_0, Q4_1, Q5_0, Q5K, or Q3 parts"),
        }
    }

    /// Computes 4 output dot products `out4 = W[rg*4 .. rg*4+4, :] * x_q8k` simultaneously.
    #[inline]
    pub fn gemv_row_group(&self, rg: usize, act: &[Q8KBlock]) -> [f32; 4] {
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                crate::tmac::gemv_tile4_i2s(&tiles[rg * bpr..(rg + 1) * bpr], &act[..bpr], *scale)
            }
            Self::Q3 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q3>(data, *blocks_per_row, rg, act)
            }
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q4_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q4_1>(data, *blocks_per_row, rg, act)
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q4>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q5_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_1 { blocks_per_row, .. } => {
                let q8_0: Vec<Q8_0SuperBlock> = act[..*blocks_per_row].iter().map(q8k_to_q8_0).collect();
                self.gemv_row_group_q8_0(rg, &q8_0)
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q8_0>(data, *blocks_per_row, rg, act)
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ4NL>(data, *blocks_per_row, rg, act)
            }
            Self::Q3K { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q3K>(data, *blocks_per_row, rg, act)
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q2K>(data, *blocks_per_row, rg, act)
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ4XS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2XXS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2XS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2S>(data, *blocks_per_row, rg, act)
            }
            Self::IQ1S { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ1S>(data, *blocks_per_row, rg, act)
            }
            Self::IQ1M { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ1M>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3XXS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3S>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2U>(data, *blocks_per_row, rg, act)
            }
            Self::IQ1U { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ1U>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3U<false>>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3U<true>>(data, *blocks_per_row, rg, act)
            }
            Self::Q5K { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q5K>(data, *blocks_per_row, rg, act)
            }
            Self::Q6 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q6>(data, *blocks_per_row, rg, act)
            }
            Self::Q8 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q8>(data, *blocks_per_row, rg, act)
            }
        }
    }

    /// Scalar reference of [`Self::gemv_row_group`] for the formats that have one (`Q3_K`, `Q2_K`);
    /// tests check the SIMD kernels against it bit for bit.
    pub fn gemv_row_group_scalar(&self, rg: usize, act: &[Q8KBlock]) -> Option<[f32; 4]> {
        match self {
            Self::Q3K { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256Q3K>(data);
                Some(gemv_tile4_q3k_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256Q2K>(data);
                Some(gemv_tile4_q2k_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ4XS>(data);
                Some(gemv_tile4_iq4xs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2XXS>(data);
                Some(gemv_tile4_iq2xxs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2XS>(data);
                Some(gemv_tile4_iq2xs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2S>(data);
                Some(gemv_tile4_iq2s_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ1S { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ1S>(data);
                Some(gemv_tile4_iq2_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ1M { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ1M>(data);
                Some(gemv_tile4_iq2_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3XXS>(data);
                Some(gemv_tile4_iq3xxs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3S>(data);
                Some(gemv_tile4_iq3s_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2U>(data);
                Some(gemv_iq2u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ1U { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ1U>(data);
                Some(gemv_iq2u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3U<false>>(data);
                Some(gemv_iq3u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3U<true>>(data);
                Some(gemv_iq3u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            _ => None,
        }
    }

    /// Computes 4 output dot products `out4 = W[rg*4 .. rg*4+4, :] * x_q8_0` using 32-element
    /// `Q8_0SuperBlock` activations (matching `llama.cpp`'s `Q4_0 x Q8_0` and `Q4_1 x Q8_0` precision!).
    #[inline]
    pub fn gemv_row_group_q8_0(&self, rg: usize, act: &[Q8_0SuperBlock]) -> [f32; 4] {
        match self {
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q4_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q4_1>(data, *blocks_per_row, rg, act)
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q4>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q5_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_1 { blocks_per_row, data, offsets, .. } => {
                let bpr = *blocks_per_row;
                let mut out = slab_gemv_q8_0::<Tile4x256Q5_0>(data, bpr, rg, act);
                add_q5_1_offsets(&offsets[rg * bpr..(rg + 1) * bpr], act, 1, 0, &mut out);
                out
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q8_0>(data, *blocks_per_row, rg, act)
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256IQ4NL>(data, *blocks_per_row, rg, act)
            }
            _ => panic!("gemv_row_group_q8_0 called on unsupported TiledMatrix variant"),
        }
    }

    /// Block-major contiguous batched GEMM over `n_rg` consecutive row groups using 32-element
    /// `Q8_0SuperBlock` activations (`acts_block_major[b * b_cnt + bi]`).
    #[inline]
    pub fn gemm_row_groups_batch_flat_q8_0(
        &self,
        rg0: usize,
        n_rg: usize,
        b_cnt: usize,
        acts_block_major: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        match self {
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q4_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q4_1>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q4>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q5_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q5_1 { blocks_per_row, data, offsets, .. } => {
                let bpr = *blocks_per_row;
                slab_gemm_batch_flat_q8_0::<Tile4x256Q5_0>(data, bpr, rg0, n_rg, b_cnt, acts_block_major, out_batch);
                for j in 0..n_rg {
                    let off = &offsets[(rg0 + j) * bpr..(rg0 + j + 1) * bpr];
                    for bi in 0..b_cnt {
                        add_q5_1_offsets(off, acts_block_major, b_cnt, bi, &mut out_batch[j * b_cnt + bi]);
                    }
                }
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q8_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256IQ4NL>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            _ => panic!("gemm_row_groups_batch_flat_q8_0 called on unsupported TiledMatrix variant"),
        }
    }

    /// Fast per-vector `W1.58A8` integer AVX2 GEMV for native BitNet `I2_S` matrices.
    #[inline]
    pub fn gemv_row_group_w158a8(&self, rg: usize, act: &crate::tmac::ActI8) -> [f32; 4] {
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                let row_tiles = &tiles[rg * bpr..(rg + 1) * bpr];
                crate::tmac::gemv_tile4_i2s_w158a8(row_tiles, act, *scale)
            }
            _ => panic!("gemv_row_group_w158a8 called on non-I2S TiledMatrix"),
        }
    }

    /// Fast per-vector `W1.58A8` batched multi-row-group GEMM for native BitNet `I2_S` matrices.
    /// `out_batch[j * acts.len() + bi]` receives row group `rg0 + j` for token `bi`.
    #[inline]
    pub fn gemm_row_groups_w158a8_batch(
        &self,
        rg0: usize,
        n_rg: usize,
        acts: &[crate::tmac::ActI8],
        out_batch: &mut [[f32; 4]],
    ) {
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                let row_tiles = &tiles[rg0 * bpr..(rg0 + n_rg) * bpr];
                crate::tmac::gemm_tile4_i2s_w158a8_batch_multi(
                    row_tiles,
                    bpr,
                    acts,
                    *scale,
                    out_batch,
                );
            }
            _ => panic!("gemm_row_groups_w158a8_batch called on non-I2S TiledMatrix"),
        }
    }

    /// Micro-batched GEMM: unpacks each weight tile ONCE in AVX2 registers and multiplies
    /// against all `batch_acts` tokens simultaneously (`up to 8x` less weight bandwidth & unpacking!).
    ///
    /// `batch_acts_t` must hold the same activations as `batch_acts`, converted with
    /// [`transpose_q8k_subblocks`] (no kernel reads it now).
    #[inline]
    pub fn gemm_row_group_batch(
        &self,
        rg: usize,
        batch_acts: &[&[Q8KBlock]],
        batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        self.gemm_row_groups_batch(rg, 1, batch_acts, batch_acts_t, out_batch);
    }

    /// Batched GEMM over `n_rg` consecutive row groups `rg0 .. rg0 + n_rg` (4 rows each).
    /// `out_batch[j * B + bi]` receives row group `rg0 + j` for token `bi` (`B = batch_acts.len()`).
    /// Results are identical to calling [`Self::gemm_row_group_batch`] once per row group.
    #[inline]
    pub fn gemm_row_groups_batch(
        &self,
        rg0: usize,
        n_rg: usize,
        batch_acts: &[&[Q8KBlock]],
        batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                for j in 0..n_rg {
                    let rg = rg0 + j;
                    let row_tiles = &tiles[rg * bpr..(rg + 1) * bpr];
                    crate::tmac::gemm_tile4_i2s_batch(
                        row_tiles,
                        batch_acts,
                        *scale,
                        &mut out_batch[j * b_cnt..(j + 1) * b_cnt],
                    );
                }
            }
            Self::Q3 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q3>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q4_0>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q4_1>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q4>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q5_0>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q5_1 { blocks_per_row, .. } => {
                let flat: Vec<Q8_0SuperBlock> =
                    (0..*blocks_per_row).flat_map(|b| batch_acts.iter().map(move |a| q8k_to_q8_0(&a[b]))).collect();
                self.gemm_row_groups_batch_flat_q8_0(rg0, n_rg, batch_acts.len(), &flat, out_batch);
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q8_0>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ4NL>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q3K { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q3K>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q2K>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ4XS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2XXS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2XS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2S>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ1S { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ1S>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ1M { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ1M>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3XXS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3S>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2U>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ1U { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ1U>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3U<false>>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3U<true>>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q5K { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q5K>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q6 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q6>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q8 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q8>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
        }
    }

    /// High-throughput block-major contiguous batched GEMM over `n_rg` consecutive row groups.
    /// `acts_block_major` has layout `[b * b_cnt + bi]` (regular `Q8KBlock`);
    /// `acts_t_block_major` has layout `[b * b_cnt + bi]` (sub-block-transposed `Q8KBlock`).
    /// Eliminates pointer chasing & L1 set-associativity conflict misses across tokens!
    #[inline]
    pub fn gemm_row_groups_batch_flat(
        &self,
        rg0: usize,
        n_rg: usize,
        b_cnt: usize,
        acts_block_major: &[Q8KBlock],
        acts_t_block_major: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        match self {
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q4_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q4_1>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q4>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q5_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q5_1 { blocks_per_row, .. } => {
                let flat: Vec<Q8_0SuperBlock> =
                    acts_block_major[..*blocks_per_row * b_cnt].iter().map(q8k_to_q8_0).collect();
                self.gemm_row_groups_batch_flat_q8_0(rg0, n_rg, b_cnt, &flat, out_batch);
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q8_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ4NL>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q3K { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q3K>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q2K>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ4XS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2XXS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2XS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2S>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ1S { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ1S>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ1M { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ1M>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3XXS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3S>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2U>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ1U { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ1U>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3U<false>>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3U<true>>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q5K { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q5K>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q6 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q6>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q8 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q8>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                let mut row_act = [Q8KBlock::default(); 64];
                for j in 0..n_rg {
                    let rt = &tiles[(rg0 + j) * bpr..(rg0 + j + 1) * bpr];
                    for bi in 0..b_cnt {
                        for b in 0..bpr {
                            row_act[b] = acts_block_major[b * b_cnt + bi];
                        }
                        out_batch[j * b_cnt + bi] =
                            crate::tmac::gemv_tile4_i2s(rt, &row_act[..bpr], *scale);
                    }
                }
            }
            Self::Q3 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q3>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
        }
    }

    pub fn interleave_strips_same(a: &Self, b: &Self, strip_groups: usize) -> Self {
        assert_eq!(a.rows(), b.rows());
        assert_eq!(a.cols(), b.cols());
        let cols = a.cols();
        let bpr = a.blocks_per_row();
        let n_groups = a.num_row_groups();
        let total_rows = a.rows() * 2;

        match (a, b) {
            (Self::Q4_0 { data: da, .. }, Self::Q4_0 { data: db, .. }) => Self::Q4_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q4_0>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q4_1 { data: da, .. }, Self::Q4_1 { data: db, .. }) => Self::Q4_1 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q4_1>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q4 { data: da, .. }, Self::Q4 { data: db, .. }) => Self::Q4 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q4>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q5_0 { data: da, .. }, Self::Q5_0 { data: db, .. }) => Self::Q5_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q5_0>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q8_0 { data: da, .. }, Self::Q8_0 { data: db, .. }) => Self::Q8_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q8_0>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ4NL { data: da, .. }, Self::IQ4NL { data: db, .. }) => Self::IQ4NL {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ4NL>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q3K { data: da, .. }, Self::Q3K { data: db, .. }) => Self::Q3K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q3K>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q2K { data: da, .. }, Self::Q2K { data: db, .. }) => Self::Q2K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q2K>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ4XS { data: da, .. }, Self::IQ4XS { data: db, .. }) => Self::IQ4XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ4XS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2XXS { data: da, .. }, Self::IQ2XXS { data: db, .. }) => Self::IQ2XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2XXS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2XS { data: da, .. }, Self::IQ2XS { data: db, .. }) => Self::IQ2XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2XS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2S { data: da, .. }, Self::IQ2S { data: db, .. }) => Self::IQ2S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2S>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ1S { data: da, .. }, Self::IQ1S { data: db, .. }) => Self::IQ1S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ1S>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ1M { data: da, .. }, Self::IQ1M { data: db, .. }) => Self::IQ1M {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ1M>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3XXS { data: da, .. }, Self::IQ3XXS { data: db, .. }) => Self::IQ3XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3XXS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3S { data: da, .. }, Self::IQ3S { data: db, .. }) => Self::IQ3S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3S>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2U { data: da, .. }, Self::IQ2U { data: db, .. }) => Self::IQ2U {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2U>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ1U { data: da, .. }, Self::IQ1U { data: db, .. }) => Self::IQ1U {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ1U>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3XXSU { data: da, .. }, Self::IQ3XXSU { data: db, .. }) => Self::IQ3XXSU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3U<false>>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3SU { data: da, .. }, Self::IQ3SU { data: db, .. }) => Self::IQ3SU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3U<true>>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q5K { data: da, .. }, Self::Q5K { data: db, .. }) => Self::Q5K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q5K>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q3 { data: da, .. }, Self::Q3 { data: db, .. }) => Self::Q3 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q3>(da, db, n_groups, bpr, strip_groups),
            },
            _ => panic!("interleave_strips_same requires matching Q3 or Q4 matrices"),
        }
    }

    /// Interleaves two equal-shape `TiledMatrix::Q4` (`gate` and `up`) by 8-group strips (32 rows)
    /// so sequential memory prefetching streams `[gate_strip, up_strip]` linearly without DRAM page thrashing!
    pub fn interleave_strips_q4(a: &Self, b: &Self, strip_groups: usize) -> Self {
        assert_eq!(a.rows(), b.rows());
        assert_eq!(a.cols(), b.cols());
        let cols = a.cols();
        let bpr = a.blocks_per_row();
        let tile_sz = std::mem::size_of::<Tile4x256Q4>();
        let n_groups = a.num_row_groups();
        let total_rows = a.rows() * 2;
        let mut data = AlignedBytes::zeroed(n_groups * 2 * bpr * tile_sz);

        let (Self::Q4 { data: da, .. }, Self::Q4 { data: db, .. }) = (a, b) else {
            panic!("interleave_strips_q4 requires Q4 matrices");
        };

        let mut dst_off = 0usize;
        let mut g = 0usize;
        while g < n_groups {
            let cnt = (n_groups - g).min(strip_groups);
            let bytes = cnt * bpr * tile_sz;
            let src_off = g * bpr * tile_sz;
            data.as_mut_slice()[dst_off..dst_off + bytes]
                .copy_from_slice(&da.as_slice()[src_off..src_off + bytes]);
            dst_off += bytes;
            data.as_mut_slice()[dst_off..dst_off + bytes]
                .copy_from_slice(&db.as_slice()[src_off..src_off + bytes]);
            dst_off += bytes;
            g += cnt;
        }

        Self::Q4 {
            rows: total_rows,
            cols,
            padded_rows: total_rows,
            blocks_per_row: bpr,
            data,
        }
    }
}
