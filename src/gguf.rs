//! Pure-Rust GGUF v2/v3 zero-copy / streaming header & tensor reader.
//! Supports metadata KV parsing, BPE vocabulary extraction, and exact block layouts
//! for F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, and Q6_K.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
    I2S = 36,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::IQ2XXS),
            17 => Ok(Self::IQ2XS),
            18 => Ok(Self::IQ3XXS),
            19 => Ok(Self::IQ1S),
            20 => Ok(Self::IQ4NL),
            21 => Ok(Self::IQ3S),
            22 => Ok(Self::IQ2S),
            23 => Ok(Self::IQ4XS),
            29 => Ok(Self::IQ1M),
            30 => Ok(Self::BF16),
            36 => Ok(Self::I2S),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGML tensor type id: {other}"),
            )),
        }
    }

    /// (block_elements, block_bytes)
    #[inline]
    pub fn block_geometry(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ4NL => (32, 18),
            Self::IQ3XXS => (256, 98),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ2S => (256, 82),
            Self::IQ3S => (256, 110),
            Self::IQ4XS => (256, 136),
            Self::IQ1S => (256, 50),
            Self::IQ1M => (256, 56),
            Self::I2S => (128, 32),
        }
    }

    #[inline]
    pub fn checked_byte_size(self, n_elements: usize) -> io::Result<usize> {
        if self == Self::I2S {
            if n_elements % 128 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("I2_S element count {n_elements} not divisible by 128"),
                ));
            }
            return (n_elements / 4).checked_add(32).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "I2_S byte size overflow")
            });
        }
        let (blk_elems, blk_bytes) = self.block_geometry();
        if n_elements % blk_elems != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Element count {n_elements} not divisible by block size {blk_elems} for {self:?}"),
            ));
        }
        (n_elements / blk_elems).checked_mul(blk_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Tensor byte size overflow")
        })
    }

    #[inline]
    pub fn byte_size(self, n_elements: usize) -> usize {
        self.checked_byte_size(n_elements)
            .expect("Invalid element count for GGML tensor type")
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayString(Vec<String>),
    ArrayF32(Vec<f32>),
    ArrayI32(Vec<i32>),
    ArrayU32(Vec<u32>),
    ArrayBool(Vec<bool>),
    ArrayOther(usize),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::U8(v) => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U64(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U8(v) => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Element `i` of an integer array, or the value itself when it is a scalar (GGUF keys such
    /// as `head_count_kv` are per-layer arrays in some models).
    pub fn usize_at(&self, i: usize) -> Option<usize> {
        match self {
            Self::ArrayI32(a) => a.get(i).and_then(|&v| usize::try_from(v).ok()),
            Self::ArrayU32(a) => a.get(i).map(|&v| v as usize),
            _ => self.as_usize(),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Relative offset from `GgufFile::data_offset`
    pub rel_offset: u64,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().copied().product::<u64>() as usize
    }

    /// Number of columns (innermost contiguous dimension `ne[0]`)
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(1) as usize
    }

    /// Number of rows (product of outer dimensions `ne[1..]`)
    pub fn rows(&self) -> usize {
        if self.dims.len() <= 1 {
            1
        } else {
            self.dims[1..].iter().copied().product::<u64>() as usize
        }
    }
}

#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: u64,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        const MAX_TENSORS: u64 = 262_144;
        const MAX_KV: u64 = 262_144;
        const MAX_DIMS: u32 = 8;

        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let file_len = file.metadata()?.len();
        let mut r = BufReader::with_capacity(256 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid GGUF magic: {:?}", magic),
            ));
        }

        let version = read_u32(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGUF version: {version}"),
            ));
        }

        let tensor_count_u64 = read_u64(&mut r)?;
        let kv_count_u64 = read_u64(&mut r)?;
        if tensor_count_u64 > MAX_TENSORS || kv_count_u64 > MAX_KV {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Corrupt GGUF header counts (tensors={tensor_count_u64}, kv={kv_count_u64})"
                ),
            ));
        }
        let tensor_count = tensor_count_u64 as usize;
        let kv_count = kv_count_u64 as usize;

        let mut metadata = HashMap::with_capacity(kv_count.min(4096));
        for _ in 0..kv_count {
            let key = read_string(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let val = read_metadata_value(&mut r, vtype, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() || alignment > (1 << 20) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid GGUF alignment: {alignment}"),
            ));
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = read_string(&mut r)?;
            let n_dims_u32 = read_u32(&mut r)?;
            if n_dims_u32 == 0 || n_dims_u32 > MAX_DIMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Invalid dimension count {n_dims_u32} for tensor '{name}'"),
                ));
            }
            let n_dims = n_dims_u32 as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems_u64 = 1u64;
            for _ in 0..n_dims {
                let d = read_u64(&mut r)?;
                n_elems_u64 = n_elems_u64.checked_mul(d).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Dimension overflow for tensor '{name}'"),
                    )
                })?;
                dims.push(d);
            }
            let n_elems = usize::try_from(n_elems_u64).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Tensor '{name}' element count exceeds address space"),
                )
            })?;
            let ggml_type = GgmlType::from_u32(read_u32(&mut r)?)?;
            let rel_offset = read_u64(&mut r)?;
            let byte_len = ggml_type.checked_byte_size(n_elems)?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    byte_len,
                },
            );
        }

        let header_end = r.stream_position()?;
        let align_u64 = alignment as u64;
        let data_offset = header_end
            .checked_add(align_u64 - 1)
            .map(|v| v & !(align_u64 - 1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF data_offset overflow"))?;

        // Validate every tensor's byte range lies strictly within the GGUF file on disk.
        for info in tensors.values() {
            let end = data_offset
                .checked_add(info.rel_offset)
                .and_then(|o| o.checked_add(info.byte_len as u64));
            match end {
                Some(e) if e <= file_len => {}
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Truncated or corrupt GGUF (an interrupted download?): tensor '{}' exceeds file size ({} bytes)",
                            info.name, file_len
                        ),
                    ));
                }
            }
        }

        Ok(Self {
            path: path_buf,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    /// Reads raw bytes of a specific tensor from disk.
    pub fn read_tensor_bytes(&self, reader: &mut File, name: &str) -> io::Result<Vec<u8>> {
        let info = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor: {name}"))
        })?;
        let off = self
            .data_offset
            .checked_add(info.rel_offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Tensor offset overflow"))?;
        let mut buf = vec![0u8; info.byte_len];
        reader.seek(SeekFrom::Start(off))?;
        reader.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads a 1D or small tensor directly into `Vec<f32>`.
    pub fn read_tensor_f32(&self, reader: &mut File, name: &str) -> io::Result<Vec<f32>> {
        let info = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor: {name}"))
        })?;
        let raw = self.read_tensor_bytes(reader, name)?;
        let mut out = vec![0.0f32; info.n_elements()];
        try_dequantize_row_slice(&raw, info.ggml_type, &mut out)?;
        Ok(out)
    }
}

/// IEEE 754 half-precision `f16` bits to `f32` (exact bit conversion, handles subnormals).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal f16
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}

/// Converts `f32` to IEEE 754 `f16` bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        sign | 0x7C00
    } else if new_exp <= 0 {
        if new_exp < -10 {
            sign
        } else {
            let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
            sign | (m as u16)
        }
    } else {
        let round = (mant >> 12) & 1;
        let mut res = sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16);
        res = res.wrapping_add(round as u16);
        res
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact reference dequantization of any supported GGML row/buffer into `f32` (fallible).
pub fn try_dequantize_row_slice(raw: &[u8], dtype: GgmlType, out: &mut [f32]) -> io::Result<()> {
    let n = out.len();
    match dtype {
        GgmlType::F32 => {
            for (i, chunk) in raw.chunks_exact(4).take(n).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in raw.chunks_exact(2).take(n).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::BF16 => {
            for (i, chunk) in raw.chunks_exact(2).take(n).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::Q4_0 => {
            for (bi, blk) in raw.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let dst = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let b = qs[j];
                    dst[j] = ((b & 0x0F) as i32 - 8) as f32 * d;
                    dst[j + 16] = ((b >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (bi, blk) in raw.chunks_exact(20).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qs = &blk[4..20];
                let dst = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let b = qs[j];
                    dst[j] = ((b & 0x0F) as f32) * d + m;
                    dst[j + 16] = ((b >> 4) as f32) * d + m;
                }
            }
        }
        GgmlType::Q5_1 => {
            // block: d (f16), m (f16), qh (u32), qs[16] = 24 bytes per 32 values.
            for (bi, blk) in raw.chunks_exact(24).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let dst = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let b = qs[j];
                    let q0 = (b & 0x0F) | ((((qh >> j) & 1) as u8) << 4);
                    let q1 = (b >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
                    dst[j] = q0 as f32 * d + m;
                    dst[j + 16] = q1 as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (bi, blk) in raw.chunks_exact(22).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let dst = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let b = qs[j];
                    let q0 = (b & 0x0F) | ((((qh >> j) & 1) as u8) << 4);
                    let q1 = (b >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
                    dst[j] = ((q0 as i32) - 16) as f32 * d;
                    dst[j + 16] = ((q1 as i32) - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (bi, blk) in raw.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..32 {
                    dst[j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4K => {
            for (bi, blk) in raw.chunks_exact(144).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let (sc, mn) = unpack_q4k_scales(&blk[4..16]);
                let qs = &blk[16..144];
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for chunk in 0..4 {
                    let d1 = d * (sc[2 * chunk] as f32);
                    let m1 = dmin * (mn[2 * chunk] as f32);
                    let d2 = d * (sc[2 * chunk + 1] as f32);
                    let m2 = dmin * (mn[2 * chunk + 1] as f32);
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    for l in 0..32 {
                        dst[chunk * 64 + l] = d1 * ((q[l] & 0x0F) as f32) - m1;
                        dst[chunk * 64 + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (bi, blk) in raw.chunks_exact(176).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let (sc, mn) = unpack_q4k_scales(&blk[4..16]);
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for chunk in 0..4 {
                    let d1 = d * (sc[2 * chunk] as f32);
                    let m1 = dmin * (mn[2 * chunk] as f32);
                    let d2 = d * (sc[2 * chunk + 1] as f32);
                    let m2 = dmin * (mn[2 * chunk + 1] as f32);
                    let u1 = 1u8 << (2 * chunk);
                    let u2 = 2u8 << (2 * chunk);
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[chunk * 64 + l] = d1 * (((q[l] & 0x0F) + h1) as f32) - m1;
                        dst[chunk * 64 + 32 + l] = d2 * (((q[l] >> 4) + h2) as f32) - m2;
                    }
                }
            }
        }
        GgmlType::IQ1S | GgmlType::IQ1M => {
            let m = dtype == GgmlType::IQ1M;
            for (bi, blk) in raw.chunks_exact(dtype.block_geometry().1).enumerate() {
                let d = f16_to_f32(if m { iq1m_d(blk) } else { u16::from_le_bytes([blk[0], blk[1]]) });
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let (w, ls) = if m { iq1_sub_block::<true>(blk, ib) } else { iq1_sub_block::<false>(&blk[2..], ib) };
                    for k in 0..32 {
                        dst[ib * 32 + k] = d * ls[k / 16] as f32 * (w[k] as f32 * 0.125);
                    }
                }
            }
        }
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => {
            let bs = dtype.block_geometry().1;
            for (bi, blk) in raw.chunks_exact(bs).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let (w, ls) = iq2_sub_block(dtype, &blk[2..], ib);
                    for k in 0..32 {
                        dst[ib * 32 + k] = d * (0.5 + (ls[k / 16] >> 1) as f32) * 0.25 * w[k] as f32;
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            // block: d (f16), 64 grid indices, 8 x u32 (4 x 7-bit sign groups + 4-bit scale).
            for (bi, blk) in raw.chunks_exact(98).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let (w, ls) = iq3xxs_sub_block(&blk[2..98], ib);
                    let db = d * (0.5 + (ls >> 1) as f32) * 0.5;
                    for k in 0..32 {
                        dst[ib * 32 + k] = db * w[k] as f32;
                    }
                }
            }
        }
        GgmlType::IQ3S => {
            // block: d (f16), qs[64], qh[8], signs[32], scales[4] = 110 bytes.
            for (bi, blk) in raw.chunks_exact(110).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let (w, ls) = iq3s_sub_block(&blk[2..110], ib);
                    let db = d * ls as f32;
                    for k in 0..32 {
                        dst[ib * 32 + k] = db * w[k] as f32;
                    }
                }
            }
        }
        GgmlType::IQ4NL => {
            // block: d (f16), qs[16] = 18 bytes per 32 values (non-linear 4-bit grid).
            for (bi, blk) in raw.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    dst[j] = d * KVALUES_IQ4NL[(blk[2 + j] & 0x0F) as usize] as f32;
                    dst[j + 16] = d * KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::IQ4XS => {
            // block: d (f16), scales_h (u16), scales_l[4], qs[128] = 136 bytes per 256 values.
            for (bi, blk) in raw.chunks_exact(136).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let sc = unpack_iq4xs_scales(&blk[2..8]);
                let qs = &blk[8..136];
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let dl = d * sc[ib] as f32;
                    for j in 0..16 {
                        let b = qs[ib * 16 + j];
                        dst[ib * 32 + j] = dl * KVALUES_IQ4NL[(b & 0x0F) as usize] as f32;
                        dst[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            // block: hmask[32], qs[64], scales[12], d (f16) = 110 bytes per 256 values.
            for (bi, blk) in raw.chunks_exact(110).enumerate() {
                let (hm, qs) = (&blk[0..32], &blk[32..96]);
                let sc = unpack_q3k_scales(&blk[96..108]);
                let d = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for e in 0..256 {
                    let (n, j, l) = (e / 128, (e % 128) / 32, e % 32);
                    let q = ((qs[n * 32 + l] >> (2 * j)) & 3) as i32;
                    let hi = (hm[l] >> (n * 4 + j)) & 1;
                    let q = if hi != 0 { q } else { q - 4 };
                    dst[e] = d * sc[e / 16] as f32 * q as f32;
                }
            }
        }
        GgmlType::Q2K => {
            // block: scales[16] (low 4 bits scale, high 4 bits min), qs[64], d, dmin (f16) = 84 bytes.
            for (bi, blk) in raw.chunks_exact(84).enumerate() {
                let (sc, qs) = (&blk[0..16], &blk[16..80]);
                let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for e in 0..256 {
                    let (n, j, l) = (e / 128, (e % 128) / 32, e % 32);
                    let q = ((qs[n * 32 + l] >> (2 * j)) & 3) as f32;
                    let s = sc[e / 16];
                    dst[e] = d * (s & 0x0F) as f32 * q - dmin * (s >> 4) as f32;
                }
            }
        }
        GgmlType::Q6K => {
            for (bi, blk) in raw.chunks_exact(210).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                let dst = &mut out[bi * 256..bi * 256 + 256];
                for n_half in 0..2 {
                    let ql_p = &ql[n_half * 64..n_half * 64 + 64];
                    let qh_p = &qh[n_half * 32..n_half * 32 + 32];
                    let sc_p = &sc[n_half * 8..n_half * 8 + 8];
                    let base = n_half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_p[l] & 0x0F) | ((qh_p[l] & 0x03) << 4)) as i32 - 32;
                        let q2 =
                            ((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 0x03) << 4)) as i32 - 32;
                        let q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 0x03) << 4)) as i32 - 32;
                        let q4 =
                            ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 0x03) << 4)) as i32 - 32;
                        dst[base + l] = d * (sc_p[is] as i8 as f32) * (q1 as f32);
                        dst[base + l + 32] = d * (sc_p[is + 2] as i8 as f32) * (q2 as f32);
                        dst[base + l + 64] = d * (sc_p[is + 4] as i8 as f32) * (q3 as f32);
                        dst[base + l + 96] = d * (sc_p[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::I2S => {
            let scale = crate::tmac::read_i2s_tensor_scale(raw, n);
            crate::tmac::dequantize_i2s_slice(raw, scale, out);
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGML tensor quantization type for dequantization: {other:?}"),
            ));
        }
    }
    Ok(())
}

/// Exact reference dequantization of any supported GGML row/buffer into `f32`.
pub fn dequantize_row_slice(raw: &[u8], dtype: GgmlType, out: &mut [f32]) {
    if let Err(err) = try_dequantize_row_slice(raw, dtype, out) {
        eprintln!("[BeeBit] Warning: {err}");
        out.fill(0.0);
    }
}

/// Bytes `i`, `i + 1` of `b`.
#[inline(always)]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// The FP16 scale `d` of an `IQ1_M` block, stored in the top 4 bits of its four scale words.
pub(crate) fn iq1m_d(blk: &[u8]) -> u16 {
    (0..4).fold(0, |d, k| d | (blk[49 + 2 * k] as u16 >> 4) << (4 * k))
}

/// Grid index of values `8l .. 8l + 8` of 32-value sub-block `ib` of one `IQ1_S` (`body` = the 48 bytes after
/// `d`) or `IQ1_M` (`M`, the whole block). Bit 11 is set where 1/8 is subtracted from the grid, not added.
#[inline(always)]
pub(crate) fn iq1_index<const M: bool>(body: &[u8], ib: usize, l: usize) -> usize {
    let top = if M {
        (body[32 + 2 * ib + l / 2] >> (4 * (l % 2))) as usize & 15
    } else {
        let h = u16_at(body, 32 + 2 * ib) as usize;
        (h >> (3 * l)) & 7 | h >> 15 << 3
    };
    body[4 * ib + l] as usize | top << 8
}

/// The scales `s` (`0..8`) of the two 16-value halves of sub-block `ib`; the weights take `2s + 1`.
#[inline(always)]
pub(crate) fn iq1_scales<const M: bool>(body: &[u8], ib: usize) -> [u8; 2] {
    if M {
        let v = u16_at(body, 48 + ib / 2 * 2) >> (6 * (ib % 2));
        [v as u8 & 7, (v >> 3) as u8 & 7]
    } else {
        [(body[33 + 2 * ib] >> 4) & 7; 2]
    }
}

/// Values (+-1, +-7, +-9) and odd scales of the two halves of one `IQ1` sub-block (see [`iq1_index`]), as
/// llama.cpp's `dequantize_row_iq1_*`. The weight is `d * scale / 8 * value`.
pub fn iq1_sub_block<const M: bool>(body: &[u8], ib: usize) -> ([i8; 32], [i32; 2]) {
    let mut w = [0i8; 32];
    for (k, w) in w.iter_mut().enumerate() {
        let i = iq1_index::<M>(body, ib, k / 8);
        let g = (crate::iq_tables::IQ1_GRID[i & 2047] >> (2 * (k % 8))) as i8 & 3;
        *w = 8 * (g - 1) + if i >> 11 != 0 { -1 } else { 1 };
    }
    (w, iq1_scales::<M>(body, ib).map(|s| 2 * s as i32 + 1))
}

/// Signed grid values and the odd scales `2 * s + 1` of the two 16-value halves of 32-value
/// sub-block `ib` of one `IQ2_XXS`, `IQ2_XS` or `IQ2_S` block (`body` = the bytes after `d`), as
/// llama.cpp's `dequantize_row_iq2_*`. The weight is `d * scale / 8 * value`.
pub fn iq2_sub_block(dtype: GgmlType, body: &[u8], ib: usize) -> ([i8; 32], [i32; 2]) {
    use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
    let mut w = [0i8; 32];
    let mut ls = [0i32; 2];
    for l in 0..4 {
        let (grid, signs) = match dtype {
            GgmlType::IQ2XXS => {
                let q = &body[ib * 8..ib * 8 + 8];
                let aux = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                ls = [2 * (aux >> 28) as i32 + 1; 2];
                (IQ2XXS_GRID[q[l] as usize], KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize])
            }
            GgmlType::IQ2XS => {
                let v = u16::from_le_bytes([body[ib * 8 + 2 * l], body[ib * 8 + 2 * l + 1]]);
                let sc = body[64 + ib];
                ls = [2 * (sc & 15) as i32 + 1, 2 * (sc >> 4) as i32 + 1];
                (IQ2XS_GRID[(v & 511) as usize], KSIGNS_IQ2XS[(v >> 9) as usize])
            }
            _ => {
                let idx = body[ib * 4 + l] as usize | ((((body[64 + ib] >> (2 * l)) & 3) as usize) << 8);
                let sc = body[72 + ib];
                ls = [2 * (sc & 15) as i32 + 1, 2 * (sc >> 4) as i32 + 1];
                (IQ2S_GRID[idx], body[32 + ib * 4 + l])
            }
        };
        let g = grid.to_le_bytes();
        for j in 0..8 {
            let neg = signs & (1 << j) != 0;
            w[l * 8 + j] = if neg { -(g[j] as i8) } else { g[j] as i8 };
        }
    }
    (w, ls)
}

/// Signed grid values and odd scale `2 * s + 1` of 32-value sub-block `ib` of one `IQ3_XXS` block
/// (`body` = the 96 bytes after `d`). The weight is `d * scale / 4 * value`.
pub fn iq3xxs_sub_block(body: &[u8], ib: usize) -> ([i8; 32], i32) {
    use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    let aux = u32::from_le_bytes([body[64 + 4 * ib], body[65 + 4 * ib], body[66 + 4 * ib], body[67 + 4 * ib]]);
    let mut w = [0i8; 32];
    for k in 0..8 {
        let g = IQ3XXS_GRID[body[ib * 8 + k] as usize].to_le_bytes();
        let signs = KSIGNS_IQ2XS[((aux >> (7 * (k / 2))) & 127) as usize];
        for j in 0..4 {
            let neg = signs & (1 << ((k % 2) * 4 + j)) != 0;
            w[k * 4 + j] = if neg { -(g[j] as i8) } else { g[j] as i8 };
        }
    }
    (w, 2 * (aux >> 28) as i32 + 1)
}

/// Signed grid values and odd scale `2 * s + 1` of 32-value sub-block `ib` of one `IQ3_S` block
/// (`body` = the 108 bytes after `d`). The weight is `d * scale * value`.
pub fn iq3s_sub_block(body: &[u8], ib: usize) -> ([i8; 32], i32) {
    use crate::iq_tables::IQ3S_GRID;
    let (qs, qh, signs, scales) = (&body[0..64], &body[64..72], &body[72..104], &body[104..108]);
    let mut w = [0i8; 32];
    for k in 0..8 {
        let idx = qs[ib * 8 + k] as usize | ((((qh[ib] >> k) & 1) as usize) << 8);
        let g = IQ3S_GRID[idx].to_le_bytes();
        let sg = signs[ib * 4 + k / 2];
        for j in 0..4 {
            let neg = sg & (1 << ((k % 2) * 4 + j)) != 0;
            w[k * 4 + j] = if neg { -(g[j] as i8) } else { g[j] as i8 };
        }
    }
    let s = (scales[ib / 2] >> (4 * (ib % 2))) & 0x0F;
    (w, 2 * s as i32 + 1)
}

/// The 16 values of the non-linear 4-bit grid shared by `IQ4_NL` and `IQ4_XS` (llama.cpp's
/// `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The 8 six-bit `IQ4_XS` sub-block scales of one block (`scales_h`, `scales_l[4]`), minus 32.
pub fn unpack_iq4xs_scales(packed: &[u8]) -> [i8; 8] {
    let sh = u16::from_le_bytes([packed[0], packed[1]]);
    let mut out = [0i8; 8];
    for (ib, o) in out.iter_mut().enumerate() {
        let lo = (packed[2 + ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let hi = ((sh >> (2 * ib)) & 3) as u8;
        *o = ((lo | (hi << 4)) as i32 - 32) as i8;
    }
    out
}

/// The 16 six-bit `Q3_K` sub-block scales of one block, minus 32 (as llama.cpp's
/// `dequantize_row_q3_K`).
pub fn unpack_q3k_scales(packed: &[u8]) -> [i8; 16] {
    let mut out = [0i8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        let lo = if i < 8 { packed[i] & 0x0F } else { packed[i - 8] >> 4 };
        let hi = (packed[8 + i % 4] >> (2 * (i / 4))) & 3;
        *o = ((lo | (hi << 4)) as i32 - 32) as i8;
    }
    out
}

#[inline]
pub fn unpack_q4k_scales(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        mn[j] = scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, mn)
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
    let len_u64 = read_u64(r)?;
    if len_u64 > MAX_STRING_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GGUF string length {len_u64} exceeds 64 MiB limit"),
        ));
    }
    let len = len_u64 as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_metadata_value<R: Read>(r: &mut R, vtype: u32, depth: usize) -> io::Result<MetadataValue> {
    const MAX_ARRAY_LEN: u64 = 16_000_000;
    if depth > 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF metadata nesting depth exceeded",
        ));
    }
    match vtype {
        0 => Ok(MetadataValue::U8(read_u8(r)?)),
        1 => Ok(MetadataValue::I8(read_u8(r)? as i8)),
        2 => Ok(MetadataValue::U16(read_u16(r)?)),
        3 => Ok(MetadataValue::I16(read_u16(r)? as i16)),
        4 => Ok(MetadataValue::U32(read_u32(r)?)),
        5 => Ok(MetadataValue::I32(read_u32(r)? as i32)),
        6 => Ok(MetadataValue::F32(read_f32(r)?)),
        7 => Ok(MetadataValue::Bool(read_u8(r)? != 0)),
        8 => Ok(MetadataValue::String(read_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let len_u64 = read_u64(r)?;
            if len_u64 > MAX_ARRAY_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("GGUF array length {len_u64} exceeds safety limit"),
                ));
            }
            let len = len_u64 as usize;
            match elem_type {
                8 => {
                    let mut v = Vec::with_capacity(len.min(65_536));
                    for _ in 0..len {
                        v.push(read_string(r)?);
                    }
                    Ok(MetadataValue::ArrayString(v))
                }
                6 => {
                    let mut v = Vec::with_capacity(len.min(65_536));
                    for _ in 0..len {
                        v.push(read_f32(r)?);
                    }
                    Ok(MetadataValue::ArrayF32(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(len.min(65_536));
                    for _ in 0..len {
                        v.push(read_u32(r)? as i32);
                    }
                    Ok(MetadataValue::ArrayI32(v))
                }
                4 => {
                    let mut v = Vec::with_capacity(len.min(65_536));
                    for _ in 0..len {
                        v.push(read_u32(r)?);
                    }
                    Ok(MetadataValue::ArrayU32(v))
                }
                7 => {
                    let mut v = Vec::with_capacity(len.min(65_536));
                    for _ in 0..len {
                        v.push(matches!(read_metadata_value(r, 7, depth + 1)?, MetadataValue::Bool(true)));
                    }
                    Ok(MetadataValue::ArrayBool(v))
                }
                other => {
                    for _ in 0..len {
                        let _ = read_metadata_value(r, other, depth + 1)?;
                    }
                    Ok(MetadataValue::ArrayOther(len))
                }
            }
        }
        10 => Ok(MetadataValue::U64(read_u64(r)?)),
        11 => Ok(MetadataValue::I64(read_u64(r)? as i64)),
        12 => Ok(MetadataValue::F64(read_f64(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown GGUF metadata value type: {other}"),
        )),
    }
}

/// Minimal GGUF v3 writer: metadata plus raw tensor payloads (already in their GGML layout).
/// Used by tests and fixture tools to build small synthetic models without Python.
pub struct GgufWriter {
    alignment: usize,
    kv: Vec<(String, MetadataValue)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            alignment: 32,
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Adds (or replaces) a metadata key.
    pub fn add_kv(&mut self, key: &str, value: MetadataValue) {
        if let Some(slot) = self.kv.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value;
        } else {
            self.kv.push((key.to_string(), value));
        }
    }

    /// Adds a tensor. `dims` are GGML order (`dims[0]` = columns); `data` must be the exact
    /// payload for `ggml_type` (`ggml_type.byte_size(product of dims)` bytes).
    pub fn add_tensor(
        &mut self,
        name: &str,
        dims: &[u64],
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> io::Result<()> {
        let n: u64 = dims.iter().product();
        let expected = ggml_type.checked_byte_size(n as usize)?;
        if data.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("tensor {name}: {} bytes given, {expected} expected", data.len()),
            ));
        }
        self.tensors.push((name.to_string(), dims.to_vec(), ggml_type, data));
        Ok(())
    }

    pub fn add_tensor_f32(&mut self, name: &str, dims: &[u64], values: &[f32]) -> io::Result<()> {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.add_tensor(name, dims, GgmlType::F32, data)
    }

    pub fn add_tensor_f16(&mut self, name: &str, dims: &[u64], values: &[f32]) -> io::Result<()> {
        let data = values.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        self.add_tensor(name, dims, GgmlType::F16, data)
    }

    pub fn write_to<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        use std::io::Write;
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (key, value) in &self.kv {
            write_string(&mut out, key);
            write_metadata_value(&mut out, key, value)?;
        }
        let align = self.alignment as u64;
        let mut offset = 0u64;
        for (name, dims, ty, data) in &self.tensors {
            write_string(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset = (offset + data.len() as u64 + align - 1) / align * align;
        }
        while out.len() % self.alignment != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &self.tensors {
            out.extend_from_slice(data);
            while out.len() % self.alignment != 0 {
                out.push(0);
            }
        }
        let mut f = File::create(path)?;
        f.write_all(&out)?;
        f.flush()
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_metadata_value(out: &mut Vec<u8>, key: &str, v: &MetadataValue) -> io::Result<()> {
    fn tag(out: &mut Vec<u8>, t: u32) {
        out.extend_from_slice(&t.to_le_bytes());
    }
    match v {
        MetadataValue::U8(x) => {
            tag(out, 0);
            out.push(*x);
        }
        MetadataValue::I8(x) => {
            tag(out, 1);
            out.push(*x as u8);
        }
        MetadataValue::U16(x) => {
            tag(out, 2);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::I16(x) => {
            tag(out, 3);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::U32(x) => {
            tag(out, 4);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::I32(x) => {
            tag(out, 5);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::F32(x) => {
            tag(out, 6);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::Bool(x) => {
            tag(out, 7);
            out.push(u8::from(*x));
        }
        MetadataValue::String(s) => {
            tag(out, 8);
            write_string(out, s);
        }
        MetadataValue::U64(x) => {
            tag(out, 10);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::I64(x) => {
            tag(out, 11);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::F64(x) => {
            tag(out, 12);
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetadataValue::ArrayString(a) => {
            tag(out, 9);
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for s in a {
                write_string(out, s);
            }
        }
        MetadataValue::ArrayF32(a) => {
            tag(out, 9);
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        MetadataValue::ArrayI32(a) => {
            tag(out, 9);
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        MetadataValue::ArrayU32(a) => {
            tag(out, 9);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        MetadataValue::ArrayBool(a) => {
            tag(out, 9);
            out.extend_from_slice(&7u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            out.extend(a.iter().map(|&x| x as u8));
        }
        MetadataValue::ArrayOther(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("metadata key {key}: array contents were not kept by the reader"),
            ));
        }
    }
    Ok(())
}
