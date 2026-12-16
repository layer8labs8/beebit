//! Zero-dependency Windows icon resource embedder for `beebit.exe`.
//!
//! Reads `assets/beebit.ico` and embeds `RT_ICON` (type 3) + `RT_GROUP_ICON` (type 14, ID 1)
//! directly into the `beebit` binary with zero external crates and zero external tools
//! (`windres`/`rc.exe` not required):
//! - Windows MSVC (`link.exe`): emits a standard Win32 `.res` file (`beebit_icon.res`), which
//!   `link.exe` converts natively via `cvtres` and merges cleanly.
//! - Windows GNU (`ld.exe`): emits a standard PE/COFF `.rsrc` object file (`beebit_icon.o`).
//! - Linux / macOS / non-Windows targets: clean no-op.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=assets/beebit.ico");
    println!("cargo:rerun-if-changed=build.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let ico_path = PathBuf::from("assets/beebit.ico");
    let Ok(ico_bytes) = fs::read(&ico_path) else {
        return;
    };
    let Ok((group_blob, icon_blobs)) = parse_ico(&ico_bytes) else {
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        let res = build_icon_res(&group_blob, &icon_blobs);
        let res_path = out_dir.join("beebit_icon.res");
        fs::write(&res_path, &res).expect("write beebit_icon.res");
        println!("cargo:rustc-link-arg-bin=beebit={}", res_path.display());
        return;
    }

    let (machine, reloc_type): (u16, u16) = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => (0x8664, 0x0003),  // IMAGE_FILE_MACHINE_AMD64, IMAGE_REL_AMD64_ADDR32NB
        Ok("aarch64") => (0xAA64, 0x0002), // IMAGE_FILE_MACHINE_ARM64, IMAGE_REL_ARM64_ADDR32NB
        Ok("x86") => (0x014C, 0x0007),     // IMAGE_FILE_MACHINE_I386,  IMAGE_REL_I386_DIR32NB
        _ => return,
    };

    let obj = build_icon_coff(&group_blob, &icon_blobs, machine, reloc_type);
    let obj_path = out_dir.join("beebit_icon.o");
    fs::write(&obj_path, &obj).expect("write beebit_icon.o");
    println!("cargo:rustc-link-arg-bin=beebit={}", obj_path.display());
}

fn read_u16_le(b: &[u8], off: usize) -> Result<u16, ()> {
    let s = b.get(off..off + 2).ok_or(())?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, ()> {
    let s = b.get(off..off + 4).ok_or(())?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_ico(ico: &[u8]) -> Result<(Vec<u8>, Vec<&[u8]>), ()> {
    if ico.len() < 6 || read_u16_le(ico, 0)? != 0 || read_u16_le(ico, 2)? != 1 {
        return Err(());
    }
    let count = read_u16_le(ico, 4)? as usize;
    if count == 0 || ico.len() < 6 + count * 16 {
        return Err(());
    }

    let mut group_blob = Vec::with_capacity(6 + count * 14);
    group_blob.extend_from_slice(&0u16.to_le_bytes());
    group_blob.extend_from_slice(&1u16.to_le_bytes());
    group_blob.extend_from_slice(&(count as u16).to_le_bytes());

    let mut icon_blobs: Vec<&[u8]> = Vec::with_capacity(count);
    for i in 0..count {
        let e = 6 + i * 16;
        let bytes_in_res = read_u32_le(ico, e + 8)? as usize;
        let img_off = read_u32_le(ico, e + 12)? as usize;
        let img = ico
            .get(img_off..img_off.checked_add(bytes_in_res).ok_or(())?)
            .ok_or(())?;
        icon_blobs.push(img);

        // GRPICONDIRENTRY: first 12 bytes match ICONDIRENTRY, followed by u16 resource ID (1..=count)
        group_blob.extend_from_slice(&ico[e..e + 12]);
        group_blob.extend_from_slice(&((i + 1) as u16).to_le_bytes());
    }

    Ok((group_blob, icon_blobs))
}

/// Emits a standard Win32 binary `.res` file consumable directly by MSVC `link.exe`.
fn build_icon_res(group_blob: &[u8], icon_blobs: &[&[u8]]) -> Vec<u8> {
    let total_payload: usize = icon_blobs.iter().map(|b| b.len() + 36).sum::<usize>() + group_blob.len() + 68;
    let mut res = Vec::with_capacity(total_payload);

    // Mandatory 32-byte Win32 `.res` magic null resource header
    push_res_entry(&mut res, 0, 0, 0, 0, &[]);

    // Individual RT_ICON (type = 3) entries, IDs 1..=count
    for (i, blob) in icon_blobs.iter().enumerate() {
        push_res_entry(&mut res, 3, (i + 1) as u16, 0x1030, 0x0409, blob);
    }

    // RT_GROUP_ICON (type = 14), ID 1
    push_res_entry(&mut res, 14, 1, 0x1030, 0x0409, group_blob);

    res
}

fn push_res_entry(
    buf: &mut Vec<u8>,
    type_id: u16,
    name_id: u16,
    memory_flags: u16,
    language_id: u16,
    data: &[u8],
) {
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes()); // DataSize
    buf.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize = 0x20
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes()); // TYPE ordinal marker
    buf.extend_from_slice(&type_id.to_le_bytes()); // TYPE ordinal ID
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes()); // NAME ordinal marker
    buf.extend_from_slice(&name_id.to_le_bytes()); // NAME ordinal ID
    buf.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    buf.extend_from_slice(&memory_flags.to_le_bytes()); // MemoryFlags
    buf.extend_from_slice(&language_id.to_le_bytes()); // LanguageId
    buf.extend_from_slice(&0u32.to_le_bytes()); // Version
    buf.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    buf.extend_from_slice(data);
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

fn push_dir_header(buf: &mut Vec<u8>, n_id_entries: u16) {
    buf.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    buf.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    buf.extend_from_slice(&0u16.to_le_bytes()); // MajorVersion
    buf.extend_from_slice(&0u16.to_le_bytes()); // MinorVersion
    buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfNamedEntries
    buf.extend_from_slice(&n_id_entries.to_le_bytes()); // NumberOfIdEntries
}

fn push_dir_entry(buf: &mut Vec<u8>, id: u32, offset_or_subdir: u32) {
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&offset_or_subdir.to_le_bytes());
}

/// Emits a standard PE/COFF `.rsrc` object file for Windows GNU `ld.exe`.
fn build_icon_coff(group_blob: &[u8], icon_blobs: &[&[u8]], machine: u16, reloc_type: u16) -> Vec<u8> {
    let count = icon_blobs.len();

    // Compute exact .rsrc layout offsets:
    //   [Level 1 root: 2 entries (RT_ICON=3, RT_GROUP_ICON=14)]
    //   [Level 2 RT_ICON: count entries (IDs 1..=count)]
    //   [Level 2 RT_GROUP_ICON: 1 entry (ID 1)]
    //   [Level 3 languages: count + 1 tables (each 16+8 = 24 bytes, lang 0x0409)]
    //   [IMAGE_RESOURCE_DATA_ENTRY: count + 1 entries (16 bytes each)]
    //   [Payloads: count icon blobs + 1 group blob, each 4-byte aligned]
    let off_l1: u32 = 0;
    let off_l2_icons: u32 = off_l1 + 16 + 2 * 8;
    let off_l2_group: u32 = off_l2_icons + 16 + (count as u32) * 8;
    let off_l3_base: u32 = off_l2_group + 16 + 8;
    let total_leaves = count + 1;
    let off_data_entries: u32 = off_l3_base + (total_leaves as u32) * 24;
    let off_payload_base: u32 = off_data_entries + (total_leaves as u32) * 16;

    let payload_est: usize = icon_blobs.iter().map(|b| b.len() + 4).sum::<usize>() + group_blob.len() + 16;
    let mut rsrc = Vec::<u8>::with_capacity(off_payload_base as usize + payload_est);

    // Level 1: Root directory (sorted ascending by type ID: 3 then 14)
    push_dir_header(&mut rsrc, 2);
    push_dir_entry(&mut rsrc, 3, 0x8000_0000 | off_l2_icons); // RT_ICON
    push_dir_entry(&mut rsrc, 14, 0x8000_0000 | off_l2_group); // RT_GROUP_ICON

    // Level 2 (RT_ICON): IDs 1..=count
    debug_assert_eq!(rsrc.len() as u32, off_l2_icons);
    push_dir_header(&mut rsrc, count as u16);
    for i in 0..count {
        let l3_off = off_l3_base + (i as u32) * 24;
        push_dir_entry(&mut rsrc, (i + 1) as u32, 0x8000_0000 | l3_off);
    }

    // Level 2 (RT_GROUP_ICON): ID 1
    debug_assert_eq!(rsrc.len() as u32, off_l2_group);
    push_dir_header(&mut rsrc, 1);
    let l3_group_off = off_l3_base + (count as u32) * 24;
    push_dir_entry(&mut rsrc, 1, 0x8000_0000 | l3_group_off);

    // Level 3: Language directories (en-US = 0x0409) pointing to IMAGE_RESOURCE_DATA_ENTRY
    debug_assert_eq!(rsrc.len() as u32, off_l3_base);
    for k in 0..total_leaves {
        push_dir_header(&mut rsrc, 1);
        push_dir_entry(&mut rsrc, 0x0409, off_data_entries + (k as u32) * 16);
    }

    // Precompute aligned payload offsets and emit IMAGE_RESOURCE_DATA_ENTRY records + relocations
    debug_assert_eq!(rsrc.len() as u32, off_data_entries);
    let mut payloads: Vec<&[u8]> = Vec::with_capacity(total_leaves);
    payloads.extend_from_slice(icon_blobs);
    payloads.push(group_blob);

    let mut reloc_offsets: Vec<u32> = Vec::with_capacity(total_leaves);
    let mut cur_payload_off = off_payload_base;
    for blob in &payloads {
        reloc_offsets.push(rsrc.len() as u32);
        rsrc.extend_from_slice(&cur_payload_off.to_le_bytes()); // OffsetToData (relocated via ADDR32NB)
        rsrc.extend_from_slice(&(blob.len() as u32).to_le_bytes()); // Size
        rsrc.extend_from_slice(&0u32.to_le_bytes()); // CodePage
        rsrc.extend_from_slice(&0u32.to_le_bytes()); // Reserved
        cur_payload_off = (cur_payload_off + blob.len() as u32 + 3) & !3;
    }

    // Emit payloads (4-byte aligned)
    debug_assert_eq!(rsrc.len() as u32, off_payload_base);
    for blob in &payloads {
        rsrc.extend_from_slice(blob);
        while rsrc.len() % 4 != 0 {
            rsrc.push(0);
        }
    }

    // Wrap `.rsrc` inside a standard COFF object file
    let ptr_raw_data: u32 = 20 + 40;
    let ptr_relocs: u32 = ptr_raw_data + rsrc.len() as u32;
    let ptr_symtab: u32 = ptr_relocs + (reloc_offsets.len() as u32) * 10;

    let mut obj = Vec::<u8>::with_capacity(ptr_symtab as usize + 18 + 4);

    // IMAGE_FILE_HEADER (20 bytes)
    obj.extend_from_slice(&machine.to_le_bytes());
    obj.extend_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    obj.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    obj.extend_from_slice(&ptr_symtab.to_le_bytes());
    obj.extend_from_slice(&1u32.to_le_bytes()); // NumberOfSymbols = 1
    obj.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
    obj.extend_from_slice(&0u16.to_le_bytes()); // Characteristics

    // IMAGE_SECTION_HEADER (40 bytes)
    obj.extend_from_slice(b".rsrc\0\0\0");
    obj.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
    obj.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
    obj.extend_from_slice(&(rsrc.len() as u32).to_le_bytes()); // SizeOfRawData
    obj.extend_from_slice(&ptr_raw_data.to_le_bytes());
    obj.extend_from_slice(&ptr_relocs.to_le_bytes());
    obj.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
    obj.extend_from_slice(&(reloc_offsets.len() as u16).to_le_bytes());
    obj.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
    obj.extend_from_slice(&0x4000_0040u32.to_le_bytes()); // INITIALIZED_DATA | MEM_READ

    // Section raw bytes
    obj.extend_from_slice(&rsrc);

    // Relocations (10 bytes each) referencing symbol 0 (`.rsrc`)
    for va in &reloc_offsets {
        obj.extend_from_slice(&va.to_le_bytes());
        obj.extend_from_slice(&0u32.to_le_bytes()); // SymbolTableIndex = 0
        obj.extend_from_slice(&reloc_type.to_le_bytes());
    }

    // Symbol table: 1 static section symbol for `.rsrc` (18 bytes)
    obj.extend_from_slice(b".rsrc\0\0\0");
    obj.extend_from_slice(&0u32.to_le_bytes()); // Value
    obj.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber = 1
    obj.extend_from_slice(&0u16.to_le_bytes()); // Type
    obj.push(3u8); // IMAGE_SYM_CLASS_STATIC
    obj.push(0u8); // NumberOfAuxSymbols

    // Empty string table (4-byte size = 4)
    obj.extend_from_slice(&4u32.to_le_bytes());

    obj
}
