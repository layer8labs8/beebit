//! Chats of the page on this computer: one JSON file per chat in `<beebit_home>/chats`.
//! A browser keeps its data per address and port and may be set to keep none, so the page
//! leaves its chats here.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub fn dir() -> PathBuf {
    crate::pull::beebit_home().join("chats")
}

/// The id is the file name: `c_` and then only small letters, digits and `_`.
pub fn is_id(id: &str) -> bool {
    id.len() <= 64
        && id.strip_prefix("c_").is_some_and(|r| {
            !r.is_empty() && r.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        })
}

/// All chats, one per line. The page skips a line it cannot read, so a damaged file hides only itself.
/// Opening a file can take 10 ms while a virus scanner looks at it, so several are read at a time.
pub fn list(dir: &Path) -> String {
    let files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".json")).is_some_and(is_id))
        .map(|e| e.path())
        .collect();
    let read = |part: &[PathBuf]| -> String {
        let chats = part.iter().filter_map(|f| std::fs::read_to_string(f).ok());
        chats.map(|c| c.replace(['\n', '\r'], " ") + "\n").collect()
    };
    std::thread::scope(|s| {
        let parts: Vec<_> = files.chunks(files.len().div_ceil(8).max(8)).map(|p| s.spawn(move || read(p))).collect();
        parts.into_iter().filter_map(|t| t.join().ok()).collect()
    })
}

/// Writes the chat next to its old file and then swaps them: a power cut leaves the old or the new one.
pub fn save(dir: &Path, id: &str, chat: &str) -> std::io::Result<()> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    check(id)?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{id}.{}-{}.tmp", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let written = opts.open(&tmp).and_then(|mut f| {
        f.write_all(chat.as_bytes())?;
        f.sync_all()
    });
    let res = written.and_then(|_| std::fs::rename(&tmp, dir.join(format!("{id}.json"))));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// A chat that is already gone is fine.
pub fn delete(dir: &Path, id: &str) -> std::io::Result<()> {
    check(id)?;
    match std::fs::remove_file(dir.join(format!("{id}.json"))) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

fn check(id: &str) -> std::io::Result<()> {
    if is_id(id) {
        return Ok(());
    }
    Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a chat id"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chats_are_saved_listed_and_deleted() {
        let dir = std::env::temp_dir().join(format!("beebit chats ə {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(list(&dir), "", "no folder yet");
        save(&dir, "c_1_ab", r#"{"id":"c_1_ab","title":"old"}"#).unwrap();
        save(&dir, "c_1_ab", "{\"id\":\"c_1_ab\",\n\"title\":\"Salam 🐝\"}").unwrap();
        save(&dir, "c_2", r#"{"id":"c_2"}"#).unwrap();
        std::fs::write(dir.join("notes.txt"), "x").unwrap();
        std::fs::write(dir.join("c_3.json"), [0xff, 0xfe]).unwrap();
        let all = list(&dir);
        let mut lines: Vec<&str> = all.lines().collect();
        lines.sort();
        assert_eq!(lines, ["{\"id\":\"c_1_ab\", \"title\":\"Salam 🐝\"}", r#"{"id":"c_2"}"#]);
        assert!(!std::fs::read_dir(&dir).unwrap().flatten().any(|e| e.path().extension().is_some_and(|x| x == "tmp")));
        delete(&dir, "c_2").unwrap();
        delete(&dir, "c_2").unwrap();
        assert_eq!(list(&dir).lines().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chat_id_cannot_leave_the_folder() {
        let dir = std::env::temp_dir().join("beebit-chats-never-made");
        for id in ["", "c_", "x_1", "c_../a", "c_a/b", "c_a\\b", "c_a.b", "c_a:b", "c_A", "c_ə", &format!("c_{}", "a".repeat(63))] {
            assert!(!is_id(id), "{id}");
            assert!(save(&dir, id, "{}").is_err() && delete(&dir, id).is_err(), "{id}");
        }
        assert!(!dir.exists());
        assert!(is_id("c_1766700000000_x7ab") && is_id("c_1766700000000"));
    }
}
