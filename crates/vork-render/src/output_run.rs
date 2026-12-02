//! Destination ownership and the incomplete -> complete output transition.
use anyhow::{Context, Result};
use std::{
    fs,
    io::Write,
    ops::RangeInclusive,
    path::{Path, PathBuf},
};
use vork_limits::{EXR_FRAME_FIELD, OUTPUT_FRAME_DIGITS};

pub(crate) fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    if super::shot::directory_marked(path) || path.extension().is_none() {
        path.join(suffix)
    } else {
        super::shot::sidecar(path, suffix)
    }
}

fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("remove previous output {}", path.display())),
    }
}

fn numbered(value: &str) -> bool {
    value.len() >= OUTPUT_FRAME_DIGITS && value.bytes().all(|b| b.is_ascii_digit())
}

fn png_suffix(value: &str) -> bool {
    matches!(
        value,
        ".png"
            | ".depth.png"
            | ".object_index.png"
            | ".view_normal.png"
            | ".motion.png"
            | ".shadow_catcher.png"
    ) || value
        .strip_prefix(".aov.")
        .and_then(|v| v.strip_suffix(".png"))
        .is_some_and(|v| {
            !v.is_empty()
                && v.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
}

fn exr_name(pattern: &str, digits: &str) -> String {
    pattern.replace(EXR_FRAME_FIELD, digits)
}

pub(crate) fn exr_frame_path(path: &Path, frame: usize) -> PathBuf {
    let name = path.file_name().unwrap().to_string_lossy();
    path.with_file_name(exr_name(&name, &format!("{frame:0OUTPUT_FRAME_DIGITS$}")))
}

fn owns(path: &Path, name: &std::ffi::OsStr, frames: Option<&RangeInclusive<u32>>) -> bool {
    if super::shot::directory_marked(path) || path.extension().is_none() {
        let Some(name) = name.to_str() else {
            return false;
        };
        let i = name.find('.').unwrap_or(name.len());
        numbered(&name[..i])
            && png_suffix(&name[i..])
            && frames
                .is_none_or(|frames| name[..i].parse::<u32>().is_ok_and(|n| frames.contains(&n)))
    } else if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
    {
        let Some(name) = name.to_str() else {
            return false;
        };
        let pattern = path.file_name().unwrap().to_string_lossy();
        let Some((prefix, _)) = pattern.split_once(EXR_FRAME_FIELD) else {
            return false;
        };
        let Some(rest) = name.strip_prefix(prefix) else {
            return false;
        };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        (OUTPUT_FRAME_DIGITS..=digits).any(|n| {
            exr_name(&pattern, &rest[..n]) == name
                && frames.is_none_or(|frames| {
                    rest[..n].parse::<u32>().is_ok_and(|n| frames.contains(&n))
                })
        })
    } else if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        name == path.file_name().unwrap()
            || name
                .to_str()
                .and_then(|name| {
                    name.strip_prefix(path.file_stem().unwrap().to_string_lossy().as_ref())
                })
                .is_some_and(png_suffix)
    } else {
        name == path.file_name().unwrap()
    }
}

// A namespace is a small regular filename language. EXR placeholders may repeat;
// treating their digits independently is conservative for overlap admission.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
enum Token {
    Byte(u8),
    Digit,
    DigitTail,
    Aov,
    AovTail,
}
fn accepts(token: Token, byte: u8) -> bool {
    match token {
        // Reserve ASCII case variants too, so admission is safe on case-insensitive volumes.
        Token::Byte(value) => byte.eq_ignore_ascii_case(&value),
        Token::Digit | Token::DigitTail => byte.is_ascii_digit(),
        Token::Aov | Token::AovTail => byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'),
    }
}
fn literal(bytes: &[u8]) -> Vec<Token> {
    bytes.iter().copied().map(Token::Byte).collect()
}
fn pattern(bytes: &[u8]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut rest = bytes;
    let field = EXR_FRAME_FIELD.as_bytes();
    while let Some(index) = rest.windows(field.len()).position(|part| part == field) {
        tokens.extend(literal(&rest[..index]));
        tokens.extend(std::iter::repeat_n(Token::Digit, OUTPUT_FRAME_DIGITS));
        tokens.push(Token::DigitTail);
        rest = &rest[index + field.len()..];
    }
    tokens.extend(literal(rest));
    tokens
}
fn repeating(token: Token) -> bool {
    matches!(token, Token::DigitTail | Token::AovTail)
}
fn intersects(a: &[Token], b: &[Token]) -> bool {
    let mut pending = vec![(0, 0)];
    let mut seen = std::collections::BTreeSet::new();
    while let Some((i, j)) = pending.pop() {
        if !seen.insert((i, j)) {
            continue;
        }
        if i == a.len() && j == b.len() {
            return true;
        }
        let a_token = a.get(i).copied();
        let b_token = b.get(j).copied();
        if a_token.is_some_and(repeating) {
            pending.push((i + 1, j));
        }
        if b_token.is_some_and(repeating) {
            pending.push((i, j + 1));
        }
        if let (Some(a), Some(b)) = (a_token, b_token) {
            // Both variable character classes contain ASCII digits.
            let shared = match (a, b) {
                (Token::Byte(byte), token) | (token, Token::Byte(byte)) => accepts(token, byte),
                _ => true,
            };
            if shared {
                pending.push((
                    i + usize::from(!repeating(a)),
                    j + usize::from(!repeating(b)),
                ));
            }
        }
    }
    false
}
fn conflicts(a_dir: &Path, a: &[Vec<Token>], b_dir: &Path, b: &[Vec<Token>]) -> bool {
    if a_dir == b_dir {
        return a.iter().any(|a| b.iter().any(|b| intersects(a, b)));
    }
    // A generated file cannot also be a containing directory of another output.
    let contains = |parent: &Path, names: &[Vec<Token>], child: &Path| {
        child
            .strip_prefix(parent)
            .ok()
            .and_then(|rest| rest.components().next())
            .is_some_and(|part| {
                names
                    .iter()
                    .any(|name| intersects(name, &literal(part.as_os_str().as_encoded_bytes())))
            })
    };
    contains(a_dir, a, b_dir) || contains(b_dir, b, a_dir)
}
fn directory(path: &Path) -> &Path {
    if super::shot::directory_marked(path) || path.extension().is_none() {
        path
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }
}
fn namespace(path: &Path) -> Vec<Vec<Token>> {
    let is_directory = super::shot::directory_marked(path) || path.extension().is_none();
    let mut names: Vec<Vec<Token>> = [
        "meta.json",
        "meta.json.pending",
        "camera.json",
        "timings.json",
    ]
    .iter()
    .map(|suffix| {
        literal(
            sidecar(path, suffix)
                .file_name()
                .unwrap()
                .as_encoded_bytes(),
        )
    })
    .collect();
    if is_directory
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        let stem = if is_directory {
            let mut color = pattern(EXR_FRAME_FIELD.as_bytes());
            color.extend(literal(b".png"));
            names.push(color);
            pattern(EXR_FRAME_FIELD.as_bytes())
        } else {
            names.push(literal(path.file_name().unwrap().as_encoded_bytes()));
            literal(path.file_stem().unwrap().to_string_lossy().as_bytes())
        };
        for suffix in [
            ".depth.png",
            ".object_index.png",
            ".view_normal.png",
            ".motion.png",
            ".shadow_catcher.png",
        ] {
            let mut name = stem.clone();
            name.extend(literal(suffix.as_bytes()));
            names.push(name);
        }
        let mut aov = stem;
        aov.extend(literal(b".aov."));
        // At least one AOV character, then zero or more.
        aov.push(Token::Aov);
        aov.push(Token::AovTail);
        aov.extend(literal(b".png"));
        names.push(aov);
    } else if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
    {
        names.push(pattern(path.file_name().unwrap().to_string_lossy().as_bytes()));
    } else {
        names.push(literal(path.file_name().unwrap().as_encoded_bytes()));
    }
    names
}

mod claim;
use claim::Claim;

pub(crate) struct OutputRun {
    _claims: Vec<Claim>,
    manifests: Vec<PathBuf>,
}

fn stage(
    path: &Path,
    write: impl FnOnce(&mut tempfile::NamedTempFile) -> Result<()>,
) -> Result<tempfile::NamedTempFile> {
    let mut staging = tempfile::Builder::new();
    staging.prefix(".vork-stage-").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staging.permissions(fs::Permissions::from_mode(0o666));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = staging
        .tempfile_in(parent)
        .with_context(|| format!("stage {}", path.display()))?;
    write(&mut file)?;
    Ok(file)
}

fn publish(file: tempfile::NamedTempFile, path: &Path) -> Result<()> {
    file.persist(path)
        .map_err(|error| error.error)
        .with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    publish(stage(path, |file| Ok(file.write_all(bytes)?))?, path)
}

pub(crate) fn write_wav(path: &Path, frames: &[vork_audio::Frame]) -> Result<()> {
    publish(
        stage(path, |file| vork_audio::write_wav(file.path(), frames))?,
        path,
    )
}

impl OutputRun {
    /// Called before any encoder attaches or frame writer opens a final path.
    /// Invalidation is eager, so process termination needs no destructor/handler.
    /// `frames` limits numbered PNG/EXR cleanup; None replaces the whole clip.
    /// Completion, camera and timing sidecars always belong to this run alone.
    pub(crate) fn begin(paths: &[PathBuf], frames: Option<RangeInclusive<u32>>) -> Result<Self> {
        let directories: Vec<_> = paths
            .iter()
            .map(|path| fs::canonicalize(directory(path)))
            .collect::<std::io::Result<_>>()?;
        let namespaces: Vec<_> = paths.iter().map(|path| namespace(path)).collect();
        for i in 0..paths.len() {
            for j in 0..i {
                if conflicts(
                    &directories[i],
                    &namespaces[i],
                    &directories[j],
                    &namespaces[j],
                ) {
                    return Err(anyhow::anyhow!(
                        "overlapping output namespaces: {} and {}",
                        paths[j].display(),
                        paths[i].display()
                    )
                    .context(crate::failure::FailureKind::Usage));
                }
            }
        }
        let mut by_directory = std::collections::BTreeMap::<_, Vec<_>>::new();
        for ((directory, path), names) in directories.iter().zip(paths).zip(namespaces) {
            by_directory
                .entry(directory)
                .or_default()
                .push((path, names));
        }
        // Claim every destination before invalidating any previous output.
        let claims = by_directory
            .into_iter()
            .map(|(directory, names)| Claim::acquire(directory, &names))
            .collect::<Result<Vec<_>>>()?;
        let manifests: Vec<_> = paths
            .iter()
            .map(|path| sidecar(path, "meta.json"))
            .collect();
        // Invalidate every destination before deleting any data.
        for manifest in &manifests {
            remove(manifest)?;
        }
        for path in paths {
            for suffix in ["camera.json", "timings.json", "meta.json.pending"] {
                remove(&sidecar(path, suffix))?;
            }
            for entry in fs::read_dir(directory(path))? {
                let entry = entry?;
                if owns(path, &entry.file_name(), frames.as_ref()) {
                    remove(&entry.path())?;
                }
            }
        }
        Ok(Self {
            _claims: claims,
            manifests,
        })
    }

    /// All data, camera and diagnostic writes must succeed before this call.
    pub(crate) fn complete(&self, metadata: &[(PathBuf, Vec<u8>)]) -> Result<()> {
        let staged = metadata
            .iter()
            .map(|(path, bytes)| stage(path, |file| Ok(file.write_all(bytes)?)))
            .collect::<Result<Vec<_>>>()?;
        for ((path, _), file) in metadata.iter().zip(staged) {
            if let Err(error) = publish(file, path) {
                // A later publication failure must not leave an earlier manifest.
                let cleanup: Vec<_> = self
                    .manifests
                    .iter()
                    .filter_map(|manifest| remove(manifest).err())
                    .map(|error| format!("{error:#}"))
                    .collect();
                return Err(error.context(format!(
                    "publish output metadata{}",
                    if cleanup.is_empty() {
                        String::new()
                    } else {
                        format!("; cleanup also failed: {}", cleanup.join("; "))
                    }
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exr_frame_expansion_preserves_case_and_replaces_each_field() {
        let path = Path::new("sub-%06d/Take-%06d-copy-%06d.EXR");
        let frame = exr_frame_path(path, 1_000_000);
        assert_eq!(frame, Path::new("sub-%06d/Take-1000000-copy-1000000.EXR"));
        assert!(owns(path, frame.file_name().unwrap(), Some(&(1_000_000..=1_000_000))));
        assert!(!owns(path, frame.with_extension("exr").file_name().unwrap(), None));
    }

    #[test]
    fn selected_frames_preserve_other_invocations_even_on_failure() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-range-{}", std::process::id()));
        for destination in ["frames", "frames.v2/", "clip-%06d.exr", "repeat-%06d2-%06d.exr", "Take-%06d.EXR"] {
            let path = root.join(destination);
            let dir = directory(&path);
            fs::create_dir_all(dir)?;
            let names = |frame: u32| -> Vec<String> {
                if destination.contains(EXR_FRAME_FIELD) {
                    vec![destination.replace("%06d", &format!("{frame:06}"))]
                } else {
                    [".png", ".depth.png", ".aov.old.png"].iter()
                        .map(|suffix| format!("{frame:06}{suffix}")).collect()
                }
            };
            // First invocation saves frame 216 and publishes completion metadata.
            let run = OutputRun::begin(std::slice::from_ref(&path), Some(216..=216))?;
            for name in names(216) { fs::write(dir.join(name), "first success")?; }
            run.complete(&[(sidecar(&path, "meta.json"), b"first metadata".to_vec())])?;
            drop(run);
            for frame in [217, 218, 219, 1_000_000] {
                for name in names(frame) { fs::write(dir.join(name), "old")?; }
            }
            fs::write(dir.join("notes.png"), "unrelated")?;
            for suffix in ["camera.json", "timings.json", "meta.json.pending"] {
                fs::write(sidecar(&path, suffix), "old")?;
            }
            // A second invocation fails before saving anything. Only its inclusive
            // interval and per-run sidecars may have been invalidated.
            let run = OutputRun::begin(std::slice::from_ref(&path), Some(217..=218))?;
            drop(run);
            for frame in [217, 218] {
                for name in names(frame) { assert!(!dir.join(name).exists()); }
            }
            for frame in [216, 219, 1_000_000] {
                for name in names(frame) { assert!(dir.join(name).exists(), "preserve {frame}"); }
            }
            assert_eq!(fs::read(dir.join(&names(216)[0]))?, b"first success");
            assert!(dir.join("notes.png").exists());
            for suffix in ["meta.json", "camera.json", "timings.json", "meta.json.pending"] {
                assert!(!sidecar(&path, suffix).exists());
            }
            // Retrying can complete, and publishes only this invocation's record.
            let run = OutputRun::begin(std::slice::from_ref(&path), Some(217..=218))?;
            for frame in [217, 218] {
                for name in names(frame) { fs::write(dir.join(name), "retry success")?; }
            }
            run.complete(&[(sidecar(&path, "meta.json"), b"second metadata".to_vec())])?;
            drop(run);
            assert_eq!(fs::read(sidecar(&path, "meta.json"))?, b"second metadata");
            for name in names(216) { assert_eq!(fs::read(dir.join(name))?, b"first success"); }
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn overwrite_cleans_only_owned_outputs_and_locks_until_finished() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-run-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let cases = [
            (
                root.join("frames"),
                vec!["000000.png", "9999999.depth.png", "000002.aov.old.png"],
                vec!["notes.png", "000003.unknown.png"],
            ),
            (
                root.join("still.png"),
                vec!["still.png", "still.depth.png", "still.aov.old.png"],
                vec!["other.png"],
            ),
            (
                root.join("clip-%06d.exr"),
                vec!["clip-000000.exr", "clip-1000000.exr"],
                vec!["other-000000.exr"],
            ),
            (
                root.join("repeat-%06d2-%06d.exr"),
                vec!["repeat-0000002-000000.exr"],
                vec!["repeat-0000002-000001.exr"],
            ),
            (root.join("video.mp4"), vec!["video.mp4"], vec!["other.mp4"]),
        ];
        for (path, owned, unrelated) in cases {
            let directory = if path.extension().is_none() {
                &path
            } else {
                &root
            };
            fs::create_dir_all(directory)?;
            for name in owned.iter().chain(&unrelated) {
                fs::write(directory.join(name), "old")?;
            }
            for suffix in ["meta.json", "camera.json", "timings.json"] {
                fs::write(sidecar(&path, suffix), "old")?;
            }
            let run = OutputRun::begin(std::slice::from_ref(&path), None)?;
            let conflict = OutputRun::begin(std::slice::from_ref(&path), None)
                .err()
                .expect("locked output");
            assert!(conflict.to_string().contains("output already in use"));
            for suffix in ["meta.json", "camera.json", "timings.json"] {
                assert!(!sidecar(&path, suffix).exists());
            }
            for name in owned {
                assert!(!directory.join(name).exists(), "{name}");
            }
            for name in unrelated {
                assert!(directory.join(name).exists(), "{name}");
            }
            // Abandoning a run, including abrupt termination, cannot expose old success.
            drop(run);
            assert!(!sidecar(&path, "meta.json").exists());
            let run = OutputRun::begin(std::slice::from_ref(&path), None)?;
            run.complete(&[(sidecar(&path, "meta.json"), b"{}".to_vec())])?;
            assert_eq!(fs::read(sidecar(&path, "meta.json"))?, b"{}");
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn overlapping_namespaces_are_rejected_before_cleanup() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-overlap-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        for paths in [
            vec![root.clone(), root.join("000000.png")],
            vec![root.join("still.png"), root.join("still.depth.png")],
            vec![root.join("Still.png"), root.join("still.depth.png")],
            vec![root.join("still.png"), root.join("still.aov.mask.png")],
            vec![root.join("clip-%06d.exr"), root.join("clip-%06d.exr")],
        ] {
            let sentinel = root.join("000000.png"); fs::write(&sentinel, "live")?;
            assert!(format!("{:#}", OutputRun::begin(&paths, None).err().expect("overlap")).contains("overlapping"));
            assert_eq!(fs::read(&sentinel)?, b"live");
        }
        let nested = root.join("container.png"); fs::create_dir_all(&nested)?;
        fs::write(nested.join("000000.png"), "live")?;
        assert!(OutputRun::begin(&[nested.clone(), PathBuf::from(format!("{}/", nested.display()))], None).is_err());
        assert_eq!(fs::read(nested.join("000000.png"))?, b"live");
        let distinct = OutputRun::begin(&[root.join("a.png"),root.join("b.png"),root.join("video.mp4")], None)?;
        drop(distinct);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn overlapping_process_cannot_delete_live_frames() -> Result<()> {
        const CHILD: &str = "VORK_OUTPUT_OVERLAP_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            assert!(OutputRun::begin(&[PathBuf::from(root).join("000000.png")], None).is_err());
            return Ok(());
        }
        let root = std::env::temp_dir().join(format!("vork-output-process-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let run = OutputRun::begin(std::slice::from_ref(&root), None)?;
        fs::write(root.join("000000.png"), "live")?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "output_run::tests::overlapping_process_cannot_delete_live_frames"])
            .env(CHILD, &root).status()?;
        assert!(status.success());
        assert_eq!(fs::read(root.join("000000.png"))?, b"live");
        drop(run); fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn processes_can_write_distinct_stills_in_one_directory() -> Result<()> {
        use crate::png_output::{CanvasPixels, FrameOutputWriter};
        use std::sync::Arc;

        fn write_still(path: &Path, red: u8) -> Result<()> {
            let writer = FrameOutputWriter::canvas(path.to_owned(), 1, 1, 1, 0, Default::default());
            let credit = Arc::new(crate::ring::Credit::default());
            let pixels = CanvasPixels::new(vec![red, 0, 0, 255], wgpu::TextureFormat::Rgba8Unorm);
            writer.push_canvas(0, Arc::new(pixels), Arc::new(credit.acquire()))?;
            writer.finish()
        }

        const CHILD: &str = "VORK_OUTPUT_STILLS_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            let first = root.join("key_1.png");
            for path in [&first, &root.join("key_1.depth.png")] {
                let error = OutputRun::begin(std::slice::from_ref(path), None)
                    .err()
                    .expect("overlapping still");
                assert!(error.to_string().contains("output already in use"));
            }
            let second = root.join("key_2.png");
            let run = OutputRun::begin(std::slice::from_ref(&second), None)?;
            write_still(&second, 128)?;
            run.complete(&[(sidecar(&second, "meta.json"), b"{}".to_vec())])?;
            return Ok(());
        }

        let root = tempfile::tempdir()?;
        let first = root.path().join("key_1.png");
        let run = OutputRun::begin(std::slice::from_ref(&first), None)?;
        write_still(&first, 255)?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "output_run::tests::processes_can_write_distinct_stills_in_one_directory",
            ])
            .env(CHILD, root.path())
            .status()?;
        assert!(status.success());
        assert_eq!(image::open(&first)?.into_rgba8().get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(image::open(root.path().join("key_2.png"))?.into_rgba8().get_pixel(0, 0).0, [128, 0, 0, 255]);
        assert!(!sidecar(&first, "meta.json").exists());
        assert!(sidecar(&root.path().join("key_2.png"), "meta.json").exists());

        // The first render failed before completion. It still released its claim.
        drop(run);
        let names = fs::read_dir(root.path())?.collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(
            names.len(),
            3,
            "only the pictures and the second manifest remain"
        );
        let run = OutputRun::begin(&[first], None)?;
        drop(run);
        Ok(())
    }

    #[test]
    fn admission_preserves_unrelated_files_with_claim_names() -> Result<()> {
        let root = tempfile::tempdir()?;
        let files: &[(&str, &[u8])] = &[
            (".vork-output-notes.claim", b""),
            (".vork-output-data.claim", b"[[{\"Byte\":42}]]"),
            (
                ".vork-output-invalid.claim",
                b"vork output claim v1 .vork-output-invalid.claim\ninvalid",
            ),
            #[cfg(unix)]
            (".vork-output-admission.tmp", b"notes"),
        ];
        for (name, contents) in files {
            fs::write(root.path().join(name), contents)?;
        }
        let path = root.path().join("still.png");
        let run = OutputRun::begin(std::slice::from_ref(&path), None)?;
        let error = OutputRun::begin(&[path], None).err().expect("live claim");
        assert!(error.to_string().contains("output already in use"));
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), files.len());
        for (name, contents) in files {
            assert_eq!(fs::read(root.path().join(name))?, *contents);
        }
        Ok(())
    }

    #[test]
    fn admission_reaps_claim_from_killed_process() -> Result<()> {
        use std::{
            io::Read,
            process::{Command, Stdio},
            thread,
            time::{Duration, Instant},
        };

        const CHILD: &str = "VORK_OUTPUT_KILLED_CHILD";
        const READY: &str = "claim-ready";
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            let _run = OutputRun::begin(&[root.join("still.png")], None)?;
            fs::File::create(root.join(READY))?;
            std::io::stdin().read(&mut [0])?;
            return Ok(());
        }

        let root = tempfile::tempdir()?;
        let mut child = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "output_run::tests::admission_reaps_claim_from_killed_process",
            ])
            .env(CHILD, root.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()?;
        // Keep stdin open so the child holds its claim until it is killed.
        let marker = root.path().join(READY);
        let deadline = Instant::now() + Duration::from_secs(30);
        let ready = (|| -> std::io::Result<bool> {
            loop {
                if marker.try_exists()? {
                    return Ok(true);
                }
                if child.try_wait()?.is_some() || Instant::now() >= deadline {
                    return Ok(false);
                }
                thread::sleep(Duration::from_millis(10));
            }
        })();
        let killed = child.kill();
        let status = child.wait()?;
        assert!(ready?, "child did not acquire an output claim ({status})");
        killed?;
        assert!(!status.success());
        fs::remove_file(marker)?;

        let mut entries = fs::read_dir(root.path())?;
        let abandoned = entries.next().expect("abandoned claim")?.path();
        assert!(abandoned.extension().is_some_and(|ext| ext == "claim"));
        assert!(entries.next().is_none());
        let copied = root.path().join(".vork-output-copy.claim");
        fs::copy(&abandoned, &copied)?;

        let run = OutputRun::begin(&[root.path().join("still.png")], None)?;
        assert!(!abandoned.exists());
        assert!(copied.exists());
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn failed_wav_write_leaves_no_partial_file_or_claim() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("sound.wav");
        let run = OutputRun::begin(std::slice::from_ref(&path), None)?;
        write_wav(&path, &[[0.0, 0.0]])?;
        run.complete(&[(sidecar(&path, "meta.json"), b"{}".to_vec())])?;
        drop(run);

        let run = OutputRun::begin(std::slice::from_ref(&path), None)?;
        assert!(write_wav(&path, &[[f32::NAN, 0.0]]).is_err());
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), 0);
        Ok(())
    }

    #[test]
    fn disjoint_sequences_share_a_folder_until_a_frame_pattern_overlaps() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = |name| root.path().join(name);
        let front = OutputRun::begin(&[path("front.%06d.exr")], None)?;
        let back = OutputRun::begin(&[path("back.%06d.exr")], None)?;
        let error = OutputRun::begin(&[path("front.%06d0.exr")], None)
            .err()
            .expect("overlapping EXR patterns");
        assert!(error.to_string().contains("output already in use"));
        let png = OutputRun::begin(&[root.path().to_owned()], None)?;
        drop((front, back, png));
        assert_eq!(fs::read_dir(root.path())?.count(), 0);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn native_still_filenames_are_cleaned_when_color_is_deselected() -> Result<()> {
        use std::os::unix::ffi::OsStringExt;
        let root = std::env::temp_dir().join(format!("vork-output-native-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let path = root.join(std::ffi::OsString::from_vec(b"still-\xff.png".to_vec()));
        fs::write(&path, "previous color")?;
        let run = OutputRun::begin(std::slice::from_ref(&path), None)?;
        assert!(
            !path.exists(),
            "deselected color must not survive a new run"
        );
        drop(run);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn failed_invalidation_never_modifies_frames() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("vork-output-invalidate-{}", std::process::id()));
        fs::create_dir_all(root.join("meta.json"))?;
        fs::write(root.join("000000.png"), "previous")?;
        let error = OutputRun::begin(std::slice::from_ref(&root), None)
            .err()
            .expect("directory cannot be removed as a manifest");
        assert!(format!("{error:#}").contains("meta.json"));
        assert_eq!(fs::read(root.join("000000.png"))?, b"previous");
        assert_eq!(fs::read_dir(&root)?.count(), 2);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn failed_publication_invalidates_all_destinations() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-output-publish-{}", std::process::id()));
        let paths = [root.join("a"), root.join("b")];
        for path in &paths {
            fs::create_dir_all(path)?;
        }
        let run = OutputRun::begin(&paths, None)?;
        let metadata: Vec<_> = paths
            .iter()
            .map(|p| (sidecar(p, "meta.json"), b"{}".to_vec()))
            .collect();
        // Fail the second rename after the first has succeeded.
        fs::create_dir(&metadata[1].0)?;
        assert!(run.complete(&metadata).is_err());
        assert!(!metadata[0].0.exists());
        assert!(metadata[1].0.is_dir());
        drop(run);
        assert_eq!(fs::read_dir(&paths[0])?.count(), 0);
        assert_eq!(fs::read_dir(&paths[1])?.count(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
