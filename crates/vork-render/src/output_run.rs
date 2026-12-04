//! Destination ownership and the incomplete -> complete output transition.
use anyhow::{Context, Result};
use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    fs,
    io::Write,
    ops::RangeInclusive,
    path::{Path, PathBuf},
};
use vork_limits::{EXR_FRAME_FIELD, OUTPUT_FRAME_DIGITS};

/// Completion, camera and timing sidecars, and the completion record's staging name.
const SIDECARS: [&str; 4] = ["meta.json", "meta.json.pending", "camera.json", "timings.json"];

fn frame_directory(path: &Path) -> bool {
    super::shot::directory_marked(path) || path.extension().is_none()
}

/// A destination of numbered frames: a frame directory or an EXR sequence.
fn sequence(path: &Path) -> bool {
    frame_directory(path) || path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr"))
}

fn selection_name(frames: &RangeInclusive<u32>) -> String {
    format!("{:0OUTPUT_FRAME_DIGITS$}-{:0OUTPUT_FRAME_DIGITS$}", frames.start(), frames.end())
}

/// A destination's sidecar. `chunk` is the run's frame range, None for a whole clip or a still.
/// A range of a sequence (a chunk) owns only its frames, so its sidecars name them in the
/// place of the frame number: `000100-000149.meta.json` in a directory,
/// `shot_000100-000149.exr.meta.json` for `shot_%06d.exr`. Single-file destinations keep one
/// name whatever the range.
pub(crate) fn sidecar(path: &Path, suffix: &str, chunk: Option<&RangeInclusive<u32>>) -> PathBuf {
    match chunk.filter(|_| sequence(path)) {
        None if frame_directory(path) => path.join(suffix),
        None => super::shot::sidecar(path, suffix),
        Some(frames) if frame_directory(path) => path.join(format!("{}.{suffix}", selection_name(frames))),
        Some(frames) => {
            let mut name = exr_name(path.file_name().unwrap(), &selection_name(frames));
            name.push(".");
            name.push(suffix);
            path.with_file_name(name)
        }
    }
}

/// The chunk whose sidecar `name` is, when it is one of this sequence's chunk sidecars.
fn selection_of(path: &Path, name: &OsStr) -> Option<RangeInclusive<u32>> {
    let bytes = name.as_encoded_bytes();
    let prefix = if frame_directory(path) {
        &[][..]
    } else {
        let pattern = path.file_name()?.as_encoded_bytes();
        &pattern[..field_index(pattern)?]
    };
    let digits = |bytes: &[u8]| bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    let rest = bytes.strip_prefix(prefix)?;
    let first_digits = digits(rest);
    let first = std::str::from_utf8(&rest[..first_digits]).ok()?.parse::<u32>().ok().filter(|_| first_digits >= OUTPUT_FRAME_DIGITS)?;
    let rest = rest[first_digits..].strip_prefix(b"-")?;
    // A literal after the field may begin with digits, so try each length of the last number.
    // Only a name this destination would generate, byte for byte, is its record.
    (OUTPUT_FRAME_DIGITS..=digits(rest)).find_map(|n| {
        let frames = first..=std::str::from_utf8(&rest[..n]).ok()?.parse::<u32>().ok()?;
        SIDECARS
            .iter()
            .any(|suffix| sidecar(path, suffix, Some(&frames)).file_name() == Some(name))
            .then_some(frames)
    })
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

fn field_index(bytes: &[u8]) -> Option<usize> {
    bytes.windows(EXR_FRAME_FIELD.len()).position(|part| part == EXR_FRAME_FIELD.as_bytes())
}

pub(super) fn split_field(name: &OsStr) -> Option<(&OsStr, &OsStr)> {
    let bytes = name.as_encoded_bytes();
    let i = field_index(bytes)?;
    // SAFETY: both cuts are at the edges of an ASCII substring of this OsStr.
    Some(unsafe {
        (OsStr::from_encoded_bytes_unchecked(&bytes[..i]),
         OsStr::from_encoded_bytes_unchecked(&bytes[i + EXR_FRAME_FIELD.len()..]))
    })
}

fn exr_name(mut pattern: &OsStr, digits: &str) -> OsString {
    let mut result = OsString::new();
    while let Some((head, tail)) = split_field(pattern) {
        result.push(head);
        result.push(digits);
        pattern = tail;
    }
    result.push(pattern);
    result
}

pub(crate) fn exr_frame_path(path: &Path, frame: usize) -> PathBuf {
    path.with_file_name(exr_name(path.file_name().unwrap(), &format!("{frame:0OUTPUT_FRAME_DIGITS$}")))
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
        let pattern = path.file_name().unwrap();
        let Some((prefix, _)) = split_field(pattern) else { return false };
        let Some(rest) = name.as_encoded_bytes().strip_prefix(prefix.as_encoded_bytes()) else { return false };
        let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
        (OUTPUT_FRAME_DIGITS..=digits).any(|n| {
            let number = std::str::from_utf8(&rest[..n]).expect("ASCII digits");
            exr_name(pattern, number) == name
                && frames.is_none_or(|frames| number.parse::<u32>().is_ok_and(|n| frames.contains(&n)))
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
#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
/// A reserved filename language, as a run's claim records it.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Name {
    tokens: Vec<Token>,
    /// The frame numbers a numbered pattern is limited to (inclusive); None is every frame.
    frames: Option<(u32, u32)>,
    /// A name the run clears and never writes. Clearing is idempotent, so shared names
    /// conflict only with a run that writes them.
    shared: bool,
}
impl Name {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, frames: None, shared: false }
    }
}
fn overlaps(a: &Name, b: &Name) -> bool {
    if a.shared && b.shared {
        return false;
    }
    match (a.frames, b.frames) {
        // Under one pattern a filename has one frame number: the literals are fixed, every
        // field holds the same number, so equal names have equal lengths, field positions
        // and digits. Directory channel and AOV names follow the number after a dot.
        (Some(x), Some(y)) if a.tokens == b.tokens => x.0 <= y.1 && y.0 <= x.1,
        _ => intersects(&a.tokens, &b.tokens),
    }
}
fn conflicts(a_dir: &Path, a: &[Name], b_dir: &Path, b: &[Name]) -> bool {
    if a_dir == b_dir {
        return a.iter().any(|a| b.iter().any(|b| overlaps(a, b)));
    }
    // A generated file cannot also be a containing directory of another output.
    let contains = |parent: &Path, names: &[Name], child: &Path| {
        child
            .strip_prefix(parent)
            .ok()
            .and_then(|rest| rest.components().next())
            .is_some_and(|part| {
                names.iter().any(|name| {
                    intersects(&name.tokens, &literal(part.as_os_str().as_encoded_bytes()))
                })
            })
    };
    contains(a_dir, a, b_dir) || contains(b_dir, b, a_dir)
}
fn directory(path: &Path) -> &Path {
    if frame_directory(path) {
        path
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }
}
/// Every filename a run of `path` may write or clear. `frames` is the frames it writes (None:
/// the whole clip); `chunk` is set when they are a range whose sidecars carry it.
fn namespace(path: &Path, frames: Option<&RangeInclusive<u32>>, chunk: Option<&RangeInclusive<u32>>) -> Vec<Name> {
    let is_directory = frame_directory(path);
    let selection = frames.filter(|_| sequence(path));
    let chunk = chunk.filter(|_| sequence(path));
    let sidecars = |chunk| {
        SIDECARS.iter().map(move |suffix| {
            Name::new(literal(sidecar(path, suffix, chunk).file_name().unwrap().as_encoded_bytes()))
        })
    };
    let mut names: Vec<Name> = sidecars(chunk).collect();
    if chunk.is_some() {
        // A chunk clears the whole clip's records: they describe frames it replaces.
        names.extend(sidecars(None).map(|name| Name { shared: true, ..name }));
    } else if selection.is_none() && sequence(path) {
        // A whole clip clears every chunk's records. A still's frame meets only chunks
        // that also claim that frame, so it needs no further name.
        let field = format!("{EXR_FRAME_FIELD}-{EXR_FRAME_FIELD}");
        let stem = if is_directory {
            OsString::from(field)
        } else {
            exr_name(path.file_name().unwrap(), &field)
        };
        names.extend(SIDECARS.iter().map(|suffix| { let mut name = stem.clone(); name.push("."); name.push(suffix); Name::new(pattern(name.as_encoded_bytes())) }));
    }
    let mut files = Vec::new();
    if is_directory
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        let stem = if is_directory {
            let mut color = pattern(EXR_FRAME_FIELD.as_bytes());
            color.extend(literal(b".png"));
            files.push(color);
            pattern(EXR_FRAME_FIELD.as_bytes())
        } else {
            files.push(literal(path.file_name().unwrap().as_encoded_bytes()));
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
            files.push(name);
        }
        let mut aov = stem;
        aov.extend(literal(b".aov."));
        // At least one AOV character, then zero or more.
        aov.push(Token::Aov);
        aov.push(Token::AovTail);
        aov.extend(literal(b".png"));
        files.push(aov);
    } else if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
    {
        files.push(pattern(path.file_name().unwrap().as_encoded_bytes()));
    } else {
        files.push(literal(path.file_name().unwrap().as_encoded_bytes()));
    }
    let range = selection.map(|frames| (*frames.start(), *frames.end()));
    names.extend(files.into_iter().map(|tokens| Name { frames: range, ..Name::new(tokens) }));
    names
}

// Private ownership records live beside the public sidecars. Hash the physical
// basename for a bounded-length lookup key; compare the destination itself
// byte-for-byte, including the position of every EXR field.
struct RecordGroup {
    files: [PathBuf; 4],
    marker: PathBuf,
    identity: Vec<u8>,
}

impl RecordGroup {
    fn new(path: &Path, chunk: Option<&RangeInclusive<u32>>) -> Self {
        let files = SIDECARS.map(|suffix| sidecar(path, suffix, chunk));
        let basename = files[0].file_name().unwrap().as_encoded_bytes();
        use sha2::{Digest, Sha256};
        let key = format!("{:x}", Sha256::digest(basename));
        let marker = directory(path).join(format!(".vork-record-{key}"));
        let mut identity = b"vork output record 1\0".to_vec();
        if !frame_directory(path) {
            identity.extend(path.file_name().unwrap().as_encoded_bytes());
        }
        identity.push(0);
        if let Some(range) = chunk {
            identity.extend(range.start().to_le_bytes());
            identity.extend(range.end().to_le_bytes());
        }
        Self { files, marker, identity }
    }

    // Identify the destination from its public records after a visible-only copy.
    fn copied_directory(&self, range: Option<&RangeInclusive<u32>>) -> bool {
        #[derive(serde::Deserialize)]
        struct Receipt { output: Vec<PathBuf> }

        #[derive(serde::Deserialize)]
        struct Completion { output_png_depth: Option<u8> }

        fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
            if !path.is_file() { return None; }
            let file = fs::File::open(path).ok()?;
            serde_json::from_reader(std::io::BufReader::new(file)).ok()
        }
        let Some(meta) = read::<Completion>(&self.files[0]) else { return false; };
        // A PNG still has a named sidecar. Only a PNG directory can have both
        // this basename and a PNG depth, even when a sibling EXR was rendered.
        if matches!(meta.output_png_depth, Some(8 | 16)) { return true; }
        // Control-only directories have no PNG depth. Match the original
        // destinations by sidecar basename so moving the directory still works.
        let Some(receipt) = read::<Receipt>(&self.files[3]) else { return false; };
        let mut directory = false;
        for path in receipt.output {
            if sidecar(&path, "meta.json", range).file_name() == self.files[0].file_name() {
                if !frame_directory(&path) { return false; }
                directory = true;
            }
        }
        directory
    }

    fn register(&self) -> Result<()> {
        write_atomic(&self.marker, &self.identity)
    }

    fn owner(&self) -> Result<Option<Vec<u8>>> {
        match fs::read(&self.marker) {
            Ok(owner) => Ok(Some(owner)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
}

fn cleared(path: &Path, frames: Option<&RangeInclusive<u32>>, chunk: Option<&RangeInclusive<u32>>) -> Result<HashSet<PathBuf>> {
    if !sequence(path) {
        return Ok(SIDECARS.map(|suffix| sidecar(path, suffix, None)).into());
    }
    let mut groups = HashSet::from([None, chunk.map(|r| (*r.start(), *r.end()))]);
    for entry in fs::read_dir(directory(path))? {
        if let Some(other) = selection_of(path, &entry?.file_name())
            && frames.is_none_or(|own| own.start() <= other.end() && other.start() <= own.end())
        {
            groups.insert(Some((*other.start(), *other.end())));
        }
    }
    let mut paths = HashSet::new();
    for bounds in groups {
        let range = bounds.map(|(first, last)| first..=last);
        let group = RecordGroup::new(path, range.as_ref());
        if let Some(owner) = group.owner()? {
            if owner == group.identity {
                paths.extend(group.files);
                paths.insert(group.marker);
            } else if range.as_ref() == chunk {
                // The filename claim excludes a live writer of these exact
                // paths. A killed writer may have left only its reservation.
                if owner.starts_with(b"vork output record 1\0") && group.files.iter().all(|file| matches!(file.try_exists(), Ok(false))) {
                    paths.insert(group.marker);
                    continue;
                }
                anyhow::bail!("overlapping output namespaces: {}", group.files[0].display());
            }
        } else if frame_directory(path) && group.copied_directory(range.as_ref()) {
            // Keep ownership recoverable if withdrawal stops between unlinks.
            group.register()?;
            paths.extend(group.files);
            paths.insert(group.marker);
        } else {
            // Older records do not carry an identity. If one exists, no
            // spelling test can establish which sequence produced it.
            for file in group.files {
                if file.try_exists()? {
                    anyhow::bail!("overlapping output namespaces: {}", file.display());
                }
            }
        }
    }
    Ok(paths)
}

mod claim;
use claim::Claim;

pub(crate) struct OutputRun {
    _claims: Vec<Claim>,
    manifests: Vec<PathBuf>,
    groups: Vec<RecordGroup>,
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
    /// Completion, camera and timing sidecars always belong to this run alone. `chunk`
    /// marks `frames` as a range (not a still): a chunk of a sequence names its own
    /// sidecars (`sidecar`), so disjoint chunks run at once.
    pub(crate) fn begin(paths: &[PathBuf], frames: Option<RangeInclusive<u32>>, chunk: bool) -> Result<Self> {
        let chunk = frames.as_ref().filter(|_| chunk);
        let directories: Vec<_> = paths
            .iter()
            .map(|path| fs::canonicalize(directory(path)))
            .collect::<std::io::Result<_>>()?;
        let namespaces: Vec<_> = paths.iter().map(|path| namespace(path, frames.as_ref(), chunk)).collect();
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
            .map(|path| sidecar(path, "meta.json", chunk))
            .collect();
        // Serialize ownership checks, withdrawals and registration. Two
        // disjoint chunks can both withdraw the same older, wider interval.
        let ordered: std::collections::BTreeSet<_> = directories.iter().collect();
        let gates = ordered.into_iter().map(|dir| claim::Gate::open(dir)).collect::<std::io::Result<Vec<_>>>()?;
        let groups: Vec<_> = paths.iter().filter(|p| sequence(p)).map(|p| RecordGroup::new(p, chunk)).collect();
        let sidecars = paths
            .iter()
            .map(|path| cleared(path, frames.as_ref(), chunk))
            .collect::<Result<Vec<_>>>()?;
        // Invalidate every completion record before deleting any data.
        // Keep the identity through the last unlink so an interrupted
        // withdrawal can still recognize and clear its remaining sidecars.
        let (markers, files): (Vec<_>, Vec<_>) = sidecars.iter().flatten().partition(|path| {
            path.extension().is_none()
        });
        let (records, others): (Vec<_>, Vec<_>) = files.into_iter()
            .partition(|path| path.file_name().is_some_and(|name| name.as_encoded_bytes().ends_with(b"meta.json")));
        for path in records.into_iter().chain(others).chain(markers) {
            remove(path)?;
        }
        for group in &groups {
            group.register()?;
        }
        drop(gates);
        let run = Self { _claims: claims, manifests, groups };
        for path in paths {
            for entry in fs::read_dir(directory(path))? {
                let entry = entry?;
                if owns(path, &entry.file_name(), frames.as_ref()) {
                    remove(&entry.path())?;
                }
            }
        }
        Ok(run)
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

impl Drop for OutputRun {
    fn drop(&mut self) {
        for group in &self.groups {
            if let Ok(_gate) = claim::Gate::open(group.marker.parent().unwrap())
                && group.files.iter().all(|file| !file.is_file())
                && group.owner().ok().flatten().as_ref() == Some(&group.identity)
            {
                let _ = remove(&group.marker);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_patterns_keep_their_own_records() -> Result<()> {
        for live in [false, true] {
            let root = tempfile::tempdir()?;
            let whole = root.path().join("shot_000000-000009_%06d.exr");
            let run = OutputRun::begin(&[whole], None, false)?;
            let meta = root.path().join("shot_000000-000009.exr.meta.json");
            let timing = root.path().join("shot_000000-000009.exr.timings.json");
            fs::write(&timing, b"whole timing")?;
            run.complete(&[(meta.clone(), b"whole success".to_vec())])?;
            let _writer = live.then_some(run);
            let chunk = root.path().join("shot_%06d.exr");
            let _chunk = OutputRun::begin(&[chunk], Some(2..=3), true)?;
            assert_eq!(fs::read(meta)?, b"whole success");
            assert_eq!(fs::read(timing)?, b"whole timing");
        }
        Ok(())
    }

    #[test]
    fn published_claims_reserve_names_for_previous_readers() -> Result<()> {
        use std::io::{BufRead, BufReader};
        let root = tempfile::tempdir()?;
        let whole = root.path().join("shot_000000-000009_%06d.exr");
        let _run = OutputRun::begin(&[whole], None, false)?;
        let chunk_manifest = literal(b"shot_000002-000003.exr.meta.json");
        let whole_frame = literal(b"shot_000000-000009_000001.exr");
        let mut versions = HashSet::new();
        for entry in fs::read_dir(root.path())? {
            let entry = entry?;
            if entry.path().extension() != Some(OsStr::new("claim")) { continue; }
            let mut reader = BufReader::new(fs::File::open(entry.path())?);
            let mut header = String::new();
            reader.read_line(&mut header)?;
            // Decode the original wire formats without the current claim reader.
            if header.starts_with("vork output claim v1 ") {
                let names: Vec<Vec<Token>> = serde_json::from_reader(reader)?;
                assert!(names.iter().any(|tokens| intersects(tokens, &whole_frame)));
                versions.insert(1);
            } else if header.starts_with("vork output claim v2 ") {
                let names: Vec<Name> = serde_json::from_reader(reader)?;
                assert!(names.iter().any(|name| !name.shared && intersects(&name.tokens, &chunk_manifest)));
                versions.insert(2);
            }
        }
        assert_eq!(versions, HashSet::from([1, 2]));
        Ok(())
    }

    #[cfg(unix)]
    fn native_output_stem(dir: &Path) -> std::io::Result<PathBuf> {
        use std::os::unix::ffi::OsStrExt;

        // Some Unix volumes reject non-UTF-8 names. Probe the test's own directory.
        let raw = dir.join(OsStr::from_bytes(b"shot-\xff"));
        match fs::File::create_new(&raw) {
            Ok(_) => {
                fs::remove_file(&raw)?;
                Ok(raw)
            }
            Err(error) if error.raw_os_error() == Some(libc::EILSEQ) => Ok(dir.join("shot-λ")),
            Err(error) => Err(error),
        }
    }

    #[cfg(unix)]
    #[test]
    fn overlapping_native_exr_range_withdraws_the_completed_record() -> Result<()> {
        let root = tempfile::tempdir()?;
        let stem = native_output_stem(root.path())?;
        let path = stem.with_extension("%06d.exr");
        let paths = std::slice::from_ref(&path);
        let run = OutputRun::begin(paths, Some(0..=9), true)?;
        let manifest = sidecar(&path, "meta.json", Some(&(0..=9)));
        assert_eq!(manifest, stem.with_extension("000000-000009.exr.meta.json"));
        run.complete(&[(manifest.clone(), b"old success".to_vec())])?;
        drop(run);
        assert_eq!(fs::read(&manifest)?, b"old success");
        let _rewrite = OutputRun::begin(paths, Some(2..=3), true)?;
        assert!(!manifest.try_exists()?);
        Ok(())
    }

    #[test]
    fn admission_honors_a_locked_v1_record() -> Result<()> {
        let root = tempfile::tempdir()?;
        let name = ".vork-output-legacy.claim";
        let file = fs::File::create(root.path().join(name))?;
        writeln!(&file, "vork output claim v1 {name}")?;
        let tokens: Vec<_> = b"clip.wav".iter().map(|byte| serde_json::json!({"Byte":byte})).collect();
        serde_json::to_writer(&file, &[tokens])?;
        file.lock_shared()?;
        let path = root.path().join("clip.wav");
        assert!(OutputRun::begin(std::slice::from_ref(&path), None, false).is_err());
        file.unlock()?;
        drop(file);
        let _run = OutputRun::begin(&[path], None, false)?;
        Ok(())
    }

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
            let first = 216..=216;
            let second = 217..=218;
            // First invocation saves frame 216 and publishes its own completion record.
            let run = OutputRun::begin(std::slice::from_ref(&path), Some(first.clone()), true)?;
            for name in names(216) { fs::write(dir.join(name), "first success")?; }
            run.complete(&[(sidecar(&path, "meta.json", Some(&first)), b"first metadata".to_vec())])?;
            drop(run);
            for frame in [217, 218, 219, 1_000_000] {
                for name in names(frame) { fs::write(dir.join(name), "old")?; }
            }
            fs::write(dir.join("notes.png"), "unrelated")?;
            // Records of the whole clip and of an overlapping earlier selection describe frames
            // the next selection replaces; a disjoint selection's record does not.
            let overlapping = 218..=219;
            let disjoint = 300..=301;
            for frames in [None, Some(&overlapping), Some(&disjoint), Some(&second)] {
                RecordGroup::new(&path, frames).register()?;
                for suffix in SIDECARS {
                    fs::write(sidecar(&path, suffix, frames), "old")?;
                }
            }
            // A second invocation fails before saving anything. Only its inclusive
            // interval and the records describing those frames may have been invalidated.
            let run = OutputRun::begin(std::slice::from_ref(&path), Some(second.clone()), true)?;
            drop(run);
            for frame in [217, 218] {
                for name in names(frame) { assert!(!dir.join(name).exists()); }
            }
            for frame in [216, 219, 1_000_000] {
                for name in names(frame) { assert!(dir.join(name).exists(), "preserve {frame}"); }
            }
            assert_eq!(fs::read(dir.join(&names(216)[0]))?, b"first success");
            assert!(dir.join("notes.png").exists());
            for suffix in SIDECARS {
                for frames in [None, Some(&overlapping), Some(&second)] {
                    assert!(!sidecar(&path, suffix, frames).exists(), "{suffix} {frames:?}");
                }
                assert!(sidecar(&path, suffix, Some(&disjoint)).exists());
            }
            assert_eq!(fs::read(sidecar(&path, "meta.json", Some(&first)))?, b"first metadata");
            // Retrying can complete, and publishes only this invocation's record.
            let run = OutputRun::begin(std::slice::from_ref(&path), Some(second.clone()), true)?;
            for frame in [217, 218] {
                for name in names(frame) { fs::write(dir.join(name), "retry success")?; }
            }
            run.complete(&[(sidecar(&path, "meta.json", Some(&second)), b"second metadata".to_vec())])?;
            drop(run);
            assert_eq!(fs::read(sidecar(&path, "meta.json", Some(&second)))?, b"second metadata");
            assert_eq!(fs::read(sidecar(&path, "meta.json", Some(&first)))?, b"first metadata");
            for name in names(216) { assert_eq!(fs::read(dir.join(name))?, b"first success"); }
            // A whole clip replaces every frame, so it clears every selection's records.
            let run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
            drop(run);
            for frames in [Some(&first), Some(&second), Some(&disjoint)] {
                for suffix in SIDECARS {
                    assert!(!sidecar(&path, suffix, frames).exists(), "{suffix} {frames:?}");
                }
            }
            assert!(dir.join("notes.png").exists());
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn selections_of_a_sequence_name_their_sidecars() {
        let frames = 100..=149;
        for (path, whole, selection) in [
            ("out/s09", "out/s09/meta.json", "out/s09/000100-000149.meta.json"),
            ("out/s09.v2/", "out/s09.v2/meta.json", "out/s09.v2/000100-000149.meta.json"),
            ("out/shot_%06d.exr", "out/shot.exr.meta.json", "out/shot_000100-000149.exr.meta.json"),
            ("out/%06d.exr", "out/meta.json", "out/000100-000149.exr.meta.json"),
            ("out/a.mp4", "out/a.mp4.meta.json", "out/a.mp4.meta.json"),
            ("out/a.png", "out/a.png.meta.json", "out/a.png.meta.json"),
            ("out/a.wav", "out/a.wav.meta.json", "out/a.wav.meta.json"),
        ] {
            let path = Path::new(path);
            assert_eq!(sidecar(path, "meta.json", None), Path::new(whole));
            assert_eq!(sidecar(path, "meta.json", Some(&frames)), Path::new(selection));
            if sequence(path) {
                let name = Path::new(selection).file_name().unwrap();
                assert_eq!(selection_of(path, name), Some(frames.clone()));
                // A record is never mistaken for a frame of its own sequence.
                assert!(!owns(path, name, None));
            }
        }
        let repeat = Path::new("repeat-%06d2-%06d.exr");
        let name = sidecar(repeat, "camera.json", Some(&(7..=1_000_000)));
        assert_eq!(name, Path::new("repeat-000007-10000002-000007-1000000.exr.camera.json"));
        assert_eq!(selection_of(repeat, name.as_os_str()), Some(7..=1_000_000));
        assert_eq!(selection_of(Path::new("shot_%06d.exr"), OsStr::new("take_000001-000002.exr.meta.json")), None);
    }

    #[test]
    fn disjoint_selections_of_one_sequence_run_at_once() -> Result<()> {
        let root = tempfile::tempdir()?;
        for destination in ["frames", "shot_%06d.exr"] {
            let path = root.path().join(destination);
            let one = std::slice::from_ref(&path);
            fs::create_dir_all(directory(&path))?;
            let (front, back) = (0..=9, 10..=19);
            let a = OutputRun::begin(one, Some(front.clone()), true)?;
            let b = OutputRun::begin(one, Some(back.clone()), true)?;
            for (frames, case) in [(Some(5..=12), "overlapping"), (Some(19..=19), "one shared frame"), (None, "whole clip")] {
                let error = OutputRun::begin(one, frames.clone(), frames.is_some()).err().expect(case);
                assert!(error.to_string().contains("output already in use"), "{case}");
            }
            // A still writes the output's own record, which live chunks clear.
            let error = OutputRun::begin(one, Some(30..=30), false).err().expect("still beside chunks");
            assert!(error.to_string().contains("output already in use"));
            let c = OutputRun::begin(one, Some(20..=20), true)?;
            for (run, frames) in [(&a, &front), (&b, &back)] {
                run.complete(&[(sidecar(&path, "meta.json", Some(frames)), b"{}".to_vec())])?;
            }
            drop((a, b, c));
            for frames in [&front, &back] {
                assert!(sidecar(&path, "meta.json", Some(frames)).exists());
            }
            let whole = OutputRun::begin(one, None, false)?;
            let error = OutputRun::begin(one, Some(0..=0), true).err().expect("whole clip is live");
            assert!(error.to_string().contains("output already in use"));
            whole.complete(&[(sidecar(&path, "meta.json", None), b"{}".to_vec())])?;
            drop(whole);
            assert!(!sidecar(&path, "meta.json", Some(&front)).exists());
        }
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
            if sequence(&path) { RecordGroup::new(&path, None).register()?; }
            for suffix in ["meta.json", "camera.json", "timings.json"] {
                fs::write(sidecar(&path, suffix, None), "old")?;
            }
            let run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
            let conflict = OutputRun::begin(std::slice::from_ref(&path), None, false)
                .err()
                .expect("locked output");
            assert!(conflict.to_string().contains("output already in use"));
            for suffix in ["meta.json", "camera.json", "timings.json"] {
                assert!(!sidecar(&path, suffix, None).exists());
            }
            for name in owned {
                assert!(!directory.join(name).exists(), "{name}");
            }
            for name in unrelated {
                assert!(directory.join(name).exists(), "{name}");
            }
            // Abandoning a run, including abrupt termination, cannot expose old success.
            drop(run);
            assert!(!sidecar(&path, "meta.json", None).exists());
            let run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
            run.complete(&[(sidecar(&path, "meta.json", None), b"{}".to_vec())])?;
            assert_eq!(fs::read(sidecar(&path, "meta.json", None))?, b"{}");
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
            assert!(format!("{:#}", OutputRun::begin(&paths, None, false).err().expect("overlap")).contains("overlapping"));
            assert_eq!(fs::read(&sentinel)?, b"live");
        }
        let nested = root.join("container.png"); fs::create_dir_all(&nested)?;
        fs::write(nested.join("000000.png"), "live")?;
        assert!(OutputRun::begin(&[nested.clone(), PathBuf::from(format!("{}/", nested.display()))], None, false).is_err());
        assert_eq!(fs::read(nested.join("000000.png"))?, b"live");
        let distinct = OutputRun::begin(&[root.join("a.png"),root.join("b.png"),root.join("video.mp4")], None, false)?;
        drop(distinct);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn overlapping_process_cannot_delete_live_frames() -> Result<()> {
        const CHILD: &str = "VORK_OUTPUT_OVERLAP_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            assert!(OutputRun::begin(&[PathBuf::from(root).join("000000.png")], None, false).is_err());
            return Ok(());
        }
        let root = std::env::temp_dir().join(format!("vork-output-process-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let run = OutputRun::begin(std::slice::from_ref(&root), None, false)?;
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
                let error = OutputRun::begin(std::slice::from_ref(path), None, false)
                    .err()
                    .expect("overlapping still");
                assert!(error.to_string().contains("output already in use"));
            }
            let second = root.join("key_2.png");
            let run = OutputRun::begin(std::slice::from_ref(&second), None, false)?;
            write_still(&second, 128)?;
            run.complete(&[(sidecar(&second, "meta.json", None), b"{}".to_vec())])?;
            return Ok(());
        }

        let root = tempfile::tempdir()?;
        let first = root.path().join("key_1.png");
        let run = OutputRun::begin(std::slice::from_ref(&first), None, false)?;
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
        assert!(!sidecar(&first, "meta.json", None).exists());
        assert!(sidecar(&root.path().join("key_2.png"), "meta.json", None).exists());

        // The first render failed before completion. It still released its claim.
        drop(run);
        let names = fs::read_dir(root.path())?.collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(
            names.len(),
            3,
            "only the pictures and the second manifest remain"
        );
        let run = OutputRun::begin(&[first], None, false)?;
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
        let run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
        let error = OutputRun::begin(&[path], None, false).err().expect("live claim");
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
            let _run = OutputRun::begin(&[root.join("still.png")], None, false)?;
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
        let companion = entries.next().expect("legacy reservation")?.path();
        assert!(entries.next().is_none());
        let copied = root.path().join(".vork-output-copy.claim");
        fs::copy(&abandoned, &copied)?;

        let run = OutputRun::begin(&[root.path().join("still.png")], None, false)?;
        assert!(!abandoned.exists());
        assert!(!companion.exists());
        assert!(copied.exists());
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn failed_wav_write_leaves_no_partial_file_or_claim() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("sound.wav");
        let run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
        write_wav(&path, &[[0.0, 0.0]])?;
        run.complete(&[(sidecar(&path, "meta.json", None), b"{}".to_vec())])?;
        drop(run);

        let run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
        assert!(write_wav(&path, &[[f32::NAN, 0.0]]).is_err());
        drop(run);
        assert_eq!(fs::read_dir(root.path())?.count(), 0);
        Ok(())
    }

    #[test]
    fn disjoint_sequences_share_a_folder_until_a_frame_pattern_overlaps() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = |name| root.path().join(name);
        let front = OutputRun::begin(&[path("front.%06d.exr")], None, false)?;
        let back = OutputRun::begin(&[path("back.%06d.exr")], None, false)?;
        let error = OutputRun::begin(&[path("front.%06d0.exr")], None, false)
            .err()
            .expect("overlapping EXR patterns");
        assert!(error.to_string().contains("output already in use"));
        let png = OutputRun::begin(&[root.path().to_owned()], None, false)?;
        drop((front, back, png));
        assert_eq!(fs::read_dir(root.path())?.count(), 0);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn native_still_filenames_are_cleaned_when_color_is_deselected() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = native_output_stem(root.path())?.with_extension("png");
        fs::write(&path, "previous color")?;
        let _run = OutputRun::begin(std::slice::from_ref(&path), None, false)?;
        assert!(
            !path.try_exists()?,
            "deselected color must not survive a new run"
        );
        Ok(())
    }

    #[test]
    fn failed_invalidation_never_modifies_frames() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("vork-output-invalidate-{}", std::process::id()));
        fs::create_dir_all(root.join("meta.json"))?;
        fs::write(root.join("000000.png"), "previous")?;
        let error = OutputRun::begin(std::slice::from_ref(&root), None, false)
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
        let run = OutputRun::begin(&paths, None, false)?;
        let metadata: Vec<_> = paths
            .iter()
            .map(|p| (sidecar(p, "meta.json", None), b"{}".to_vec()))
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
