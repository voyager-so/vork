//! Optional native cache carried beside the executable. A seed is one checksummed
//! inventory; only the final blob rename makes its ledger visible to the loader.
use super::{Store, device_identity, entry_hasher, image_id, lock_store, read_pipeline};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{self, Read, Seek},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, Weak},
};

fn backend_key(device: &wgpu::Device) -> Option<Vec<u8>> {
    use wgpu::hal::Device as _;
    // SAFETY: only query the validation key of the live device, through its guard.
    #[cfg(any(target_os = "linux", windows))]
    if let Some(hal) = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() } {
        let driver = hal.pipeline_cache_validation_key()?;
        // Vulkan exposes a separate opaque compatibility UUID. Drivers can
        // silently ignore incompatible cache bytes even on pipeline creation success.
        // SAFETY: the physical device belongs to this live HAL device's instance.
        let properties = unsafe {
            hal.shared_instance()
                .raw_instance()
                .get_physical_device_properties(hal.raw_physical_device())
        };
        return Some([driver, properties.pipeline_cache_uuid].concat());
    }
    #[cfg(target_os = "macos")]
    if let Some(hal) = unsafe { device.as_hal::<wgpu::hal::api::Metal>() } {
        // Metal's adapter description omits the OS build. The archive key includes it.
        return hal.pipeline_cache_validation_key().map(Vec::from);
    }
    None
}

/// The renderer owns one writer per compiler generation. Background saves
/// borrow it while the renderer lives.
pub(crate) struct NativeWriter {
    blob: PathBuf,
    ledger: PathBuf,
    generation: Mutex<Generation>,
}

#[derive(Default)]
struct Generation {
    digest: Option<[u8; 32]>,
    keys: Vec<u8>,
}

#[derive(Clone, Copy)]
pub(crate) enum PipelineFamily {
    General,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    QueuedPath,
}

const BLOB_SUFFIX: &str = ".pipeline-v3.entry";

pub(super) fn advisory_entry(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".pipeline-v3.donor.entry"))
}

pub(super) fn rejection_entry(path: &Path, bytes: u64) -> bool {
    bytes == DONOR_REJECTION_BYTES && advisory_entry(path)
}

pub(super) fn ledger_path(blob: &Path) -> Option<PathBuf> {
    let key = blob.file_name()?.to_str()?.strip_suffix(BLOB_SUFFIX)?;
    Some(blob.with_file_name(format!("{key}.pipeline-keys-v3.entry")))
}

pub(super) fn write_blob(
    blob: &Path,
    ledger: &Path,
    payload: &[u8],
    keys: &[u8],
) -> io::Result<Option<[u8; 32]>> {
    let root = blob.parent().unwrap();
    let _guard = lock_store(root)?;
    let store = Store {
        root: root.to_owned(),
        identity: blake3::hash(b""),
        native: None,
    };
    if !store.make_room_for(
        payload.len() as u64 + keys.len() as u64 + 96,
        &[blob, ledger],
        &[],
    )? {
        return Ok(None);
    }
    // Between the renames readers reject the preceding ledger's digest.
    let digest = super::publish_locked(blob, &[payload])?;
    super::publish_locked(ledger, &[digest.as_bytes(), keys])?;
    Ok(Some(*digest.as_bytes()))
}

impl NativeWriter {
    fn new(blob: PathBuf, ledger: PathBuf) -> Arc<Self> {
        Arc::new(Self { blob, ledger, generation: Mutex::default() })
    }

    pub(crate) fn keys(&self) -> Vec<u8> {
        self.generation.lock().unwrap().keys.clone()
    }

    pub(crate) fn publish_blob(&self, payload: &[u8]) -> io::Result<bool> {
        let mut state = self.generation.lock().unwrap();
        let Some(digest) = write_blob(&self.blob, &self.ledger, payload, &state.keys)? else {
            return Ok(false);
        };
        state.digest = Some(digest);
        Ok(true)
    }

    pub(crate) fn publish_keys(&self, payload: &[u8]) -> io::Result<bool> {
        let mut state = self.generation.lock().unwrap();
        let root = self.blob.parent().unwrap();
        let _lock = lock_store(root)?;
        let store = Store {
            root: root.to_owned(),
            identity: blake3::hash(b""),
            native: None,
        };
        let Some(digest) = state.digest else {
            return Ok(false);
        };
        // Another compiler can publish between our two calls. Its blob
        // cannot acquire our keys. Eviction or a failed rename is a miss.
        let mut actual = [0; 32];
        if fs::File::open(&self.blob)
            .and_then(|mut file| file.read_exact(&mut actual))
            .is_err()
            || actual != digest
            || !store.make_room_for(
                payload.len() as u64 + 64,
                &[&self.ledger],
                &[&self.blob],
            )?
        {
            return Ok(false);
        }
        super::publish_locked(&self.ledger, &[&digest, payload])?;
        state.keys = payload.to_vec();
        Ok(true)
    }
}

type Pair = (super::MappedPayload, Vec<u8>);

fn covers(keys: &[u8], required: &[u8]) -> bool {
    if keys == required || required.is_empty() {
        return true;
    }
    let keys: HashSet<_> = keys.chunks_exact(32).collect();
    required.chunks_exact(32).all(|key| keys.contains(key))
}

fn read_pair(blob: &Path, ledger: &Path) -> Option<Pair> {
    let data = read_pipeline(blob)?;
    if data.is_empty() {
        return None;
    }
    // The driver bytes have their own filename-bound checksum. A missing or
    // stale ledger can withhold keys but cannot invalidate those bytes.
    let record = super::read_mapped(ledger);
    let keys = record
        .as_deref()
        .and_then(|record| record.split_at_checked(32))
        .filter(|(digest, keys)| *digest == &data.0[..32] && keys.len() % 32 == 0)
        .map_or_else(Vec::new, |(_, keys)| keys.to_vec());
    Some((data, keys))
}

/// A donor is offered directly from its immutable package mapping. Its native
/// pair becomes writable store state only after create_pipeline_cache succeeds.
pub(crate) enum PipelineInput {
    Local(Pair),
    Donor(Seed),
}

impl PipelineInput {
    fn encoded_blob(&self) -> &[u8] {
        match self {
            Self::Local((data, _)) => &data.0,
            Self::Donor(seed) => seed.entry(seed.members.len() - 1),
        }
    }

    fn keys(&self) -> &[u8] {
        match self {
            Self::Local((_, keys)) => keys,
            Self::Donor(seed) => &seed.entry(seed.members.len() - 2)[64..],
        }
    }

    fn digest(&self) -> [u8; 32] {
        self.encoded_blob()[..32].try_into().unwrap()
    }
}

impl std::ops::Deref for PipelineInput {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.encoded_blob()[32..]
    }
}

pub(crate) struct Seed {
    data: memmap2::Mmap,
    members: Vec<(String, std::ops::Range<usize>)>,
    // A rejected local generation must not veto its admitted replacement.
    rejected_local: Option<[u8; 32]>,
}

impl Seed {
    fn open(
        file: &fs::File,
        blob: &Path,
        ledger: &Path,
        rejected_local: Option<[u8; 32]>,
    ) -> Option<Self> {
        // SAFETY: packaged assets, like store entries, are immutable once published.
        let data = unsafe { memmap2::Mmap::map(file) }.ok()?;
        let members = seed_members(
            &data,
            blob.file_name()?.to_str()?,
            ledger.file_name()?.to_str()?,
        )?;
        Some(Self {
            data,
            members,
            rejected_local,
        })
    }

    fn entry(&self, index: usize) -> &[u8] {
        &self.data[self.members[index].1.clone()]
    }

    fn checksum(&self) -> [u8; 32] {
        self.data[..32].try_into().unwrap()
    }
}

impl Store {
    pub(crate) fn open_pipeline(
        &mut self,
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        family: PipelineFamily,
    ) -> Option<(PathBuf, Weak<NativeWriter>, Option<PipelineInput>)> {
        let driver = backend_key(device)?;
        let build = image_id::running(self)?;
        let (blob, ledger) = self.seed_paths(build, device_identity(adapter), &driver, family);
        let input = self.select_pipeline(&blob, &ledger, seed_directory, None);
        let writer = NativeWriter::new(blob.clone(), ledger);
        let opened = (blob, Arc::downgrade(&writer), input);
        self.native = Some(writer);
        Some(opened)
    }

    fn select_pipeline(
        &self,
        blob: &Path,
        ledger: &Path,
        directory: impl FnOnce() -> Option<PathBuf>,
        rejected: Option<[u8; 32]>,
    ) -> Option<PipelineInput> {
        let record_path = blob.with_extension("donor.entry");
        let record = DonorRecord::read(&record_path);
        let usable = |digest: &[u8]| {
            !record.is_some_and(|record| record.rejects(digest))
                && rejected.as_ref().map(|d| &d[..]) != Some(digest)
        };
        let local = read_pair(blob, ledger).filter(|(data, _)| usable(&data.0[..32]));
        let donor = directory().and_then(|dir| {
            let source = dir.join(blob.file_name()?).with_extension("vorkseed");
            let mut file = fs::File::open(&source).ok()?;
            // Immutable packages can have identical filesystem metadata. Compare
            // the package checksum before trusting an earlier advertisement.
            let mut checksum = [0; 32];
            file.read_exact(&mut checksum).ok()?;
            let previous = record.filter(|record| record.checksum == checksum);
            if previous.is_some_and(|record| record.key_bytes.is_none()) {
                return None;
            }
            let (key_bytes, digest) = advertised_generation(&mut file, ledger, blob)?;
            if !usable(&digest) {
                return None;
            }
            let local_covers = |required: &[u8]| {
                local.as_ref().is_some_and(|(_, keys)| covers(keys, required))
            };
            let can_publish_hint = || {
                !DonorRecord::read(&record_path).is_some_and(|record| record.key_bytes.is_none())
                    && self.reserve(DONOR_HINT_BYTES, &[&record_path], &[], false)
                        .unwrap_or(false)
            };
            // If local coverage is sufficient, full validation is only useful
            // when its result can be saved. Recheck the budget under the lock
            // at publication, without holding it while hashing the donor.
            if local.as_ref().is_some_and(|(_, keys)| keys.len() >= key_bytes)
                && advertised_keys(&mut file, key_bytes).is_some_and(|keys| local_covers(&keys))
                && (previous.is_some()
                    || !lock_store(&self.root).is_ok_and(|_guard| can_publish_hint()))
            {
                return None;
            }
            // Verify this new snapshot even if the local cache covers it.
            // A damaged manifest must not leave an advertisement after repair.
            let donor = PipelineInput::Donor(Seed::open(&file, blob, ledger, rejected)?);
            let key_bytes = donor.keys().len();
            if previous.is_none()
                && let Ok(_guard) = lock_store(&self.root)
                && can_publish_hint()
            {
                let _ = DonorRecord {
                    checksum,
                    digest: donor.digest(),
                    key_bytes: Some(key_bytes),
                }.write(&record_path);
            }
            (!local_covers(donor.keys())).then_some(donor)
        });
        donor.or_else(|| {
            local
                .or_else(|| self.restore_generation(blob, ledger, usable))
                .map(PipelineInput::Local)
        })
    }

    pub(crate) fn accepted_pipeline(&self, input: &PipelineInput) {
        let writer = self.native.as_ref().unwrap();
        if let PipelineInput::Donor(seed) = input {
            self.commit_seed(seed, &writer.blob, &writer.ledger);
        }
        *writer.generation.lock().unwrap() = Generation {
            digest: Some(input.digest()),
            keys: input.keys().to_vec(),
        };
    }

    pub(crate) fn rejected_pipeline(
        &self,
        input: &PipelineInput,
        permanent: bool,
        retry: bool,
    ) -> Option<PipelineInput> {
        let writer = self.native.as_ref()?;
        let digest = input.digest();
        if permanent && let PipelineInput::Donor(seed) = input
            && let Ok(_guard) = lock_store(&self.root)
        {
            let path = writer.blob.with_extension("donor.entry");
            let record = DonorRecord {
                checksum: seed.checksum(),
                digest,
                key_bytes: None,
            };
            if record.write(&path).is_ok() {
                self.trim_rejections(&path);
            }
        }
        if !retry {
            return None;
        }
        self.select_pipeline(
            &writer.blob,
            &writer.ledger,
            || match input {
                PipelineInput::Donor(_) => None,
                PipelineInput::Local(_) => seed_directory(),
            },
            Some(digest),
        )
    }

    // Rejections have a small separate allowance. They must survive reopening
    // a full payload store even when no space was available for a positive hint.
    fn trim_rejections(&self, keep: &Path) {
        const REJECTION_LIMIT: usize = 64 * 1024 / DONOR_REJECTION_BYTES as usize;
        let Ok(entries) = fs::read_dir(&self.root) else { return };
        let mut older: Vec<_> = entries.flatten().filter_map(|entry| {
            let path = entry.path();
            let metadata = entry.metadata().ok()?;
            (path != keep && rejection_entry(&path, metadata.len()))
                .then(|| (metadata.modified().ok(), path))
        }).collect();
        if older.len() >= REJECTION_LIMIT {
            older.sort_unstable();
            for (_, path) in older.iter().take(older.len() + 1 - REJECTION_LIMIT) {
                let _ = fs::remove_file(path);
            }
        }
    }

    fn seed_paths(
        &self,
        build: blake3::Hash,
        adapter: blake3::Hash,
        driver: &[u8],
        family: PipelineFamily,
    ) -> (PathBuf, PathBuf) {
        let mut key = blake3::Hasher::new();
        // The ledger includes recipe names. Bind them to the final link,
        // including the shader data and the code that constructs descriptors.
        key.update(b"native-pipeline-link-v1\0");
        key.update(build.as_bytes());
        key.update(adapter.as_bytes());
        key.update(driver);
        let suffix = match family {
            PipelineFamily::General => "",
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            PipelineFamily::QueuedPath => {
                key.update(b"\0queued-path");
                ".queued-path"
            }
        };
        let blob = self.root.join(format!("{}{suffix}{BLOB_SUFFIX}", key.finalize()));
        let ledger = ledger_path(&blob).unwrap();
        (blob, ledger)
    }

    // wgpu accepts a single opaque driver archive. If a larger donor lacks a
    // locally compiled key, retain the displaced generation as a budgeted store
    // entry. A lost or driver-rejected primary can recover these native bytes
    // and their original keys even when the installation no longer has a donor.
    fn restore_generation(
        &self,
        blob: &Path,
        ledger: &Path,
        usable: impl Fn(&[u8]) -> bool,
    ) -> Option<Pair> {
        let prefix = format!("{}.retained-", blob.file_stem()?.to_str()?);
        let _guard = lock_store(&self.root).ok()?;
        if let Some(pair) = read_pair(blob, ledger)
            && usable(&pair.0.0[..32])
        {
            return Some(pair);
        }
        let mut best = None;
        for entry in fs::read_dir(&self.root).ok()?.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !name.starts_with(&prefix) || !name.ends_with(".entry") {
                continue;
            }
            let Some(record) = super::read_mapped(&entry.path()) else {
                continue;
            };
            let Some((size, rest)) = record.split_first_chunk::<8>() else {
                continue;
            };
            let Ok(key_bytes) = usize::try_from(u64::from_le_bytes(*size)) else {
                continue;
            };
            let Some((_, encoded)) = rest.split_at_checked(key_bytes) else {
                continue;
            };
            let Some((digest, data)) = encoded.split_first_chunk::<32>() else {
                continue;
            };
            if key_bytes % 32 != 0
                || data.is_empty()
                || !usable(digest)
                || entry_hasher(blob).update(data).finalize().as_bytes() != digest
            {
                continue;
            }
            if best.as_ref().is_none_or(|(count, _)| key_bytes > *count) {
                best = Some((key_bytes, record));
            }
        }
        let (count, record) = best?;
        let (keys, encoded) = record[8..].split_at(count);
        if !self.make_room((record.len() + 64) as u64).ok()? {
            return None;
        }
        let digest = super::publish_locked(blob, &[&encoded[32..]]).ok()?;
        super::publish_locked(ledger, &[digest.as_bytes(), keys]).ok()?;
        read_pair(blob, ledger)
    }

    fn commit_seed(&self, seed: &Seed, blob: &Path, ledger: &Path) -> Option<()> {
        let incoming: u64 = seed
            .members
            .iter()
            .map(|(_, range)| range.len() as u64)
            .sum();
        let _guard = lock_store(&self.root).ok()?;
        let record_path = blob.with_extension("donor.entry");
        let record = DonorRecord::read(&record_path);
        let digest = *seed.entry(seed.members.len() - 1).first_chunk::<32>()?;
        if record.is_some_and(|record| record.rejects(&digest)) {
            return None;
        }
        let donor_keys = &seed.entry(seed.members.len() - 2)[64..];
        let mut displaced = None;
        if let Some((current, keys)) = read_pair(blob, ledger)
            && Some(&current.0[..32]) != seed.rejected_local.as_ref().map(|d| &d[..])
            && !record.is_some_and(|record| record.rejects(&current.0[..32]))
        {
            if covers(&keys, donor_keys) {
                return Some(());
            }
            if !covers(donor_keys, &keys) {
                displaced = Some((current, keys));
            }
        }
        let retained_size = displaced
            .as_ref()
            .map_or(0, |(blob, keys)| (40 + blob.0.len() + keys.len()) as u64);
        let paths: Vec<_> = seed
            .members
            .iter()
            .map(|(name, _)| self.root.join(name))
            .collect();
        let replaced: Vec<_> = paths.iter().map(PathBuf::as_path).collect();
        if !self
            .make_room_for(incoming.checked_add(retained_size)?, &replaced, &[])
            .ok()?
        {
            return None;
        }
        if let Some((current, keys)) = displaced {
            let stem = blob.file_stem()?.to_str()?;
            let digest = blake3::Hash::from_bytes(current.0[..32].try_into().ok()?);
            let name = format!("{stem}.retained-{digest}-{}.entry", blake3::hash(&keys));
            let size = (keys.len() as u64).to_le_bytes();
            super::publish_locked(&self.root.join(name), &[&size, &keys, &current.0]).ok()?;
        }
        for (index, path) in paths.iter().enumerate() {
            // Ordinary store writer, including ordinary create mode and caller umask.
            super::publish_locked(path, &[&seed.entry(index)[32..]]).ok()?;
        }
        if record.is_some_and(|record| record.key_bytes.is_none())
            && self.reserve(DONOR_HINT_BYTES, &[&record_path], &[], false).ok()?
        {
            let _ = DonorRecord {
                checksum: seed.checksum(),
                digest,
                key_bytes: Some(donor_keys.len()),
            }.write(&record_path);
        }
        Some(())
    }
}

fn seed_directory() -> Option<PathBuf> {
    super::shipped_shaders().map(|p| p.join("pipeline-seeds"))
}

#[derive(serde::Deserialize)]
struct Manifest<'a> {
    version: u32,
    #[serde(borrow)]
    entries: Vec<(&'a str, usize)>,
}

const DONOR_HINT_BYTES: u64 = 32 + 32 + 8 + 32;
const DONOR_REJECTION_BYTES: u64 = 32 + 32 + 32;

#[derive(Clone, Copy)]
struct DonorRecord {
    checksum: [u8; 32],
    digest: [u8; 32],
    key_bytes: Option<usize>,
}

impl DonorRecord {
    fn read(path: &Path) -> Option<Self> {
        let bytes = super::read_bounded(path, DONOR_HINT_BYTES)?;
        let (checksum, rest) = bytes.split_first_chunk::<32>()?;
        let (key_bytes, digest) = if rest.len() == 32 {
            (None, rest)
        } else {
            let (size, digest) = rest.split_first_chunk::<8>()?;
            (Some(usize::try_from(u64::from_le_bytes(*size)).ok()?), digest)
        };
        Some(Self {
            checksum: *checksum,
            digest: digest.try_into().ok()?,
            key_bytes,
        })
    }

    fn write(self, path: &Path) -> io::Result<blake3::Hash> {
        match self.key_bytes {
            Some(size) => super::publish_locked(
                path, &[&self.checksum, &(size as u64).to_le_bytes(), &self.digest],
            ),
            None => super::publish_locked(path, &[&self.checksum, &self.digest]),
        }
    }

    fn rejects(self, digest: &[u8]) -> bool {
        self.key_bytes.is_none() && self.digest == digest
    }
}

// The caller has read the outer checksum. The unverified manifest can only
// dismiss a donor for this lookup. Saving a hint requires a verified snapshot.
fn advertised_generation(
    file: &mut fs::File,
    ledger: &Path,
    blob: &Path,
) -> Option<(usize, [u8; 32])> {
    let mut length = [0u8; 4];
    file.read_exact(&mut length).ok()?;
    let length = u32::from_le_bytes(length) as usize;
    if length > 1024 * 1024 {
        return None;
    }
    let mut header = vec![0; length];
    file.read_exact(&mut header).ok()?;
    let manifest: Manifest = serde_json::from_slice(&header).ok()?;
    let name = ledger.file_name()?.to_str()?;
    let [(keys, keys_size), (native, native_size)] = manifest.entries.last_chunk::<2>()?;
    if *keys != name || *native != blob.file_name()?.to_str()? || *native_size < 32 {
        return None;
    }
    let mut digest = [0; 32];
    file.seek(io::SeekFrom::End(-i64::try_from(*native_size).ok()?))
        .ok()?;
    file.read_exact(&mut digest).ok()?;
    let key_bytes = keys_size.checked_sub(64)?;
    (key_bytes % 32 == 0).then_some((key_bytes, digest))
}

// The cursor is just after the native entry's checksum. Its ledger's keys
// immediately precede that entry, so the driver payload need not be read.
fn advertised_keys(file: &mut fs::File, len: usize) -> Option<Vec<u8>> {
    file.seek(io::SeekFrom::Current(-i64::try_from(len.checked_add(32)?).ok()?))
        .ok()?;
    let mut keys = vec![0; len];
    file.read_exact(&mut keys).ok()?;
    Some(keys)
}

// SHA-256 of all remaining bytes, LE u32 JSON length, UTF-8 manifest, raw store entries.
// The outer digest binds the ledger to this particular snapshot of the driver blob.
fn seed_members(
    data: &[u8],
    blob: &str,
    ledger: &str,
) -> Option<Vec<(String, std::ops::Range<usize>)>> {
    let (digest, payload) = data.split_at_checked(32)?;
    if &Sha256::digest(payload)[..] != digest {
        return None;
    }
    let (len, rest) = payload.split_at_checked(4)?;
    let len = u32::from_le_bytes(len.try_into().ok()?) as usize;
    if len > 1024 * 1024 {
        return None;
    }
    let (header, mut rest) = rest.split_at_checked(len)?;
    let manifest: Manifest = serde_json::from_slice(header).ok()?;
    let min_entries = if blob.ends_with(".queued-path.pipeline-v3.entry") { 2 } else { 3 };
    if manifest.version != 2 || manifest.entries.len() < min_entries {
        return None;
    }
    let mut entries = Vec::new();
    let mut names = HashSet::new();
    for (name, len) in manifest.entries {
        if !names.insert(name) {
            return None;
        }
        if name != blob && name != ledger && !super::portable_name(name) {
            return None;
        }
        let (bytes, tail) = rest.split_at_checked(len)?;
        let (digest, content) = bytes.split_at_checked(blake3::OUT_LEN)?;
        if content.is_empty()
            || entry_hasher(Path::new(name))
                .update(content)
                .finalize()
                .as_bytes()
                != digest
        {
            return None;
        }
        if name == ledger && content.len() % 32 != 0 {
            return None;
        }
        let start = data.len() - rest.len();
        entries.push((name.to_owned(), start..start + len));
        rest = tail;
    }
    let [(key_name, keys), (blob_name, native)] = entries.last_chunk::<2>()?;
    if !rest.is_empty()
        || key_name != ledger
        || blob_name != blob
        || data[keys.clone()].get(32..64)? != data[native.clone()].get(..32)?
    {
        return None;
    }
    Some(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_paths(store: &Store, driver: &[u8]) -> (PathBuf, PathBuf) {
        store.seed_paths(
            blake3::hash(b"test build"),
            blake3::hash(b"test adapter"),
            driver,
            PipelineFamily::General,
        )
    }

    fn snapshot(files: &[(&str, &[u8])]) -> Vec<u8> {
        let sizes: Vec<_> = files
            .iter()
            .map(|(name, bytes)| (name, bytes.len() + 32))
            .collect();
        let header = serde_json::to_vec(&serde_json::json!({"version":2,"entries":sizes})).unwrap();
        let mut data = (header.len() as u32).to_le_bytes().to_vec();
        data.extend(header);
        for (name, bytes) in files {
            data.extend(
                entry_hasher(Path::new(name))
                    .update(bytes)
                    .finalize()
                    .as_bytes(),
            );
            data.extend(*bytes);
        }
        [Sha256::digest(&data).as_slice(), &data].concat()
    }

    #[test]
    fn validates_complete_snapshot_before_publishing_any_entry() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().join("store"));
        let (blob, ledger) = fixture_paths(&store, &[2; 32]);
        let source = root.path().join("test.vorkseed");
        let portable = format!("{}.slang-variant-v1.entry", "a".repeat(64));
        let ledger_name = ledger.file_name().unwrap().to_str().unwrap();
        let blob_name = blob.file_name().unwrap().to_str().unwrap();
        let bound_keys = [
            entry_hasher(&blob)
                .update(b"driver")
                .finalize()
                .as_bytes()
                .as_slice(),
            &[0; 32],
        ]
        .concat();
        let files: [(&str, &[u8]); 3] = [
            (&portable, b"shader"),
            (ledger_name, &bound_keys),
            (blob_name, b"driver"),
        ];
        let valid = snapshot(&files);
        let mut corrupt = valid.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        let mismatched = snapshot(&[files[0], files[1], ("other.pipeline-v2.entry", b"driver")]);
        let malformed_ledger = snapshot(&[files[0], (ledger_name, b"short"), files[2]]);
        for data in [&corrupt[..], &valid[..31], &mismatched, &malformed_ledger] {
            fs::write(&source, data).unwrap();
            assert!(Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).is_none());
            assert!(!store.root.join(&portable).exists());
            assert!(!blob.exists() && !ledger.exists());
        }
        fs::write(&source, valid).unwrap();
        let donor = Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).unwrap();
        store.commit_seed(&donor, &blob, &ledger).unwrap();
        assert_eq!(read_pipeline(&blob).as_deref(), Some(b"driver".as_slice()));
        assert_eq!(super::super::read(&ledger), Some(bound_keys));
        assert_eq!(
            super::super::read(&store.root.join(portable)),
            Some(b"shader".to_vec())
        );
    }
    // Simulate successful driver admission through the renderer's callbacks.
    fn admitted(
        store: &Store,
        blob: &Path,
        ledger: &Path,
        directory: Option<&Path>,
    ) -> Option<Pair> {
        let input = store.select_pipeline(blob, ledger, || directory.map(Path::to_owned), None)?;
        store.accepted_pipeline(&input);
        read_pair(blob, ledger)
    }

    #[test]
    fn recovery_and_concurrent_writers_use_the_accepted_generation() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::for_test(root.path().join("store"));
        let (blob, ledger) = fixture_paths(&store, b"driver");
        store.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        let portable = format!("{}.slang-variant-v1.entry", "a".repeat(64));
        let blob_name = blob.file_name().unwrap().to_str().unwrap();
        let ledger_name = ledger.file_name().unwrap().to_str().unwrap();
        let digest = entry_hasher(&blob).update(b"donor").finalize();
        let keys = [digest.as_bytes().as_slice(), &[7; 32]].concat();
        let donor = snapshot(&[
            (&portable, b"slang"),
            (ledger_name, &keys),
            (blob_name, b"donor"),
        ]);
        let directory = root.path().join("seeds");
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join(blob_name).with_extension("vorkseed"), donor).unwrap();
        assert!(admitted(&store, &blob, &ledger, None).is_none());
        let pair = admitted(&store, &blob, &ledger, Some(&directory));
        assert_eq!(&*pair.unwrap().0, b"donor");
        // A seedless install can have a healthy but incomplete local generation.
        let source = directory.join(blob_name).with_extension("vorkseed");
        let larger_keys = [digest.as_bytes().as_slice(), &[3; 32], &[5; 32]].concat();
        fs::remove_file(&source).unwrap();
        write_blob(&blob, &ledger, b"locally compiled", &[7; 32]).unwrap();
        let select = || {
            store
                .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
                .unwrap()
        };
        assert_eq!(&*select(), b"locally compiled");
        let replacement = directory.join("package-update");
        let superset = [digest.as_bytes().as_slice(), &[7; 32], &[3; 32]].concat();
        fs::write(
            &replacement,
            snapshot(&[
                (&portable, b"slang"),
                (ledger_name, &superset),
                (blob_name, b"donor"),
            ]),
        )
        .unwrap();
        fs::rename(&replacement, &source).unwrap();
        assert!(matches!(select(), PipelineInput::Donor(_)));
        // A validated hint must still compare recipe identities on reopen.
        write_blob(&blob, &ledger, b"locally compiled", &[[4; 32], [7; 32]].concat()).unwrap();
        assert!(matches!(select(), PipelineInput::Donor(_)));
        fs::write(
            &replacement,
            snapshot(&[
                (&portable, b"slang"),
                (ledger_name, &larger_keys),
                (blob_name, b"donor"),
            ]),
        )
        .unwrap();
        fs::rename(replacement, &source).unwrap();
        let donor = select();
        assert!(matches!(donor, PipelineInput::Donor(_)));
        // A writer can publish an incomparable generation while a donor is
        // being admitted. Retain the displaced blob and its unique keys.
        write_blob(&blob, &ledger, b"locally compiled", &[[4; 32], [7; 32]].concat()).unwrap();
        store.accepted_pipeline(&donor);
        drop(donor);
        assert_eq!(&*read_pair(&blob, &ledger).unwrap().0, b"donor");
        assert!(matches!(select(), PipelineInput::Local(_)));
        fs::remove_file(&blob).unwrap();
        let retained = admitted(&store, &blob, &ledger, None).unwrap();
        assert_eq!(
            (&*retained.0, retained.1.as_slice()),
            (b"locally compiled".as_slice(), [[4; 32], [7; 32]].concat().as_slice())
        );
        drop(retained);
        for entry in fs::read_dir(&store.root).unwrap().flatten() {
            if entry.file_name().to_string_lossy().contains(".retained-") {
                fs::remove_file(entry.path()).unwrap();
            }
        }
        fs::write(
            &source,
            snapshot(&[
                (&portable, b"slang"),
                (ledger_name, &keys),
                (blob_name, b"donor"),
            ]),
        )
        .unwrap();
        fs::remove_file(&blob).unwrap();
        admitted(&store, &blob, &ledger, Some(&directory)).unwrap();
        let ordinary = store.root.join("ordinary.entry");
        super::super::write_entry(&ordinary, b"entry").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(ordinary).unwrap().permissions().mode();
            for path in [&blob, &ledger, &store.root.join(portable)] {
                assert_eq!(mode, fs::metadata(path).unwrap().permissions().mode());
            }
        }
        for damaged in [&blob, &ledger] {
            fs::write(damaged, b"bad").unwrap();
            let local = admitted(&store, &blob, &ledger, None);
            if damaged == &ledger {
                let (data, keys) = local.unwrap();
                assert_eq!(&*data, b"donor");
                assert!(keys.is_empty());
            } else {
                assert!(local.is_none());
            }
            let pair = admitted(&store, &blob, &ledger, Some(&directory)).unwrap();
            assert_eq!(
                (&*pair.0, pair.1.as_slice()),
                (b"donor".as_slice(), [7; 32].as_slice())
            );
            drop(pair);
            fs::remove_file(damaged).unwrap();
            assert!(admitted(&store, &blob, &ledger, Some(&directory)).is_some());
        }
        let a = store.native.take().unwrap();
        let b = NativeWriter::new(blob.clone(), ledger.clone());
        store.native = Some(b.clone());
        admitted(&store, &blob, &ledger, None).unwrap();
        assert!(a.publish_blob(b"first").unwrap());
        assert!(b.publish_blob(b"second").unwrap());
        assert!(!a.publish_keys(&[1; 32]).unwrap());
        assert!(b.publish_keys(&[2; 32]).unwrap());
        assert_eq!(a.keys(), vec![7; 32]);
        assert_eq!(read_pair(&blob, &ledger).unwrap().1, vec![2; 32]);
        let old_ledger = fs::read(&ledger).unwrap();
        assert!(a.publish_blob(b"third").unwrap());
        fs::write(&ledger, old_ledger).unwrap();
        let (data, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*data, b"third");
        assert!(keys.is_empty());
        drop(data);
        // Force the final blob rename to fail after the ledger has landed.
        fs::remove_file(&blob).unwrap();
        fs::create_dir(&blob).unwrap();
        let donor = Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).unwrap();
        assert!(store.commit_seed(&donor, &blob, &ledger).is_none());
        assert!(read_pair(&blob, &ledger).is_none());
        fs::remove_dir(&blob).unwrap();
        assert_eq!(
            &*admitted(&store, &blob, &ledger, Some(&directory))
                .unwrap()
                .0,
            b"donor"
        );
        // A driver can reject an internally consistent local archive that
        // covers all the packaged recipes.
        write_blob(
            &blob,
            &ledger,
            b"valid envelope, invalid driver archive",
            &[7; 32],
        )
        .unwrap();
        let local = store
            .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
            .unwrap();
        assert!(matches!(local, PipelineInput::Local(_)));
        let input = store
            .select_pipeline(
                &blob,
                &ledger,
                || Some(directory.clone()),
                Some(local.digest()),
            )
            .unwrap();
        store.accepted_pipeline(&input);
        assert_eq!(&*read_pair(&blob, &ledger).unwrap().0, b"donor");
        assert!(
            store
                .select_pipeline(
                    &blob,
                    &ledger,
                    || Some(directory.clone()),
                    Some(*digest.as_bytes())
                )
                .is_none()
        );
        let retired = crate::pipelines::PipelineTarget::Native(Arc::downgrade(&a));
        drop(a);
        assert!(!retired.publish_keys(&[3; 32]).unwrap());
    }
    #[test]
    fn rejected_donor_preserves_local_pair_and_is_skipped_on_reopen() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::for_test(root.path().join("store"));
        let (blob, ledger) = fixture_paths(&store, b"driver");
        store.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        let directory = root.path().join("seeds");
        fs::create_dir(&directory).unwrap();
        let source = directory
            .join(blob.file_name().unwrap())
            .with_extension("vorkseed");
        let portable = format!("{}.slang-program-v2.entry", "c".repeat(64));
        let make_seed = |data: &[u8]| {
            let digest = entry_hasher(&blob).update(data).finalize();
            let bound = [digest.as_bytes().as_slice(), &[1; 32], &[2; 32]].concat();
            snapshot(&[
                (&portable, b"shader"),
                (ledger.file_name().unwrap().to_str().unwrap(), &bound),
                (blob.file_name().unwrap().to_str().unwrap(), data),
            ])
        };
        let valid = make_seed(b"declined donor");
        let mut corrupt = valid.clone();
        let header_len = u32::from_le_bytes(corrupt[32..36].try_into().unwrap()) as usize;
        let size = corrupt[36..36 + header_len]
            .windows(5)
            .position(|bytes| bytes == b",128]")
            .unwrap();
        corrupt[36 + size + 3] = b'0'; // A plausible but damaged ledger length.
        fs::write(&source, corrupt).unwrap();
        write_blob(&blob, &ledger, b"local", &[5; 64]).unwrap();
        let select = |store: &Store| {
            store
                .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
                .unwrap()
        };
        assert_eq!(&*select(&store), b"local");
        assert!(!blob.with_extension("donor.entry").exists());
        // Repairing the payload can leave the advertised checksum unchanged.
        fs::write(&source, valid).unwrap();
        write_blob(&blob, &ledger, b"local", &[]).unwrap();
        let candidate = select(&store);
        assert_eq!(&*candidate, b"declined donor");
        let (unchanged, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!((&*unchanged, &keys[..]), (b"local".as_slice(), &[][..]));
        assert!(!store.root.join(&portable).exists());
        let fallback = store.rejected_pipeline(&candidate, false, true).unwrap();
        assert_eq!(&*fallback, b"local");
        assert_eq!(&*select(&store), b"declined donor");

        let record = blob.with_extension("donor.entry");
        assert_eq!(fs::metadata(&record).unwrap().len(), DONOR_HINT_BYTES);
        let fallback = store.rejected_pipeline(&candidate, true, true).unwrap();
        assert_eq!(&*fallback, b"local");
        assert_eq!(fs::metadata(&record).unwrap().len(), DONOR_REJECTION_BYTES);
        store.accepted_pipeline(&fallback);
        assert!(store.native.as_ref().unwrap().keys().is_empty());
        // A later process recognises the rejection even after a local rebuild.
        let mut reopened = Store::for_test(store.root.clone());
        reopened.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        // The same rejected bytes from an older writer cannot bypass the
        // rejection by appearing in the primary slot.
        write_blob(&blob, &ledger, b"declined donor", &[1; 32]).unwrap();
        assert!(
            reopened
                .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
                .is_none()
        );
        write_blob(&blob, &ledger, b"rebuilt local", &[[1; 32], [2; 32]].concat()).unwrap();
        assert_eq!(&*select(&reopened), b"rebuilt local");
        // Atomically replace the immutable package, as an installation would.
        let updated = directory.join("updated");
        fs::write(&updated, make_seed(b"updated donor")).unwrap();
        fs::rename(updated, &source).unwrap();
        write_blob(&blob, &ledger, b"declined donor", &[1; 96]).unwrap();
        let updated = select(&reopened);
        assert_eq!(&*updated, b"updated donor");
        reopened.accepted_pipeline(&updated);
        let (active, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*active, b"updated donor");
        assert_eq!(keys, [[1; 32], [2; 32]].concat());
    }

    #[test]
    fn ledger_replacement_preserves_its_blob_at_the_budget_limit() {
        const NAME: &str = "ledger_replacement_preserves_its_blob_at_the_budget_limit";
        if std::env::var_os("VORK_PIPELINE_TEST_ROOT").is_none() {
            // Isolate the process-wide budget from other tests.
            let root = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!("disk_cache::pipeline_seed::tests::{NAME}"),
                ])
                .env("VORK_CACHE_BYTES", "8320")
                .env("VORK_PIPELINE_TEST_ROOT", root.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let store = Store::for_test(std::env::var_os("VORK_PIPELINE_TEST_ROOT").unwrap().into());
        let (blob, ledger) = fixture_paths(&store, b"driver");
        let writer = NativeWriter::new(blob.clone(), ledger.clone());
        let payload = vec![4; 8192];
        assert!(writer.publish_blob(&payload).unwrap());
        let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1);
        fs::OpenOptions::new()
            .write(true)
            .open(&blob)
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert!(writer.publish_keys(&[5; 32]).unwrap());
        assert_eq!(fs::metadata(&blob).unwrap().len(), 8224);
        assert_eq!(fs::metadata(&ledger).unwrap().len(), 96);
        // An advisory donor hint must not evict the pair or any other payload.
        let hint = blob.with_extension("donor.entry");
        {
            let _guard = lock_store(&store.root).unwrap();
            assert!(
                !store
                    .reserve(DONOR_HINT_BYTES, &[&hint], &[], false)
                    .unwrap()
            );
        }
        // Another key cannot fit. Refusal preserves the previous complete pair.
        assert!(!writer.publish_keys(&[6; 64]).unwrap());
        let (active, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*active, payload);
        assert_eq!(keys, [5; 32]);
    }
}
