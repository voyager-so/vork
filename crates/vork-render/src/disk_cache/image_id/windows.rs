use super::super::{Store, lock_store, publish_locked, read_bounded};
use std::{
    ffi::{OsString, c_void},
    fs::{File, OpenOptions},
    mem::{offset_of, size_of},
    os::windows::{ffi::OsStringExt as _, fs::OpenOptionsExt as _, io::AsRawHandle as _},
    path::Path,
    ptr::null_mut,
};
use windows_sys::Win32::{
    Foundation::HANDLE,
    Storage::FileSystem::{
        FILE_ID_INFO, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, FileIdInfo,
        GetFileInformationByHandleEx, GetFinalPathNameByHandleW, GetVolumeInformationByHandleW,
        VOLUME_NAME_GUID,
    },
    System::{
        IO::DeviceIoControl,
        Ioctl::{
            FSCTL_QUERY_USN_JOURNAL, FSCTL_READ_FILE_USN_DATA, FSCTL_WRITE_USN_CLOSE_RECORD,
            READ_FILE_USN_DATA, USN_JOURNAL_DATA_V0, USN_RECORD_V2, USN_RECORD_V3,
        },
        LibraryLoader::GetModuleHandleW,
    },
};

const MEMO_SUFFIX: &str = ".pe-image-v1.entry";
const MEMO_BYTES: u64 = 2 * blake3::OUT_LEN as u64;

pub(super) fn advisory_entry(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(MEMO_SUFFIX))
}

pub(super) fn running(store: &Store) -> Option<blake3::Hash> {
    let path = std::env::current_exe().ok()?;
    let file = executable_file(&path)?;
    let generation = ImageGeneration::read(file.as_raw_handle());
    if let Some(digest) = generation
        .as_ref()
        .and_then(|g| read_memo(&g.path(store, g.usn)))
    {
        return Some(digest);
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&file).ok()?;
    let digest = hasher.finalize();
    if let Some(generation) = generation {
        write_memo(store, &generation, file.as_raw_handle(), digest);
    }
    Some(digest)
}

fn read_memo(path: &Path) -> Option<blake3::Hash> {
    let bytes = read_bounded(path, MEMO_BYTES)?;
    Some(blake3::Hash::from_bytes(bytes.try_into().ok()?))
}

fn write_memo(store: &Store, generation: &ImageGeneration, file: HANDLE, digest: blake3::Hash) {
    if let Ok(_guard) = lock_store(&store.root)
        && store.reserve(MEMO_BYTES, &[], &[], false).unwrap_or(false)
        && let Some(usn) = generation.close_record(file)
    {
        let _ = publish_locked(&generation.path(store, usn), &[digest.as_bytes()]);
    }
}

fn executable_file(path: &Path) -> Option<File> {
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtAreMappedFilesTheSame(image: *const c_void, file: *const c_void) -> i32;
    }

    // Exclude writers and renames while observing or hashing the image.
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
        .ok()?;
    // SAFETY: GetModuleHandleW(NULL) selects the running image. The data view
    // stays alive for the kernel comparison and we never access its bytes.
    let same = unsafe {
        let image = GetModuleHandleW(std::ptr::null());
        let view = memmap2::MmapOptions::new().len(1).map(&file).ok()?;
        !image.is_null() && NtAreMappedFilesTheSame(image.cast(), view.as_ptr().cast()) == 0
    };
    same.then_some(file)
}

struct ImageGeneration {
    volume: File,
    prefix: blake3::Hasher,
    journal: u64,
    usn: i64,
}

impl ImageGeneration {
    fn read(file: HANDLE) -> Option<Self> {
        let mut info = FILE_ID_INFO::default();
        // SAFETY: file is held by the caller and info is a writable FILE_ID_INFO.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                file,
                FileIdInfo,
                (&mut info as *mut FILE_ID_INFO).cast(),
                size_of::<FILE_ID_INFO>() as u32,
            )
        };
        if ok == 0 || info.FileId.Identifier == [0; 16] {
            return None;
        }

        let mut filesystem = [0u16; 5];
        // SAFETY: the only requested output is the five-WCHAR filesystem name.
        let ok = unsafe {
            GetVolumeInformationByHandleW(
                file,
                null_mut(),
                0,
                null_mut(),
                null_mut(),
                null_mut(),
                filesystem.as_mut_ptr(),
                filesystem.len() as u32,
            )
        };
        if ok == 0 || !filesystem[..4].iter().copied().eq("NTFS".encode_utf16()) {
            return None;
        }

        // Use the mounted volume GUID as well as the volume serial to distinguish
        // mounted copies of the same volume. File IDs identify files, not streams,
        // so only memoize the unnamed stream.
        let mut path = [0u16; 512];
        // SAFETY: path is a writable buffer of the given length in WCHARs.
        let len = unsafe {
            GetFinalPathNameByHandleW(file, path.as_mut_ptr(), path.len() as u32, VOLUME_NAME_GUID)
        } as usize;
        if len >= path.len() {
            return None;
        }
        const VERBATIM_PREFIX: &[u16] = &[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
        let name = path[..len].strip_prefix(VERBATIM_PREFIX)?;
        let volume_end =
            VERBATIM_PREFIX.len() + name.iter().position(|&c| c == u16::from(b'\\'))?;
        let (volume, stream) = path[..len].split_at(volume_end);
        if stream.contains(&u16::from(b':')) {
            return None;
        }

        // The volume query takes a separate handle with no data access. Capture
        // its journal ID on both sides of the file USN so a concurrent journal
        // reset cannot bind a file's USN to the wrong incarnation.
        let volume_file = OpenOptions::new()
            .access_mode(0)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .open(OsString::from_wide(volume))
            .ok()?;
        let journal = journal_id(volume_file.as_raw_handle())?;
        let usn = file_usn(file)?;
        if journal_id(volume_file.as_raw_handle())? != journal {
            return None;
        }

        let mut key = blake3::Hasher::new();
        key.update(&info.VolumeSerialNumber.to_le_bytes());
        key.update(&info.FileId.Identifier);
        key.update(&journal.to_le_bytes());
        for unit in volume {
            key.update(&unit.to_le_bytes());
        }
        Some(Self {
            volume: volume_file,
            prefix: key,
            journal,
            usn,
        })
    }

    fn path(&self, store: &Store, usn: i64) -> std::path::PathBuf {
        let key = self.prefix.clone().update(&usn.to_le_bytes()).finalize();
        store.root.join(format!("{key}{MEMO_SUFFIX}"))
    }

    fn close_record(&self, file: HANDLE) -> Option<i64> {
        // A per-file USN can be shared by repeated writes until the final
        // close. Seal pending reasons before publishing a new memo, even if
        // another reader is keeping a handle open.
        let mut usn = 0i64;
        let mut returned = 0;
        let size = size_of::<i64>() as u32;
        let volume = self.volume.as_raw_handle();
        if journal_id(volume)? != self.journal {
            return None;
        }
        // SAFETY: the synchronous request returns one USN in an aligned buffer.
        let ok = unsafe {
            DeviceIoControl(
                file,
                FSCTL_WRITE_USN_CLOSE_RECORD,
                std::ptr::null(),
                0,
                (&mut usn as *mut i64).cast(),
                size,
                &mut returned,
                null_mut(),
            )
        };
        if ok == 0 || returned != size || usn <= 0 || journal_id(volume)? != self.journal {
            return None;
        }
        Some(usn)
    }
}

fn journal_id(volume: HANDLE) -> Option<u64> {
    let mut info = USN_JOURNAL_DATA_V0::default();
    let mut returned = 0;
    let size = size_of::<USN_JOURNAL_DATA_V0>() as u32;
    // SAFETY: volume is a live synchronous volume handle and info can hold
    // the documented V0 response.
    let ok = unsafe {
        DeviceIoControl(
            volume,
            FSCTL_QUERY_USN_JOURNAL,
            std::ptr::null(),
            0,
            (&mut info as *mut USN_JOURNAL_DATA_V0).cast(),
            size,
            &mut returned,
            null_mut(),
        )
    };
    (ok != 0 && returned == size).then_some(info.UsnJournalID)
}

fn file_usn(file: HANDLE) -> Option<i64> {
    const V2_USN_OFFSET: usize = offset_of!(USN_RECORD_V2, Usn);
    const V3_USN_OFFSET: usize = offset_of!(USN_RECORD_V3, Usn);
    #[repr(align(8))]
    struct UsnBuffer([u8; 1024]);
    let mut buffer = UsnBuffer([0; 1024]);
    let versions = READ_FILE_USN_DATA {
        MinMajorVersion: 2,
        MaxMajorVersion: 3,
    };
    let mut returned = 0;

    // SAFETY: file and both buffers are valid for this synchronous control
    // request. Limit parsing to the returned size and supported record versions.
    let ok = unsafe {
        DeviceIoControl(
            file,
            FSCTL_READ_FILE_USN_DATA,
            (&versions as *const READ_FILE_USN_DATA).cast(),
            size_of::<READ_FILE_USN_DATA>() as u32,
            buffer.0.as_mut_ptr().cast(),
            buffer.0.len() as u32,
            &mut returned,
            null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    let record = buffer.0.get(..returned as usize)?;
    let length = u32::from_le_bytes(*record.first_chunk::<4>()?) as usize;
    let record = record.get(..length)?;
    let offset = match record.get(4..8)? {
        [2, 0, 0, 0] => V2_USN_OFFSET,
        [3, 0, 0, 0] => V3_USN_OFFSET,
        _ => return None,
    };
    let usn = i64::from_le_bytes(*record.get(offset..)?.first_chunk::<8>()?);
    (usn > 0).then_some(usn)
}
