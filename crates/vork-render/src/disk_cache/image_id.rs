//! Identity of the running main image. The executable path alone can name a
//! replacement installed after the process started.
use std::sync::OnceLock;

#[cfg(windows)]
mod windows;

pub(super) fn advisory_entry(_path: &std::path::Path) -> bool {
    #[cfg(windows)]
    return windows::advisory_entry(_path);
    #[cfg(not(windows))]
    false
}

pub(super) fn running(_store: &super::Store) -> Option<blake3::Hash> {
    static ID: OnceLock<Option<blake3::Hash>> = OnceLock::new();
    *ID.get_or_init(|| {
        #[cfg(windows)]
        let id = windows::running(_store);
        #[cfg(not(windows))]
        let id = loaded_image();
        if id.is_none() {
            #[cfg(windows)]
            eprintln!("vork: native pipeline cache disabled: could not read the backing file of the running PE image");
            #[cfg(not(windows))]
            eprintln!("vork: native pipeline cache disabled: the running executable has no linker build ID");
        }
        id
    })
}

#[cfg(target_os = "linux")]
fn loaded_image() -> Option<blake3::Hash> {
    struct Lookup {
        main_headers: usize,
        id: Option<blake3::Hash>,
    }
    unsafe extern "C" fn visit(
        info: *mut libc::dl_phdr_info,
        _: libc::size_t,
        context: *mut libc::c_void,
    ) -> libc::c_int {
        // SAFETY: dl_iterate_phdr supplies info and passes our live Lookup through.
        let (info, lookup) = unsafe { (&*info, &mut *context.cast::<Lookup>()) };
        if info.dlpi_phdr.addr() != lookup.main_headers {
            return 0;
        }
        // SAFETY: the loader supplies the main image's program headers and count.
        let headers = unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum.into()) };
        for note in headers
            .iter()
            .filter(|header| header.p_type == libc::PT_NOTE)
        {
            let start = note.p_vaddr as usize;
            let len = note.p_filesz as usize;
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            let mapped = len <= isize::MAX as usize
                && headers.iter().any(|segment| {
                    segment.p_type == libc::PT_LOAD
                        && segment.p_flags & libc::PF_R != 0
                        && start >= segment.p_vaddr as usize
                        && (segment.p_vaddr as usize)
                            .checked_add(segment.p_filesz as usize)
                            .is_some_and(|limit| end <= limit)
                });
            if mapped && let Some(address) = (info.dlpi_addr as usize).checked_add(start) {
                // SAFETY: this note lies entirely within a readable, file-backed load segment.
                let bytes = unsafe { std::slice::from_raw_parts(address as *const u8, len) };
                if let Some(id) = gnu_build_id(bytes) {
                    lookup.id = Some(blake3::hash(id));
                    break;
                }
            }
        }
        1 // The main image was found. Never take an ID from a shared library.
    }

    // SAFETY: AT_PHDR is the main program header address supplied by the kernel.
    let main_headers = unsafe { libc::getauxval(libc::AT_PHDR) } as usize;
    if main_headers == 0 {
        return None;
    }
    let mut state = Lookup {
        main_headers,
        id: None,
    };
    // SAFETY: the callback runs synchronously and only accesses this stack allocation.
    unsafe { libc::dl_iterate_phdr(Some(visit), (&mut state as *mut Lookup).cast()) };
    state.id
}

#[cfg(target_os = "linux")]
fn gnu_build_id(mut notes: &[u8]) -> Option<&[u8]> {
    const NT_GNU_BUILD_ID: u32 = 3;
    let padded = |size: usize| size.checked_add(3).map(|end| end & !3);
    while let Some((header, rest)) = notes.split_first_chunk::<12>() {
        let name_len = u32::from_ne_bytes(header[..4].try_into().ok()?) as usize;
        let desc_len = u32::from_ne_bytes(header[4..8].try_into().ok()?) as usize;
        let kind = u32::from_ne_bytes(header[8..12].try_into().ok()?);
        let (name, rest) = rest.split_at_checked(padded(name_len)?)?;
        let (desc, tail) = rest.split_at_checked(padded(desc_len)?)?;
        if kind == NT_GNU_BUILD_ID && name.get(..name_len) == Some(b"GNU\0") && desc_len != 0 {
            return desc.get(..desc_len);
        }
        notes = tail;
    }
    None
}

#[cfg(target_os = "macos")]
fn loaded_image() -> Option<blake3::Hash> {
    const MH_MAGIC_64: u32 = 0xfeedfacf;
    const LC_UUID: u32 = 0x1b;
    // SAFETY: dyld's image zero is the main executable and remains loaded.
    let header = unsafe {
        libc::_dyld_get_image_header(0)
            .cast::<libc::mach_header_64>()
            .as_ref()?
    };
    if header.magic != MH_MAGIC_64 {
        return None;
    }
    // SAFETY: dyld has validated and loaded this header and its load commands.
    let mut commands = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(header).add(1).cast::<u8>(),
            header.sizeofcmds as usize,
        )
    };
    for _ in 0..header.ncmds {
        let command = u32::from_ne_bytes(commands.first_chunk::<4>().copied()?);
        let len = u32::from_ne_bytes(commands.get(4..8)?.try_into().ok()?) as usize;
        let (bytes, next) = commands.split_at_checked(len)?;
        if command == LC_UUID {
            return Some(blake3::hash(bytes.get(8..24)?));
        }
        commands = next;
    }
    None
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn loaded_image() -> Option<blake3::Hash> {
    None
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn finds_the_running_elf_build_id() {
        let store = super::super::Store::for_test(std::path::PathBuf::new());
        assert!(super::running(&store).is_some());
    }
}
