//! A short admission gate protects the directory's live filename claims.
//! Each claim carries its own kernel lock for the lifetime of the writers.
use super::{Token, intersects};
use anyhow::{Context, Result, bail};
use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
};

const PREFIX: &str = ".vork-output-";
const SUFFIX: &str = ".claim";
const OWNER: &str = "vork output claim v1";
type Names = Vec<Vec<Token>>;

fn header(name: &str) -> String {
    format!("{OWNER} {name}\n")
}

fn open_claim(path: &Path) -> io::Result<Option<(File, Names)>> {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(None);
    };
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = match options.open(path) {
        Ok(file) if file.metadata()?.is_file() => file,
        _ => return Ok(None),
    };
    let expected = header(name);
    let mut reader = BufReader::new(&file);
    let mut actual = vec![0; expected.len()];
    match reader.read_exact(&mut actual) {
        Ok(()) if actual == expected.as_bytes() => {}
        Ok(()) => return Ok(None),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(error) => return Err(error),
    }
    let names = match serde_json::from_reader::<_, Names>(reader) {
        Ok(names) if !names.is_empty() => names,
        _ => return Ok(None),
    };
    Ok(Some((file, names)))
}

pub(super) struct Claim {
    file: File,
    path: PathBuf,
}

impl Claim {
    pub(super) fn acquire(directory: &Path, requests: &[(&PathBuf, Names)]) -> Result<Self> {
        let _gate = Gate::open(directory)
            .with_context(|| format!("admit outputs in {}", directory.display()))?;

        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let name = entry.file_name();
            if !name
                .to_str()
                .is_some_and(|name| name.starts_with(PREFIX) && name.ends_with(SUFFIX))
                || !entry.file_type()?.is_file()
            {
                continue;
            }
            let path = entry.path();
            let Some((file, live)) = open_claim(&path)
                .with_context(|| format!("read output claim {}", path.display()))?
            else {
                continue;
            };
            match file.try_lock() {
                Ok(()) => {
                    // An abandoned claim has a valid record but no live owner lock.
                    super::remove(&path)?;
                    file.unlock()?;
                }
                Err(TryLockError::WouldBlock) => {
                    for (destination, requested) in requests {
                        if requested
                            .iter()
                            .any(|a| live.iter().any(|b| intersects(a, b)))
                        {
                            bail!("output already in use: {}", destination.display());
                        }
                    }
                }
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }
        }

        let mut claim = tempfile::Builder::new()
            .prefix(PREFIX)
            .suffix(SUFFIX)
            .tempfile_in(directory)?;
        let names: Vec<_> = requests.iter().flat_map(|(_, names)| names).collect();
        let mut record = header(claim.path().file_name().unwrap().to_str().unwrap()).into_bytes();
        serde_json::to_writer(&mut record, &names)?;
        claim.write_all(&record)?;
        // Shared locking permits admission to read the claim on Windows.
        // An exclusive lock can only succeed after its owner releases it.
        claim.as_file().lock_shared()?;
        let (file, path) = claim.keep()?;
        Ok(Self { file, path })
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        // Hold the gate through unlinking and closing the name. This also
        // prevents an admission from opening a delete-pending claim on Windows.
        let gate = Gate::open(self.path.parent().unwrap());
        if gate.is_ok()
            && let Ok(Some((file, _))) = open_claim(&self.path)
        {
            drop(file);
            let _ = fs::remove_file(&self.path);
        }
        // A child spawned concurrently could briefly inherit the descriptor.
        let _ = self.file.unlock();
    }
}

#[cfg(unix)]
struct Gate(File);

#[cfg(unix)]
impl Gate {
    fn open(directory: &Path) -> io::Result<Self> {
        let file = File::open(directory)?;
        file.lock()?;
        Ok(Self(file))
    }
}

#[cfg(unix)]
impl Drop for Gate {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

#[cfg(windows)]
struct Gate {
    _file: File,
}

#[cfg(windows)]
impl Gate {
    fn open(directory: &Path) -> io::Result<Self> {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::{
            Foundation::{ERROR_SHARING_VIOLATION, GENERIC_WRITE},
            Storage::FileSystem::{DELETE, FILE_FLAG_DELETE_ON_CLOSE},
        };

        let path = directory.join(".vork-output-admission.tmp");
        loop {
            // Only a newly created file gets delete-on-close. A sharing
            // violation means another handle currently occupies the gate.
            match OpenOptions::new()
                .create_new(true)
                .write(true)
                .access_mode(GENERIC_WRITE | DELETE)
                .share_mode(0)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
                .open(&path)
            {
                Ok(file) => return Ok(Self { _file: file }),
                Err(error) if error.raw_os_error() == Some(ERROR_SHARING_VIOLATION as i32) => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    match File::open(&path) {
                        Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                        Err(error)
                            if error.raw_os_error() == Some(ERROR_SHARING_VIOLATION as i32) =>
                        {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        _ => return Err(error),
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }
}
