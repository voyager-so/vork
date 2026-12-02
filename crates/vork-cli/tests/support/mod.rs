pub(super) fn binary() -> std::ffi::OsString {
    std::env::var_os("VORK_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_vork").into())
}
