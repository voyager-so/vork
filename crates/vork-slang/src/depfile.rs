use std::path::PathBuf;

/// Makefile syntax `out: a b\ c`; spaces inside paths are backslash-escaped.
pub(crate) fn depfile_paths(text: &str) -> Vec<PathBuf> {
    let deps = text.split_once(": ").map_or("", |(_, d)| d);
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = deps.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek().is_some_and(|c| matches!(c, ' ' | ':' | '#' | '[' | ']' | '\\')) => {
                current.push(chars.next().unwrap());
            }
            '$' if chars.peek() == Some(&'$') => {
                chars.next();
                current.push('$');
            }
            '\\' if chars.peek() == Some(&'\n') => {
                chars.next();
            }
            c if c.is_whitespace() => {
                if !current.is_empty() {
                    out.push(PathBuf::from(std::mem::take(&mut current)));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(PathBuf::from(current));
    }
    out
}
