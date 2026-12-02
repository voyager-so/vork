use super::*;
use filesystem::CheckedImport;

const GOOD: &str = "import helper;\n\
    RWStructuredBuffer<float> result;\n\
    [shader(\"compute\")][numthreads(1,1,1)]\n\
    void vork_entry() { result[0] = imported(1.0); }\n";
const HELPER: &str = "\npublic float imported(float x) { return x * 2.0; }\n";

struct Fixture {
    compiler: Compiler,
    work: Workspace,
    source: PathBuf,
    depfile: PathBuf,
}

impl Fixture {
    fn new() -> Result<Self> {
        let work = Workspace::new()?;
        let source = work.0.join(filesystem::PROGRAM_FILENAME);
        let depfile = work.0.join("out.d");
        fs::write(work.0.join("helper.slang"), HELPER)?;
        fs::write(&source, GOOD)?;
        Ok(Self {
            compiler: Compiler::discover(),
            work,
            source,
            depfile,
        })
    }

    fn command(&self, target: &str, code: Option<&Path>) -> Command {
        self.command_with_paths(target, code, &self.source, &self.work.0)
    }

    fn command_with_paths(
        &self,
        target: &str,
        code: Option<&Path>,
        source: &Path,
        include: &Path,
    ) -> Command {
        let mut command = Command::new(&self.compiler.executable);
        command.current_dir(&self.work.0).arg(source);
        command.arg(INITIALIZATION).arg("-I").arg(include);
        command.args([
            "-target",
            target,
            "-entry",
            "vork_entry",
            "-stage",
            "compute",
        ]);
        command
            .args(["-notes-disable", "88"])
            .arg("-depfile")
            .arg(&self.depfile);
        if let Some(code) = code {
            command.arg("-o").arg(code);
        } else {
            command.args(["-no-codegen", "-dump-ast"]);
        }
        command
    }

    fn checked_capture(
        &self,
        command: &mut Command,
        mode: CheckedImport<'_>,
    ) -> Result<((std::process::Output, Snapshot), Vec<u8>)> {
        filesystem::checked_route(|| {
            capture_unit_command(&self.work, command, &self.depfile, Some(mode))
        })
    }

    fn assert_codegen(&self, command: &mut Command, output: &Path, expected: &[u8]) -> Result<()> {
        let (baseline, ordinary) = capture_command(&self.work, command, &self.depfile)?;
        let code = fs::read(output)?;
        let dependencies = fs::read(&self.depfile)?;
        fs::remove_file(output)?;
        fs::remove_file(&self.depfile)?;

        let ((result, checked), route) = self.checked_capture(command, CheckedImport::Wrapper)?;
        assert_eq!(route, expected, "{command:?}");
        assert_eq!(result.stdout, baseline.stdout);
        assert_eq!(result.stderr, baseline.stderr);
        assert!(fs::read(output)? == code, "code differs for {command:?}");
        assert_eq!(fs::read(&self.depfile)?, dependencies);
        self.assert_snapshot_parity(checked, &ordinary, matches!(expected, b"fresh" | b"reused"))
    }

    fn assert_snapshot_parity(
        &self,
        checked: Snapshot,
        ordinary: &Snapshot,
        checked_codegen: bool,
    ) -> Result<()> {
        assert_eq!(checked.files, ordinary.files);
        assert_eq!(checked.resolved, ordinary.resolved);
        assert_eq!(
            serde_json::to_value(checked.receipt(&self.work, Vec::new()))?,
            serde_json::to_value(ordinary.receipt(&self.work, Vec::new()))?,
        );
        let mut expected = ordinary.observations.clone();
        if checked_codegen {
            // Checked codegen supplies the generated root's bytes directly.
            // These two local probes do not participate in the receipt.
            for op in [1, 2] {
                assert!(
                    expected
                        .remove(&filesystem::Query {
                            op,
                            path: self.source.clone()
                        })
                        .is_some()
                );
            }
        }
        assert_eq!(checked.observations, expected);
        Ok(())
    }
}

#[test]
fn checked_import_codegen_parity() -> Result<()> {
    let fixture = Fixture::new()?;
    for target in ["spirv", "metal", "wgsl"] {
        let output = fixture.work.0.join(format!("out.{target}"));
        let mut command = fixture.command(target, Some(&output));
        if target == "metal" {
            command.args(["-line-directive-mode", "none"]);
        }
        fixture.assert_codegen(&mut command, &output, b"fresh")?;
    }
    Ok(())
}

#[test]
fn checked_import_diagnostic_parity() -> Result<()> {
    let fixture = Fixture::new()?;
    let output = fixture.work.0.join("out.wgsl");
    for mode in [
        CheckedImport::Identity,
        CheckedImport::Wrapper,
        CheckedImport::Effects,
    ] {
        let code = if matches!(mode, CheckedImport::Identity) {
            None
        } else {
            Some(output.as_path())
        };
        let mut command = fixture.command("wgsl", code);
        for warning in [false, true] {
            let helper = fixture.work.0.join("helper.slang");
            fs::write(&fixture.source, GOOD)?;
            fs::write(&helper, HELPER)?;
            if warning {
                fs::write(
                    &helper,
                    format!("#warning parity warning from import\n{HELPER}"),
                )?;
            } else {
                // Warm the import cache before the bad call, so fallback must
                // still identify the declaration from the retained import.
                let ((warm, _), route) = fixture.checked_capture(&mut command, mode)?;
                assert!(warm.status.success());
                assert_eq!(route, b"fresh");
                fs::write(
                    &fixture.source,
                    GOOD.replace("imported(1.0)", "imported(1.0, 2.0)"),
                )?;
            }

            let (ordinary, ordinary_observations) = filesystem::compile(&command, None)?;
            let ((checked, checked_observations), route) =
                filesystem::checked_route(|| filesystem::compile_unit(&command, None, Some(mode)))?;
            assert_eq!(route, b"ordinary");
            assert_eq!(checked.status, ordinary.status);
            assert_eq!(checked.status.success(), warning);
            assert_eq!(checked.stdout, ordinary.stdout);
            assert_eq!(checked.stderr, ordinary.stderr);
            assert_eq!(checked_observations, ordinary_observations);

            let diagnostic = std::str::from_utf8(&ordinary.stderr)?;
            let expected: &[&str] = if warning {
                &[
                    "warning",
                    "helper.slang:1:",
                    "#warning parity warning from import",
                    "^",
                ]
            } else {
                &[
                    "error",
                    "program.slang:4:",
                    "imported(1.0, 2.0)",
                    "helper.slang:2:",
                    "public float imported(float x)",
                    "^",
                ]
            };
            for excerpt in expected {
                assert!(
                    diagnostic.contains(excerpt),
                    "missing {excerpt:?} in\n{diagnostic}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn checked_import_identity_parity() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut command = fixture.command("wgsl", None);
    let (baseline, ordinary) = capture_command(&fixture.work, &mut command, &fixture.depfile)?;
    assert!(
        ordinary
            .observations
            .iter()
            .any(|(query, value)| query.op == 2 && value.is_none())
    );
    for expected in [b"fresh".as_slice(), b"reused"] {
        let ((output, snapshot), route) =
            fixture.checked_capture(&mut command, CheckedImport::Identity)?;
        assert_eq!(route, expected);
        assert_eq!(output.stdout, baseline.stdout);
        assert_eq!(output.stderr, baseline.stderr);
        fixture.assert_snapshot_parity(snapshot, &ordinary, false)?;
    }
    let modules = [("program", GOOD), ("helper", HELPER)];
    let prepare = || {
        fixture.compiler.prepare_identity(
            &modules,
            "program",
            &[],
            &["-target", "wgsl"],
            Some(true),
            &BTreeMap::new(),
        )
    };
    let baseline = filesystem::ordinary_only(prepare)?;
    let (checked, route) = filesystem::checked_route(prepare)?;
    assert_eq!(route, b"reused");
    assert_eq!(checked.identity(), baseline.identity());
    assert_eq!(
        serde_json::to_value(checked.receipt())?,
        serde_json::to_value(baseline.receipt())?
    );
    Ok(())
}

#[test]
fn checked_import_root_limit_and_fallback() -> Result<()> {
    let fixture = Fixture::new()?;
    let output = fixture.work.0.join("out.wgsl");
    let mut command = fixture.command("wgsl", Some(&output));
    for index in 1..=35 {
        let source = GOOD.replace("imported(1.0)", &format!("imported({index}.0)"));
        let source = if index == 34 {
            format!(
                "// __vork_checked_ is reserved by this worker
{source}"
            )
        } else {
            source
        };
        fs::write(&fixture.source, source)?;
        let expected: &[u8] = match index {
            1 | 33 | 35 => b"fresh",
            34 => b"ordinary",
            _ => b"reused",
        };
        fixture.assert_codegen(&mut command, &output, expected)?;
    }
    Ok(())
}

#[cfg(windows)]
#[test]
fn checked_import_windows_paths_parity() -> Result<()> {
    let fixture = Fixture::new()?;
    let output = fixture.work.0.join("out.wgsl");
    let canonical = filesystem::compiler_path(&fixture.source);
    let windows = canonical.replace('/', "\\");
    let mixed = format!(
        "{}/{}",
        canonical.rsplit_once('/').unwrap().0.replace('/', "\\"),
        filesystem::PROGRAM_FILENAME
    );
    let include = filesystem::compiler_path(&fixture.work.0);
    for (source, include, expected) in [
        (&windows, include.clone(), b"fresh".as_slice()),
        (&mixed, include.replace('/', "\\"), b"reused"),
    ] {
        let mut command = fixture.command_with_paths(
            "wgsl",
            Some(&output),
            Path::new(source),
            Path::new(&include),
        );
        fixture.assert_codegen(&mut command, &output, expected)?;
    }
    Ok(())
}
