//! Compiles the GPU compute shaders (GLSL in `shaders/`) to SPIR-V with
//! glslc, into Cargo's `OUT_DIR`. Only for the opt-in `gpu` feature.
//!
//! glslc comes with the Vulkan SDK and with most distributions' `shaderc` or
//! `glslc` packages; set `GLSLC` to use a specific binary. A shader with
//! `// ketrs-variants: NAME = a b c` lines is compiled once per combination
//! of values, with `-DNAME=value`, to `<shader>_<value>[_<value>…].spv` (in
//! the order of the lines).

fn main() {
    #[cfg(feature = "gpu")]
    shaders::compile_all();
}

#[cfg(feature = "gpu")]
mod shaders {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::{env, fs, thread};

    pub(super) fn compile_all() {
        let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("shaders");
        let out = PathBuf::from(env::var("OUT_DIR").unwrap());
        let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
        println!("cargo:rerun-if-changed=shaders");
        println!("cargo:rerun-if-env-changed=GLSLC");

        let mut shader_files: Vec<PathBuf> = fs::read_dir(&dir)
            .expect("shaders directory")
            .map(|e| e.expect("directory entry").path())
            .filter(|p| p.extension().is_some_and(|e| e == "comp" || e == "glsl"))
            .collect();
        shader_files.sort();
        for path in &shader_files {
            println!("cargo:rerun-if-changed={}", path.display());
        }

        let work = targets(&shader_files);
        if work.is_empty() {
            return;
        }

        let jobs = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(work.len());
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);

        thread::scope(|s| {
            for _ in 0..jobs {
                s.spawn(|| {
                    while !failed.load(Ordering::Relaxed) {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some((name, file, defines)) = work.get(idx) else {
                            break;
                        };
                        if let Err(msg) = compile_one(&glslc, &dir, &out, name, file, defines) {
                            failed.store(true, Ordering::Relaxed);
                            let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.is_none() {
                                *slot = Some(msg);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(msg) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            panic!("{msg}");
        }
    }

    fn compile_one(
        glslc: &str,
        dir: &Path,
        out: &Path,
        name: &str,
        file: &Path,
        defines: &[String],
    ) -> Result<(), String> {
        let mut cmd = Command::new(glslc);
        cmd.args(["--target-env=vulkan1.2", "-O", "-I"]).arg(dir);
        for d in defines {
            cmd.arg(format!("-D{d}"));
        }
        cmd.arg("-o").arg(out.join(format!("{name}.spv"))).arg(file);
        let output = cmd.output().map_err(|e| {
            format!(
                "ketrs's `gpu` feature compiles its shaders with glslc, but `{glslc}` could \
                 not be run on {} ({e}).\nInstall glslc (Vulkan SDK, or your distribution's \
                 `shaderc`/`glslc` package), set GLSLC to its path, or build without the \
                 `gpu` feature.",
                file.display()
            )
        })?;
        if !output.status.success() {
            let defines_str = if defines.is_empty() {
                String::from("(none)")
            } else {
                defines
                    .iter()
                    .map(|d| format!("-D{d}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            return Err(format!(
                "glslc failed on shader `{name}` (source: {}, defines: {defines_str}):\n{}",
                file.display(),
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(())
    }

    /// `(output name, source file, defines)` for every binary, in order.
    fn targets(files: &[PathBuf]) -> Vec<(String, PathBuf, Vec<String>)> {
        let mut targets = Vec::new();
        for file in files
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "comp"))
        {
            let stem = file.file_stem().unwrap().to_str().unwrap().to_owned();
            let source = fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("failed to read shader {}: {e}", file.display()));
            // Every combination of the variant lines' values.
            let mut combos = vec![(stem, Vec::new())];
            for spec in source
                .lines()
                .filter_map(|l| l.trim().strip_prefix("// ketrs-variants:"))
            {
                let Some((name, values)) = spec.split_once('=') else {
                    panic!(
                        "invalid `// ketrs-variants:` directive in {}: expected `NAME = values`, got `{spec}`",
                        file.display()
                    );
                };
                let name = name.trim();
                let vals: Vec<&str> = values.split_whitespace().collect();
                if name.is_empty() || vals.is_empty() {
                    panic!(
                        "invalid `// ketrs-variants:` directive in {}: expected non-empty name and values, got `{spec}`",
                        file.display()
                    );
                }
                combos = combos
                    .into_iter()
                    .flat_map(|(out, defines): (String, Vec<String>)| {
                        vals.iter().map(move |v| {
                            let mut defines = defines.clone();
                            defines.push(format!("{name}={v}"));
                            (format!("{out}_{v}"), defines)
                        })
                    })
                    .collect();
            }
            targets.extend(
                combos
                    .into_iter()
                    .map(|(out, defines)| (out, file.clone(), defines)),
            );
        }
        targets
    }
}
