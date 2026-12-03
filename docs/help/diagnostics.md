Setup and render progress goes to stderr: a plain line every 5 seconds in terminals and redirected logs. Redirect both streams (`>run.log 2>&1`) for a complete log. Counts cover completed configurations/frames and compiler calls discovered so far.
Each written render records adapter, cache, GPU and encoder timings. For the sidecar path see vork help outputs --all.
Its `stages` break down setup, Slang front end and code generation, driver pipelines, first frame,
GPU time per pass, denoising and encoding.
DIAGNOSTICS: --diagnostics adds memory snapshots and non-finite pixel counts; with it,
--no-write (no files) and --gpu-only (no readback) benchmark.
Environment: VORK_CACHE_DIR, VORK_CACHE_BYTES (default 16 GiB; 0 = no disk cache), VORK_SLANGC,
VORK_OIDN, VORK_BIN (SDK executable), VORK_GPU (hardware GPU index or cpu, as --gpu; CPU rendering is explicit, see limits).

Compile events, timing versions, progress counters and cancellation: vork help diagnostics --all.
<!-- all -->
With --diagnostics, 3D timings include camera_memory_bytes when known and
camera_shading_bands for the main decoupled view (maximum across the final frame
slots). One band covers the full height. transient_bytes[1] counts the graph's
allocated temporary bytes. It is separate from total device memory usage.
With --diagnostics, each Slang compile, driver pipeline and 3D shader module emits a
`creation: {json}` line on stderr at start and end (event, kind, label, and ms on end).
Canvas pipelines emit events. Canvas shader modules and denoiser setup do not.

World and canvas timing reports use version 4 and record frame times as numeric evaluation seconds.
WAV timing reports use version 1. For completion metadata and overwrite ownership see vork help outputs --all.

Render progress counts delivered frames and CPU-prepared sample passes. GPU
completion updates at existing submission boundaries, sometimes in groups; preparation can finish before GPU, denoise or output. On Windows, Ctrl+C or Ctrl+Break finishes submitted
frames, closes outputs, prints the saved count and paths, and exits 130.
A long GPU frame or compile can delay cancellation.
