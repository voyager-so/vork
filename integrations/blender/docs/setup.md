# System details

The renderer targets Apple Silicon on macOS 15+, x64 Windows with a recent
NVIDIA Vulkan driver, and x64 Linux with NVIDIA Vulkan or AMD Mesa RADV.
Vulkan requires ray queries and storage buffer arrays. Linux also requires
glibc 2.35+ and libstdc++ with GLIBCXX_3.4.30. These are renderer requirements.

## Existing or offline installation

If you already have the matching version of vork,
the add-on looks on PATH and in the default user installation directory.
An explicit `VORK_BIN` takes priority. Use an absolute path to the executable.

Offline, transfer a verified archive from another machine, unpack it and
point `VORK_BIN` at the executable before starting Blender.

## Memory

The GPU budget in Render Properties is in MiB. Zero lets vork use device
headroom. Driver and third-party allocations can exceed the budget.
A changed budget starts a new session. Let the old one expire before testing
under tight memory pressure.
