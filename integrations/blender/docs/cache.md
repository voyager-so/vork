# Files and cleanup

The default cache is `~/.cache/vork-blender`. The scene report is `check.json` in that folder.

Use a separate short private `VORK_BLENDER_CACHE` directory for each
concurrent job or when changing the vork installation or GPU. The directory
contains source assets, reports and a worker log. Keep it private.

Removing the add-on leaves the separate renderer and cache on disk. To
remove them too, close Blender, wait at least five minutes for the last
render session to exit, then delete `~/.local/share/vork-blender/<version>`
and the default `~/.cache/vork-blender` folder. On Windows, `~` means
your user folder. Windows may report a file in use if you delete the
renderer sooner. Keep any files you need from a custom cache location.

An existing system installation stays in place.
