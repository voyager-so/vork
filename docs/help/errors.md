EXIT CODES
0 success (including a closed stdout pipe)
2 usage
3 invalid scene/program
4 device, GPU memory, encoder, setup or uncategorized failure
5 filesystem I/O (including other stdout write failures)
A refused frame stops a 3D world sequence or any video render. A canvas
PNG/EXR sequence can skip refused frames (for example, a non-finite view result)
and write the other frames. It then exits nonzero, lists the refused frame
indices, and omits completion metadata.

If setup cannot open a GPU on Linux, it checks Vulkan ICD driver files and names
libraries that cannot load or expose Vulkan entry points. A GPU visible in
nvidia-smi can still have a broken ICD. Use VK_LOADER_DEBUG=error,warn vork setup
for loader details; see docs/REMOTE-GPU.md for headless NVIDIA driver discovery.
