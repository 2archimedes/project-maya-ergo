# amdgpu: the KFD system memory limit (no_system_mem_limit) - gpubox

## What it is

The amdgpu driver (KFD, the ROCm compute side) counts every host allocation a GPU process makes visible to the GPU
(hipHostMalloc / cudaHostAlloc pinned memory, hipHostRegister, userptr) plus some per-allocation overhead, and
refuses new ones past a ceiling of about all of RAM (gpubox: 93488 MB of 94 GB).  maya-ergo's pinned expert pool
hit it at 63 GB (Dec 14 2026): 63 GB of pool + about 27 GB of maya's other GPU-visible host memory = 90 GB counted.
A standalone pin probe (nothing else allocated) reached 84 GB.  RAM itself was free (89 GB available at the time).

## Check

    cat /sys/module/amdgpu/parameters/no_system_mem_limit    # N = limit on (the default), Y = off
    cat /sys/kernel/debug/kfd/mem_limit                       # "System mem used X out of Y" (root, debugfs)

## Change it live (no reload, no reboot; the parameter is writable, 0644)

    echo Y > /sys/module/amdgpu/parameters/no_system_mem_limit   # limit off (for the big pinned pools)
    echo N > /sys/module/amdgpu/parameters/no_system_mem_limit   # back to the default

It takes effect for the next allocation; it does not survive a reboot or a driver reload (back to N).

## Make it persistent (NOT done - only if wanted)

    echo "options amdgpu no_system_mem_limit=1" > /etc/modprobe.d/amdgpu-memlimit.conf
    update-initramfs -u      # amdgpu is in the initramfs
    # undo: remove /etc/modprobe.d/amdgpu-memlimit.conf, update-initramfs -u, reboot

## State on gpubox

- 2026-12-14 14:10: set to Y live (for the maya-ergo 75-85 GB pool tests).  Reverts to N on reboot.
- 2026-12-14 16:05: tests done - past the limit the GPUs hang (below); to be set back to N.

## Risk with it off

Nothing stops pinned memory from taking all RAM: pinned pages cannot be swapped or reclaimed, so an oversized pool
can starve the system (gpubox has no swap) - the OOM killer may pick the wrong process or the box may stall.  The
maya-ergo run scripts (cl-scripts ergo-maya/runhj6.sh) stop the container when MemAvailable < 1 GB or memory PSI
stays high; MAYA_ERGO_HEAD_GB keeps RAM headroom out of the pool.  Set it back to N for unattended production use
unless the pool size is known to be safe.

## Result (2026-12-14): past the limit the GPUs hang - keep it ON (N)

With the limit off, maya-ergo pinned more (71 GB and 79 GB pools; the counter then read 98 GB "used" of 93.5 GB), but
the first prompt never produced a token: all GPUs at 0 %, maya's main thread spinning (busy-wait on a stream sync),
no thread blocked in the kernel, 17 GB RAM still available, nothing in dmesg.  The pinning past the limit succeeds
but the GPU copies from that memory never complete (kernel 7.0.0-44, this amdgpu).  A pool within the limit (63 GB)
runs normally.  So `no_system_mem_limit=Y` gives no usable extra pool on gpubox; the way to a bigger pool is to
shrink maya's other GPU-visible host memory (about 27 GB counted besides the pool) or add RAM (two empty DIMM slots
on CPU 1 - the limit scales with RAM).
