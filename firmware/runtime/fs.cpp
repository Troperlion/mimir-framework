// Reuse the same checkpoint filesystem and durability rules on all boards.
#define BM_FS_PORTABLE_DISK 1
#define BM_APPLICATION_PATH "/mimir/mimir"
#include "../../examples/arcade/baremetal/runtime/fs.cpp"
