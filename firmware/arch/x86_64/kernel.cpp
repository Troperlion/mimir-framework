// The framework firmware uses the same tested PC runtime as Arcade. Identity
// settings are compile-time parameters; no second syscall implementation is
// maintained here.
#define BM_APPLICATION_PATH "/mimir/mimir"
#define BM_HOME_ENV "HOME=/mimir"
#define BM_IDENTITY_ENV "MIMIR_BAREMETAL=1"
#define BM_OS_NAME "MimirBareMetal"
#define BM_HOST_NAME "mimir"
#include "../../../examples/arcade/baremetal/runtime/kernel.cpp"
