// A board without a validated storage driver must never report durable writes.
#include <stdint.h>
extern "C" uint32_t bm_disk_sectors() { return 0; }
extern "C" bool bm_disk_sector(uint32_t, void *, bool) { return false; }
extern "C" bool bm_disk_sync() { return false; }
