OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : { KEEP(*(.text.boot)) *(.text*) }
  .rodata : { *(.rodata*) }
  . = ALIGN(16);
  .data : { __global_pointer$ = . + 0x800; *(.sdata*) *(.data*) }
  . = ALIGN(16);
  .bss (NOLOAD) : { __bss_start = .; *(.sbss*) *(.bss*) *(COMMON) . = ALIGN(16); __bss_end = .; }
  kernel_end = .;
  ASSERT(kernel_end < 0x82000000, "Firmware state overlaps the native payload load address")
  . = ALIGN(16);
  .mimir_payload : {
    bm_payload_start = .;
    KEEP(*(.mimir_payload))
    bm_payload_end = .;
  }
  . = ALIGN(16);
  .mimir_archive : {
    bm_archive_start = .;
    KEEP(*(.mimir_archive))
    bm_archive_end = .;
  }
  /DISCARD/ : { *(.eh_frame*) *(.comment*) }
}
