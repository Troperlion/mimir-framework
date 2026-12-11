ENTRY(_start)
SECTIONS {
  . = 0x100000;
  .multiboot : { KEEP(*(.multiboot)) }
  .text : { *(.text.boot) *(.text*) }
  .rodata : { *(.rodata*) }
  .data : { *(.data*) }
  .bss : { __bss_start = .; *(COMMON) *(.bss*) __bss_end = .; }
  kernel_end = .;
  /DISCARD/ : { *(.eh_frame*) *(.comment*) }
}
