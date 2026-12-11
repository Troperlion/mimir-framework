ENTRY(_start)
SECTIONS {
    . = DEFINED(BM_FIRMWARE_LOAD) ? BM_FIRMWARE_LOAD : 0x40080000;
    .text : { KEEP(*(.text.boot)) *(.text*) }
    .vectors ALIGN(2048) : { KEEP(*(.vectors)) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss ALIGN(4096) (NOLOAD) : {
        __bss_start = .;
        *(COMMON) *(.bss*)
        . = ALIGN(16);
        __bss_end = .;
    }
    kernel_state_end = .;
    .payload ALIGN(4096) : {
        bm_payload_start = .;
        KEEP(*(.mimir_payload))
        bm_payload_end = .;
    }
    .archive ALIGN(4096) : {
        bm_archive_start = .;
        KEEP(*(.mimir_archive))
        bm_archive_end = .;
    }
    ASSERT(kernel_state_end < (DEFINED(BM_APPLICATION_LOAD) ? BM_APPLICATION_LOAD : 0x41000000), "AArch64 firmware overlaps the application arena")
    /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.note*) }
}
