/*
 * Copyright 2026 Synaptics
 *
 * Licensed under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#pragma once
/*
 * macOS host shim for <elf.h>: the kernel's UAPI ELF definitions, plus the glibc <elf.h>
 * constants that scripts/mod (modpost) uses. Values are the ELF ABI ones.
 */
#include <stdint.h>
#include <linux/elf.h>

#define SHN_XINDEX            0xffff
#define SHT_SYMTAB_SHNDX      18
#define STT_LOPROC            13
#define STT_SPARC_REGISTER    13

/* linux/elf.h defines these through ELF_ST_BIND/TYPE, which modpost.h redefines back to them. */
#undef ELF32_ST_BIND
#define ELF32_ST_BIND(val)    (((unsigned char)(val)) >> 4)
#undef ELF32_ST_TYPE
#define ELF32_ST_TYPE(val)    ((val) & 0xf)
#undef ELF64_ST_BIND
#define ELF64_ST_BIND(val)    (((unsigned char)(val)) >> 4)
#undef ELF64_ST_TYPE
#define ELF64_ST_TYPE(val)    ((val) & 0xf)

#define R_386_32              1
#define R_386_PC32            2

#define R_ARM_PC24            1
#define R_ARM_ABS32           2
#define R_ARM_REL32           3
#define R_ARM_THM_PC22        10
#define R_ARM_CALL            28
#define R_ARM_JUMP24          29
#define R_ARM_THM_JUMP24      30
#define R_ARM_MOVW_ABS_NC     43
#define R_ARM_MOVT_ABS        44
#define R_ARM_THM_MOVW_ABS_NC 47
#define R_ARM_THM_MOVT_ABS    48
#define R_ARM_THM_JUMP19      51

#define R_MIPS_32             2
#define R_MIPS_26             4
#define R_MIPS_LO16           6
