/* Runs an AVR ELF in simavr (ATmega328P @ 16 MHz) until it sleeps; prints the elapsed CPU cycles. */
#include <stdio.h>
#include <string.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>

int main(int argc, char **argv) {
  elf_firmware_t f;
  memset(&f, 0, sizeof f);
  if (argc < 2 || elf_read_firmware(argv[1], &f)) { fprintf(stderr, "cannot read ELF\n"); return 2; }
  strcpy(f.mmcu, "atmega328p");
  f.frequency = 16000000;
  avr_t *a = avr_make_mcu_by_name("atmega328p");
  if (!a) return 3;
  avr_init(a);
  avr_load_firmware(a, &f);
  a->log = 0;
  for (long guard = 0; guard < 2000000000L; guard++) {
    int st = avr_run(a);
    if (st == cpu_Crashed) return 5;
    if (st == cpu_Done || a->state == cpu_Sleeping) { printf("%llu\n", (unsigned long long)a->cycle); return 0; }
  }
  return 4;
}
