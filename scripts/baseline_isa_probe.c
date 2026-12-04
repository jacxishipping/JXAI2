/* Qualification-only subprocess probe; never linked into the Rust SDK.
 * Require CPUID without AVX/AVX2/AVX-512 and a real SIGILL on a YMM instruction.
 * The instruction is deliberately isolated in a child; the parent verifies it.
 */
#include <cpuid.h>
#include <signal.h>
#include <stdio.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 1;
    int avx = (c >> 28) & 1;
    int fma = (c >> 12) & 1;
    a = b = c = d = 0;
    __get_cpuid_count(7, 0, &a, &b, &c, &d);
    int avx2 = (b >> 5) & 1;
    int avx512f = (b >> 16) & 1;
    if (avx || fma || avx2 || avx512f) return 2;
    pid_t child = fork();
    if (child < 0) return 3;
    if (child == 0) {
        /* vxorps ymm0,ymm0,ymm0: YMM state/AVX must be unusable. */
        __asm__ volatile (".byte 0xc5, 0xfc, 0x57, 0xc0");
        _exit(0);
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child) return 4;
    if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGILL) return 5;
    puts("{\"avx\":false,\"fma\":false,\"avx2\":false,\"avx512f\":false,\"avx_child_sigill\":true}");
    return 0;
}
