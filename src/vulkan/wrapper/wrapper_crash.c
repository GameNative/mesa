/* WRAPPER_DIAG crash aid: on SIGSEGV/SIGBUS, log the faulting address, the
 * wrapper call in progress on that thread and the module holding the PC, then
 * hand the signal to the previous handler. Wine owns these signals and takes
 * benign faults all the time, so faults outside a wrapper call and outside
 * the wrapper and driver pass through silently. */

#include "wrapper_private.h"
#include "wrapper_log.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/uio.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
#include <unistd.h>

#define WRAPPER_CRASH_MAX_MODULES 512

struct wrapper_crash_module {
   uintptr_t start, end;
   char name[96];
};

static struct wrapper_crash_module crash_modules[WRAPPER_CRASH_MAX_MODULES];
static unsigned crash_module_count;
static int crash_wrapper_module = -1, crash_driver_module = -1;
static uintptr_t crash_driver_probe;
static struct sigaction crash_old_segv, crash_old_bus;
static pthread_key_t crash_call_key;
static bool crash_key_ok;
bool wrapper_crash_on;
static __thread char crash_detail[256];

/* Names the current call with formatted detail, kept in a per-thread buffer
 * the handler only reads through the marker pointer. */
void
wrapper_call_detail(const char *fmt, ...)
{
   if (!wrapper_crash_on || !crash_key_ok)
      return;
   va_list args;
   va_start(args, fmt);
   vsnprintf(crash_detail, sizeof(crash_detail), fmt, args);
   va_end(args);
   pthread_setspecific(crash_call_key, crash_detail);
}

__attribute__((constructor)) static void
wrapper_crash_key_init(void)
{
   crash_key_ok = pthread_key_create(&crash_call_key, NULL) == 0;
}

const char *
wrapper_call_enter(const char *name)
{
   if (!wrapper_crash_on || !crash_key_ok)
      return NULL;
   const char *prev = pthread_getspecific(crash_call_key);
   pthread_setspecific(crash_call_key, name);
   return prev;
}

void
wrapper_call_leave(const char **prev)
{
   if (wrapper_crash_on && crash_key_ok)
      pthread_setspecific(crash_call_key, *prev);
}

void
wrapper_call_phase(const char *name)
{
   if (wrapper_crash_on && crash_key_ok)
      pthread_setspecific(crash_call_key, name);
}

static int
crash_collect_module(struct dl_phdr_info *info, size_t size, void *data)
{
   (void)size;
   (void)data;
   if (crash_module_count >= WRAPPER_CRASH_MAX_MODULES)
      return 1;
   uintptr_t lo = UINTPTR_MAX, hi = 0;
   for (unsigned i = 0; i < info->dlpi_phnum; i++) {
      const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
      if (ph->p_type != PT_LOAD)
         continue;
      lo = MIN2(lo, info->dlpi_addr + ph->p_vaddr);
      hi = MAX2(hi, info->dlpi_addr + ph->p_vaddr + ph->p_memsz);
   }
   if (lo >= hi)
      return 0;
   struct wrapper_crash_module *m = &crash_modules[crash_module_count];
   m->start = lo;
   m->end = hi;
   const char *name = info->dlpi_name ? info->dlpi_name : "";
   const char *base = strrchr(name, '/');
   snprintf(m->name, sizeof(m->name), "%s", base ? base + 1 : name);
   uintptr_t self = (uintptr_t)&wrapper_call_enter;
   if (self >= lo && self < hi)
      crash_wrapper_module = crash_module_count;
   if (crash_driver_probe >= lo && crash_driver_probe < hi)
      crash_driver_module = crash_module_count;
   crash_module_count++;
   return 0;
}

static int
crash_find_module(uintptr_t addr)
{
   for (unsigned i = 0; i < crash_module_count; i++)
      if (addr >= crash_modules[i].start && addr < crash_modules[i].end)
         return i;
   return -1;
}

static void
crash_put(char **p, char *end, const char *s)
{
   while (*s && *p < end)
      *(*p)++ = *s++;
}

static void
crash_put_hex(char **p, char *end, uintptr_t v)
{
   char digits[2 + 2 * sizeof(v) + 1];
   int n = sizeof(digits) - 1;
   digits[n] = 0;
   do {
      digits[--n] = "0123456789abcdef"[v & 0xf];
      v >>= 4;
   } while (v && n > 2);
   digits[--n] = 'x';
   digits[--n] = '0';
   crash_put(p, end, &digits[n]);
}

static void
crash_put_location(char **p, char *end, const char *label, uintptr_t addr)
{
   crash_put(p, end, label);
   crash_put_hex(p, end, addr);
   int m = crash_find_module(addr);
   if (m < 0) {
      crash_put(p, end, " (no module known at device creation)");
      return;
   }
   crash_put(p, end, " (");
   crash_put(p, end, crash_modules[m].name);
   crash_put(p, end, "+");
   crash_put_hex(p, end, addr - crash_modules[m].start);
   crash_put(p, end, m == crash_wrapper_module ? ", wrapper" :
                     m == crash_driver_module ? ", driver" : "");
   crash_put(p, end, ")");
}

static void
crash_chain(int sig, siginfo_t *info, void *uc)
{
   const struct sigaction *old = sig == SIGBUS ? &crash_old_bus : &crash_old_segv;
   if (old->sa_flags & SA_SIGINFO) {
      if (old->sa_sigaction) {
         old->sa_sigaction(sig, info, uc);
         return;
      }
   } else if (old->sa_handler == SIG_IGN) {
      return;
   } else if (old->sa_handler != SIG_DFL) {
      old->sa_handler(sig);
      return;
   }
   /* No previous handler: re-raise with the default action. */
   signal(sig, SIG_DFL);
   raise(sig);
}

/* To stderr, and to the original stderr when WRAPPER_DIAG moved stderr into
 * its file, so the fault line reaches the normal log either way. */
static void
crash_write(const char *buf, size_t len)
{
   ssize_t r = write(STDERR_FILENO, buf, len);
   if (wrapper_log_saved_stderr >= 0)
      r = write(wrapper_log_saved_stderr, buf, len);
   (void)r;
}

/* Frame-record walk after the main line is out. Records are read through
 * process_vm_readv so a clobbered frame pointer ends the walk with EFAULT
 * instead of faulting inside the handler. */
static void
crash_write_frames(uintptr_t fp)
{
   for (unsigned i = 0; i < 16 && fp && !(fp & 0xf); i++) {
      uintptr_t frame[2];
      struct iovec local = { frame, sizeof(frame) };
      struct iovec remote = { (void *)fp, sizeof(frame) };
      if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != (ssize_t)sizeof(frame) ||
          !frame[1])
         return;
      char buf[256], *p = buf, *end = buf + sizeof(buf) - 1;
      crash_put_location(&p, end, "[WRAPPER_DIAG]   frame ", frame[1]);
      *p++ = '\n';
      crash_write(buf, p - buf);
      if (frame[0] <= fp)
         return;
      fp = frame[0];
   }
}

static void
crash_handler(int sig, siginfo_t *info, void *ucontext)
{
   int saved_errno = errno;
   const char *call = crash_key_ok ? pthread_getspecific(crash_call_key) : NULL;
   uintptr_t pc = 0, lr = 0, fp = 0;
#if defined(__aarch64__)
   ucontext_t *uc = ucontext;
   pc = uc->uc_mcontext.pc;
   lr = uc->uc_mcontext.regs[30];
   fp = uc->uc_mcontext.regs[29];
#elif defined(__x86_64__)
   ucontext_t *uc = ucontext;
   pc = uc->uc_mcontext.gregs[REG_RIP];
#endif
   int m = crash_find_module(pc);
   if (call || (m >= 0 && (m == crash_wrapper_module || m == crash_driver_module))) {
      char buf[512], *p = buf, *end = buf + sizeof(buf) - 1;
      crash_put(&p, end, "[WRAPPER_DIAG] ");
      crash_put(&p, end, sig == SIGBUS ? "SIGBUS" : "SIGSEGV");
      crash_put(&p, end, " at ");
      crash_put_hex(&p, end, (uintptr_t)info->si_addr);
      crash_put(&p, end, " during ");
      crash_put(&p, end, call ? call : "no wrapper call");
      crash_put_location(&p, end, ", pc ", pc);
      if (lr)
         crash_put_location(&p, end, ", lr ", lr);
      *p++ = '\n';
      crash_write(buf, p - buf);
      crash_write_frames(fp);
   }
   errno = saved_errno;
   crash_chain(sig, info, ucontext);
}

void
wrapper_crash_handler_install(const void *driver_function)
{
   static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
   static bool installed;

   const char *diag = getenv("WRAPPER_DIAG");
   if (!diag || !atoi(diag))
      return;
   pthread_mutex_lock(&lock);
   if (!installed) {
      crash_driver_probe = (uintptr_t)driver_function;
      dl_iterate_phdr(crash_collect_module, NULL);
      /* Keep the previous mask and flags so the chained handler runs as
       * it was installed to. */
      struct sigaction segv = {0}, bus = {0};
      if (sigaction(SIGSEGV, NULL, &crash_old_segv) == 0 &&
          sigaction(SIGBUS, NULL, &crash_old_bus) == 0) {
         segv.sa_mask = crash_old_segv.sa_mask;
         segv.sa_flags = (crash_old_segv.sa_flags & ~SA_RESETHAND) | SA_SIGINFO | SA_ONSTACK;
         segv.sa_sigaction = crash_handler;
         bus.sa_mask = crash_old_bus.sa_mask;
         bus.sa_flags = (crash_old_bus.sa_flags & ~SA_RESETHAND) | SA_SIGINFO | SA_ONSTACK;
         bus.sa_sigaction = crash_handler;
      }
      if (segv.sa_sigaction && sigaction(SIGSEGV, &segv, NULL) == 0 &&
          sigaction(SIGBUS, &bus, NULL) == 0) {
         installed = true;
         wrapper_crash_on = true;
         WRAPPER_LOG(info, "Crash aid installed: %u modules, driver %s",
                     crash_module_count,
                     crash_driver_module >= 0 ? crash_modules[crash_driver_module].name
                                              : "not found");
      }
   }
   pthread_mutex_unlock(&lock);
}
