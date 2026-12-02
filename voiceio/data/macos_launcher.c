/*
 * voiceio.app's executable: the program that macOS privacy permissions
 * (Accessibility, Input Monitoring, Microphone) are granted to.
 *
 *     voiceio PROGRAM [ARG...]
 *
 * macOS checks a permission against the process responsible for the caller.
 * A process that launchd starts is responsible for itself, and the children
 * it spawns stay attributed to it, the way a terminal's do. So the launcher
 * runs PROGRAM as its child and stays its parent: voiceio, a Python script,
 * then uses this app's grants. They survive Python and voiceio upgrades
 * because this file, and so the app's code signature, does not change.
 * (voiceio.macos_launcher builds the app and explains what resets a grant.)
 *
 * The launcher must stay alive: an exec would make PROGRAM the responsible
 * code. Signals that stop the service are forwarded to the child, and the
 * launcher exits the way the child did.
 */
#include <dlfcn.h>
#include <errno.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#define DISCLAIMED "VOICEIO_LAUNCHER_DISCLAIMED"

static volatile pid_t child;

static void forward(int sig)
{
    if (child > 0)
        kill(child, sig);
}

/*
 * Started from a terminal (as `voiceio doctor` does to check this app's
 * permissions), the launcher is attributed to the terminal. Re-execute it
 * as its own responsible process. Under launchd it already is one.
 *
 * Both functions are private API in libSystem, stable since macOS 10.14;
 * looked up at run time so that the launcher still works without them.
 */
static void own_responsibility(char *argv[])
{
    typedef pid_t (*responsible_fn)(pid_t);
    typedef int (*disclaim_fn)(posix_spawnattr_t *, int);

    if (getenv(DISCLAIMED)) {          /* the re-executed launcher */
        unsetenv(DISCLAIMED);
        return;
    }
    responsible_fn responsible =
        (responsible_fn)dlsym(RTLD_DEFAULT, "responsibility_get_pid_responsible_for_pid");
    disclaim_fn disclaim =
        (disclaim_fn)dlsym(RTLD_DEFAULT, "responsibility_spawnattrs_setdisclaim");
    if (!responsible || !disclaim || responsible(getpid()) == getpid())
        return;

    char self[4096];
    uint32_t size = sizeof self;
    if (_NSGetExecutablePath(self, &size) != 0)
        return;
    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr) != 0)
        return;
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETEXEC);
    disclaim(&attr, 1);
    setenv(DISCLAIMED, "1", 1);
    posix_spawn(NULL, self, NULL, &attr, argv, environ);   /* returns only on failure */
    unsetenv(DISCLAIMED);
    posix_spawnattr_destroy(&attr);
}

int main(int argc, char *argv[])
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s PROGRAM [ARG...]\n", argv[0]);
        return 64;                     /* EX_USAGE */
    }
    own_responsibility(argv);

    /* Hold the forwarded signals until the child exists, so none is lost. */
    sigset_t forwarded, old;
    sigemptyset(&forwarded);
    sigaddset(&forwarded, SIGTERM);
    sigaddset(&forwarded, SIGINT);
    sigprocmask(SIG_BLOCK, &forwarded, &old);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = forward;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setsigmask(&attr, &old);     /* the child starts unblocked */
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK);
    pid_t pid;
    int err = posix_spawn(&pid, argv[1], NULL, &attr, &argv[1], environ);
    posix_spawnattr_destroy(&attr);
    if (err != 0) {
        fprintf(stderr, "voiceio.app: cannot run %s: %s\n", argv[1], strerror(err));
        return 127;
    }
    child = pid;
    sigprocmask(SIG_SETMASK, &old, NULL);

    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            perror("voiceio.app: waitpid");
            return 1;
        }
    }
    if (WIFEXITED(status))
        return WEXITSTATUS(status);

    /* Die of the child's signal: launchd restarts the agent only after a
     * crash (KeepAlive Crashed), and an exit code would hide one. */
    int sig = WTERMSIG(status);
    signal(sig, SIG_DFL);
    sigset_t only;
    sigemptyset(&only);
    sigaddset(&only, sig);
    sigprocmask(SIG_UNBLOCK, &only, NULL);
    raise(sig);
    return 128 + sig;
}
