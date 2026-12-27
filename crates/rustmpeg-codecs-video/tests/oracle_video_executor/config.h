/* Minimal config.h for the executor.c C-harness oracle.
 *
 * The FFmpeg source tree at ../ffmpeg-src was configured for Windows
 * (HAVE_W32THREADS), but the harness is compiled with msys2 ucrt64 gcc which
 * has real POSIX pthreads. We therefore force the pthread path. Only the
 * macros that libavutil/{thread,mem,attributes,error}.h actually consult are
 * defined; everything else is guarded by #ifdef in those headers. */
#ifndef CONFIG_H
#define CONFIG_H

#define HAVE_THREADS 1
#define HAVE_PTHREADS 1
#define HAVE_W32THREADS 0
#define HAVE_OS2THREADS 0

/* thread.h: skip the sys/prctl.h / pthread_np.h branches. */
#define HAVE_PRCTL 0
#define HAVE_PTHREAD_SETNAME_NP 0
#define HAVE_PTHREAD_SET_NAME_NP 0
#define HAVE_PTHREAD_NP_H 0

#endif /* CONFIG_H */
