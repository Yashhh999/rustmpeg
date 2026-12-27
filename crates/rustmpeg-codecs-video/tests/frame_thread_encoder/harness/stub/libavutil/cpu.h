/* Stub of libavutil/cpu.h for the frame_thread_encoder C oracle. */
#ifndef AVUTIL_CPU_H
#define AVUTIL_CPU_H

/* Fixed CPU count so the auto-thread-count path is deterministic. */
static inline int av_cpu_count(void) { return 4; }

#endif /* AVUTIL_CPU_H */
