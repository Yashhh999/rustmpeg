/*
 * executor.c C-harness oracle (FFmpeg release/9.1, libavcodec/executor.c).
 *
 * Compiled with msys2 ucrt64 gcc against the VERBATIM release/9.1
 * libavcodec/executor.c from the FFmpeg source tree:
 *
 *   gcc -O2 -I harness_include -I ffmpeg-src -I ffmpeg-src/libavcodec \
 *       executor_harness.c -o executor_harness.exe
 *
 * (harness_include/config.h forces HAVE_THREADS=1 / HAVE_PTHREADS=1 so the
 * real pthread path is used; the tree's own config.h is for w32threads.)
 *
 * libavutil/mem.h only *declares* av_malloc/av_mallocz/av_calloc/av_free;
 * this harness provides faithful stubs of the FFmpeg 9.1 semantics that
 * executor.c relies on (zeroed memory, av_malloc(0) -> 1-byte block,
 * av_calloc size overflow -> NULL). No other libavutil code is needed.
 *
 * The transcript printed on stdout is the oracle fixture: the Rust port
 * replays the identical scenarios and must produce it byte-for-byte.
 * Every line is deterministic: multithreaded scheduling order is not
 * observable, only API-guaranteed facts (counts, per-thread local-context
 * stability, exactly-once execution, "never on the submitting thread").
 */

#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

/* ---- faithful av_malloc/av_calloc/av_free stubs (see header comment) ---- */
void *av_malloc(size_t size)
{
    if (!size)
        size = 1; /* FFmpeg av_malloc(0) returns a 1-byte block */
    return calloc(1, size);
}
void *av_mallocz(size_t size) { return av_malloc(size); }
void *av_calloc(size_t nmemb, size_t size)
{
    if (size && nmemb > SIZE_MAX / size)
        return NULL;
    return av_mallocz(nmemb * size);
}
void av_free(void *ptr) { free(ptr); }

/* ---- the verbatim release/9.1 source under test ---- */
#include "libavcodec/executor.c"

/* ---- transcript ---- */
static char logbuf[1 << 20];
static size_t loglen;

static void tlog(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    loglen += vsnprintf(logbuf + loglen, sizeof(logbuf) - loglen, fmt, ap);
    va_end(ap);
}

/* ---- intrusive task: FFTask must be the first field (C embedding) ---- */
typedef struct MyTask {
    FFTask task;
    int id;
} MyTask;

static MyTask *mktask(int id, int prio)
{
    MyTask *t = malloc(sizeof(*t));
    memset(t, 0, sizeof(*t));
    t->task.priority = prio;
    t->id            = id;
    return t;
}

static int dummy_run(FFTask *t, void *lc, void *ud)
{
    (void)t;
    (void)lc;
    (void)ud;
    return 0;
}

/* ================= scenario 1: alloc validation ================= */
static void scenario_alloc(void)
{
    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data         = (void *)1;
    cb.run               = dummy_run;
    cb.priorities        = 1;
    cb.local_context_size = 0;

    tlog("alloc null_cb %d\n", ff_executor_alloc(NULL, 0) == NULL);

    FFTaskCallbacks cb2 = cb;
    cb2.user_data = NULL;
    tlog("alloc null_userdata %d\n", ff_executor_alloc(&cb2, 0) == NULL);

    FFTaskCallbacks cb3 = cb;
    cb3.run = NULL;
    tlog("alloc null_run %d\n", ff_executor_alloc(&cb3, 0) == NULL);

    FFTaskCallbacks cb4 = cb;
    cb4.priorities = 0;
    tlog("alloc zero_priorities %d\n", ff_executor_alloc(&cb4, 0) == NULL);

    FFExecutor *e = ff_executor_alloc(&cb, 0);
    tlog("alloc ok %d\n", e != NULL);
    ff_executor_free(&e);
    tlog("alloc freed_null %d\n", e == NULL);

    ff_executor_free(NULL); /* C: if (!executor) return; */
    FFExecutor *nul = NULL;
    ff_executor_free(&nul); /* C: if (!*executor) return; */
    tlog("alloc free_null_safe %d\n", nul == NULL);
}

/* ================= scenario 2: priority order / FIFO / wrap / recursion ================= */
typedef struct OrderCtx {
    FFExecutor *e;
    int order[64];
    int n;
} OrderCtx;

static int order_run(FFTask *ft, void *lc, void *ud)
{
    MyTask *t  = (MyTask *)ft;
    OrderCtx *c = (OrderCtx *)ud;
    (void)lc;
    c->order[c->n++] = t->id;
    if (t->id == 100) {
        /* Nested executes: the recursion guard must only enqueue; the outer
         * drain loop runs them after this callback returns. */
        ff_executor_execute(c->e, (FFTask *)mktask(101, 3));
        ff_executor_execute(c->e, (FFTask *)mktask(102, 0));
        ff_executor_execute(c->e, (FFTask *)mktask(103, 1));
        ff_executor_execute(c->e, (FFTask *)mktask(104, 7));    /* 7 % 4 = 3 */
        ff_executor_execute(c->e, (FFTask *)mktask(105, 4));    /* 4 % 4 = 0 */
        ff_executor_execute(c->e, (FFTask *)mktask(106, 1000)); /* 1000 % 4 = 0 */
        ff_executor_execute(c->e, NULL); /* wake: drains nothing here */
    }
    free(t);
    return 0;
}

static void scenario_order(void)
{
    OrderCtx c;
    memset(&c, 0, sizeof(c));
    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data          = &c;
    cb.local_context_size = 0;
    cb.priorities         = 4;
    cb.run                = order_run;

    FFExecutor *e = ff_executor_alloc(&cb, 0);
    c.e           = e;
    ff_executor_execute(e, (FFTask *)mktask(100, 1));
    /* Expected: 100, then q0:102,105,106 q1:103 q3:101,104 */
    tlog("order seq");
    for (int i = 0; i < c.n; i++)
        tlog("%s%d", i ? "," : " ", c.order[i]);
    tlog("\n");
    ff_executor_execute(e, NULL); /* empty drain: no-op */
    tlog("order null_execute_noop %d\n", c.n == 7);
    ff_executor_free(&e);
}

/* ================= scenario 3: local context persistence ================= */
static int lc_run(FFTask *ft, void *lc, void *ud)
{
    MyTask *t = (MyTask *)ft;
    int *size = (int *)ud;
    unsigned char *buf = lc;
    int seen = *size ? buf[0] : -1;
    tlog("lc id %d seen %d\n", t->id, seen);
    if (*size)
        buf[0] = (unsigned char)(t->id * 3 + 1);
    free(t);
    return 0;
}

static void scenario_lc(void)
{
    int size = 4;
    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data          = &size;
    cb.local_context_size = size;
    cb.priorities         = 1;
    cb.run                = lc_run;

    FFExecutor *e = ff_executor_alloc(&cb, 0);
    for (int i = 0; i < 4; i++)
        ff_executor_execute(e, (FFTask *)mktask(i, 0));
    ff_executor_free(&e);

    /* local_context_size = 0: av_calloc(1, 0) -> 1-byte block, alloc ok. */
    int zero = 0;
    FFTaskCallbacks cb0;
    memset(&cb0, 0, sizeof(cb0));
    cb0.user_data          = &zero;
    cb0.local_context_size = 0;
    cb0.priorities         = 1;
    cb0.run                = lc_run;
    FFExecutor *e0 = ff_executor_alloc(&cb0, 0);
    tlog("lc zero_size_alloc %d\n", e0 != NULL);
    if (e0) {
        ff_executor_execute(e0, (FFTask *)mktask(9, 0));
        ff_executor_free(&e0);
    }
}

/* ================= scenario 4: recursion guard markers ================= */
typedef struct RecCtx {
    FFExecutor *e;
} RecCtx;

static int rec_run(FFTask *ft, void *lc, void *ud)
{
    MyTask *t  = (MyTask *)ft;
    RecCtx *c  = (RecCtx *)ud;
    (void)lc;
    if (t->id == 0) {
        tlog("rec A-start\n");
        ff_executor_execute(c->e, (FFTask *)mktask(1, 0));
        tlog("rec A-end\n");
    } else {
        tlog("rec B\n");
    }
    free(t);
    return 0;
}

static void scenario_rec(void)
{
    RecCtx c;
    memset(&c, 0, sizeof(c));
    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data          = &c;
    cb.local_context_size = 0;
    cb.priorities         = 1;
    cb.run                = rec_run;

    FFExecutor *e = ff_executor_alloc(&cb, 0);
    c.e           = e;
    ff_executor_execute(e, (FFTask *)mktask(0, 0));
    /* Without the guard: A-start, B, A-end. With it: A-start, A-end, B. */
    ff_executor_free(&e);
}

/* ================= scenario 5: worker threads (deterministic facts) ================= */
typedef struct MtCtx {
    pthread_t main_thread;
    pthread_mutex_t lock;
    int total;
    int ran_on_main;
    int lc_stable;
    int all_once;
    unsigned char seen[64];
    int pending;
    pthread_cond_t done;
} MtCtx;

static int mt_run(FFTask *ft, void *lc, void *ud)
{
    MyTask *t  = (MyTask *)ft;
    MtCtx *c   = (MtCtx *)ud;
    static _Thread_local void *my_lc = NULL;

    pthread_mutex_lock(&c->lock);
    if (pthread_equal(pthread_self(), c->main_thread))
        c->ran_on_main++;
    if (my_lc == NULL)
        my_lc = lc;
    else if (my_lc != lc)
        c->lc_stable = 0;
    if (t->id >= 0 && t->id < 64) {
        if (c->seen[t->id])
            c->all_once = 0;
        c->seen[t->id] = 1;
    }
    c->total++;
    c->pending--;
    if (c->pending == 0)
        pthread_cond_signal(&c->done);
    pthread_mutex_unlock(&c->lock);
    free(t);
    return 0;
}

static void scenario_mt(void)
{
    MtCtx c;
    memset(&c, 0, sizeof(c));
    c.main_thread = pthread_self();
    c.lc_stable   = 1;
    c.all_once    = 1;
    pthread_mutex_init(&c.lock, NULL);
    pthread_cond_init(&c.done, NULL);

    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data          = &c;
    cb.local_context_size = 8;
    cb.priorities         = 2;
    cb.run                = mt_run;

    FFExecutor *e = ff_executor_alloc(&cb, 2);
    tlog("mt alloc %d\n", e != NULL);
    c.pending = 64;
    for (int i = 0; i < 64; i++)
        ff_executor_execute(e, (FFTask *)mktask(i, i % 2));

    pthread_mutex_lock(&c.lock);
    while (c.pending > 0)
        pthread_cond_wait(&c.done, &c.lock);
    pthread_mutex_unlock(&c.lock);

    tlog("mt total %d\n", c.total);
    tlog("mt ran_on_main %d\n", c.ran_on_main);
    tlog("mt lc_stable %d\n", c.lc_stable);
    tlog("mt all_once %d\n", c.all_once);
    ff_executor_free(&e); /* joins the workers */
    tlog("mt free_ok 1\n");
    pthread_mutex_destroy(&c.lock);
    pthread_cond_destroy(&c.done);
}

/* ================= scenario 6: negative thread_count ================= */
typedef struct NegCtx {
    int n;
} NegCtx;

static int neg_run(FFTask *ft, void *lc, void *ud)
{
    NegCtx *c = (NegCtx *)ud;
    (void)ft;
    (void)lc;
    c->n++;
    return 0;
}

static void scenario_neg(void)
{
    NegCtx c;
    memset(&c, 0, sizeof(c));
    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data          = &c;
    cb.local_context_size = 0;
    cb.priorities         = 1;
    cb.run                = neg_run;

    /* C: FFMAX(-3, 1) = 1 for the allocations; the spawn loop guard
     * (0 < -3) is false, so no workers spawn and e->thread_count stays 0:
     * the executor behaves single-threaded. */
    FFExecutor *e = ff_executor_alloc(&cb, -3);
    tlog("neg alloc %d\n", e != NULL);
    ff_executor_execute(e, (FFTask *)mktask(7, 0));
    tlog("neg ran %d\n", c.n);
    ff_executor_free(&e);
    tlog("neg free_ok 1\n");
}

/* ================= scenario 7: run return value is ignored ================= */
static int ret_run(FFTask *ft, void *lc, void *ud)
{
    int *n = (int *)ud;
    (void)ft;
    (void)lc;
    (*n)++;
    return 42; /* the executor must ignore the C int return */
}

static void scenario_retval(void)
{
    int n = 0;
    FFTaskCallbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.user_data          = &n;
    cb.local_context_size = 0;
    cb.priorities         = 1;
    cb.run                = ret_run;

    FFExecutor *e = ff_executor_alloc(&cb, 0);
    ff_executor_execute(e, (FFTask *)mktask(0, 0));
    ff_executor_execute(e, (FFTask *)mktask(1, 0));
    tlog("retval ignored %d\n", n == 2);
    ff_executor_free(&e);
}

/* ================= scenario 8: C ABI dump (x86-64) ================= */
static void scenario_abi(void)
{
    tlog("abi sizeof_FFTask %zu\n", sizeof(FFTask));
    tlog("abi sizeof_FFTaskCallbacks %zu\n", sizeof(FFTaskCallbacks));
    tlog("abi sizeof_Queue %zu\n", sizeof(Queue));
    tlog("abi sizeof_ThreadInfo %zu\n", sizeof(ThreadInfo));
    tlog("abi offsetof_FFTask_next %zu\n", offsetof(FFTask, next));
    tlog("abi offsetof_FFTask_priority %zu\n", offsetof(FFTask, priority));
    tlog("abi offsetof_FFTaskCallbacks_user_data %zu\n", offsetof(FFTaskCallbacks, user_data));
    tlog("abi offsetof_FFTaskCallbacks_local_context_size %zu\n", offsetof(FFTaskCallbacks, local_context_size));
    tlog("abi offsetof_FFTaskCallbacks_priorities %zu\n", offsetof(FFTaskCallbacks, priorities));
    tlog("abi offsetof_FFTaskCallbacks_run %zu\n", offsetof(FFTaskCallbacks, run));
    tlog("abi offsetof_ThreadInfo_e %zu\n", offsetof(ThreadInfo, e));
    tlog("abi offsetof_ThreadInfo_thread %zu\n", offsetof(ThreadInfo, thread));
    tlog("abi offsetof_Queue_head %zu\n", offsetof(Queue, head));
    tlog("abi offsetof_Queue_tail %zu\n", offsetof(Queue, tail));
}

int main(void)
{
#ifdef _WIN32
    /* LF-only transcript: the fixture is the raw stdout bytes, identical on
     * every platform (Windows text mode would otherwise translate \n -> \r\n). */
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    tlog("harness executor.c release/9.1 HAVE_THREADS=1\n");
    scenario_abi();
    scenario_alloc();
    scenario_order();
    scenario_lc();
    scenario_rec();
    scenario_mt();
    scenario_neg();
    scenario_retval();
    fputs(logbuf, stdout);
    return 0;
}
