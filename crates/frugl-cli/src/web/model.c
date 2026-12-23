/* What the page's module calls. The training step and the model that
 * predicts each have an arena of their own. web.h has the sizes and the
 * argument lists of this program. */
#include "predict.h"
#include "step.h"
#include "web.h"

#define EXPORT(name) __attribute__((export_name(#name))) name

static _Alignas(64) uint8_t train[STEP_ARENA_BYTES], reader[PREDICT_ARENA_BYTES];
static int32_t idx[BATCH * CONTEXT], tgt[BATCH * CONTEXT], pos[1];
static float mask[BATCH * CONTEXT];
/* For inputs that prediction does not need, such as the targets. */
static const int32_t zeros[BATCH * CONTEXT];
static const char id[] = ID;
/* With the params and the optimizer's state this is all that a step reads. */
static struct {
    uint64_t seed, steps;
} run;

/* Room for one packed block of each operand of the portable GEMM. Only one
 * caller has it at a time: a convolution may run a GEMM on what it holds. */
static int taken;

void *malloc(size_t bytes)
{
    static _Alignas(16) uint8_t block[sizeof(float) * (FRUGL_MC + FRUGL_COLS) * FRUGL_KC + 64];
    if (taken || bytes > sizeof block)
        return NULL;
    taken = 1;
    return block;
}

void free(void *p)
{
    if (p)
        taken = 0;
}

int EXPORT(batch)(void) { return BATCH; }
int EXPORT(context)(void) { return CONTEXT; }
int EXPORT(vocab)(void) { return VOCAB; }
int EXPORT(masked)(void) { return MASKED; }
int32_t *EXPORT(idx_ptr)(void) { return idx; }
int32_t *EXPORT(tgt_ptr)(void) { return tgt; }
float *EXPORT(mask_ptr)(void) { return mask; }
double EXPORT(steps)(void) { return (double)run.steps; }

void EXPORT(init)(uint64_t seed)
{
    run.seed = seed;
    run.steps = 0;
    step_create((step_model *)train, seed);
    predict_create_uninit((predict_model *)reader);
}

float EXPORT(step)(void)
{
    const void *const inputs[] = {STEP_INPUTS};
    run.steps++; /* the first step is number 1 */
    {
        const float scalars[] = {STEP_SCALARS, 0.0f};
        return step_step_v((step_model *)train, inputs, scalars);
    }
}

/* The scores after the first n tokens of idx, or NULL if one of them is not
 * a token of the model. */
const float *EXPORT(predict)(int n)
{
    predict_model *m = (predict_model *)reader;
    const void *const inputs[] = {PREDICT_INPUTS};
    const float scalars[] = {0.0f};
    int i;
    /* The params come first in both models. The rest is the cache. */
    for (i = 0; i < PREDICT_NUM_PERSISTENT; i++)
        if (i < PARAMS)
            memcpy(predict_persistent_data(m, i), step_persistent_data((step_model *)train, i),
                   predict_persistent[i].bytes);
        else
            memset(predict_persistent_data(m, i), 0, predict_persistent[i].bytes);
    pos[0] = n - 1;
    predict_step_v(m, inputs, scalars);
    if (predict_error(m) != FRUGL_OK)
        return NULL;
    return (const float *)predict_output(m, SCORES) + (n - 1) * SCORES_STRIDE * CLASSES;
}

/* The pieces of a saved model, in order: what program it is from, the run,
 * then the params and the optimizer's state. */
int EXPORT(pieces)(void) { return 2 + STEP_NUM_PERSISTENT; }

const void *EXPORT(piece)(int i)
{
    return i == 0 ? (const void *)id
         : i == 1 ? (const void *)&run
                  : step_persistent_data((step_model *)train, i - 2);
}

int EXPORT(piece_bytes)(int i)
{
    return i == 0 ? (int)sizeof id - 1 : i == 1 ? (int)sizeof run : (int)step_persistent[i - 2].bytes;
}
