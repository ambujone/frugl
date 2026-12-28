/* What the page's module calls in a build that only predicts, for a program
 * that reads columns. web.h has the columns and the names of this program. */
#include "predict.h"
#include "web.h"

#define EXPORT(name) __attribute__((export_name(#name))) name

static _Alignas(64) uint8_t reader[PREDICT_ARENA_BYTES];
COLUMNS

#include "block.h"

void EXPORT(init)(void) { predict_create_uninit((predict_model *)reader); }
void *EXPORT(param)(int i) { return predict_persistent_data((predict_model *)reader, i); }

void *EXPORT(column)(int i)
{
    void *const all[] = {INPUTS};
    return all[i];
}

/* What the model predicts, or NULL if a number of a column picks nothing. */
const void *EXPORT(predict)(void)
{
    predict_model *m = (predict_model *)reader;
    const void *const inputs[] = {INPUTS};
    const float scalars[] = {0.0f};
    predict_step_v(m, inputs, scalars);
    return predict_error(m) == FRUGL_OK ? predict_output(m, 0) : NULL;
}
