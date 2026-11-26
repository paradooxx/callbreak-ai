#ifndef CALLBREAK_AGENT_H
#define CALLBREAK_AGENT_H

#include "../core/callbreak.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CallbreakAgent CallbreakAgent;

struct CallbreakAgent {
    const char *name;
    uint64_t rng_state;
    void *user_data;

    /* Select a valid bid from legal_mask (bits 1..8). */
    int (*choose_bid)(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask);

    /* Select a valid card index [0..51] from legal_mask. */
    int (*choose_card)(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask);
};

/* Initialize a random bot agent with zero heap allocations. */
void cb_random_bot_init(CallbreakAgent *agent, const char *name, uint64_t seed);

/* Initialize a trained neural-network agent from a binary weights file.
   Enables PIMC determinized search (default 16 rollouts per decision).
   Returns false if the file cannot be loaded or memory allocation fails. */
bool cb_nn_bot_init(CallbreakAgent *agent, const char *name, const char *weights_path);

/* Configure PIMC determinization count (0 or 1 = fast raw policy argmax). */
void cb_nn_bot_set_determinizations(CallbreakAgent *agent, int num_determinizations);

/* Free resources owned by a neural-network agent. */
void cb_nn_bot_free(CallbreakAgent *agent);

#ifdef __cplusplus
}
#endif

#endif /* CALLBREAK_AGENT_H */
