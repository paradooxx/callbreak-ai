#ifndef CALLBREAK_VEC_ENV_H
#define CALLBREAK_VEC_ENV_H

#include "../core/callbreak.h"
#include "encoder.h"

#include <stdint.h>

#ifdef _WIN32
#define CB_API __declspec(dllexport)
#else
#define CB_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VecCallbreakEnv VecCallbreakEnv;

/* Create N parallel Callbreak environments processed by num_threads CPU workers. */
CB_API VecCallbreakEnv *cb_vec_create(int num_envs, int num_threads, uint64_t seed);
CB_API void cb_vec_destroy(VecCallbreakEnv *env);

/* Reset all N environments to fresh 1-round deals starting at global_round_base + i. */
CB_API void cb_vec_reset_all(VecCallbreakEnv *env, int global_round_base);

/* Advance opponents using built-in RandomBot until each env reaches seat 0 (learner) or round over.
   Writes observations [N * CB_OBS_DIM], masks [N * CB_ACTION_DIM], and done flags [N].
   Returns count of environments that are NOT done yet. */
CB_API int cb_vec_prepare_learner_or_random(VecCallbreakEnv *env,
                                            float *out_obs,
                                            uint8_t *out_mask,
                                            uint8_t *out_done);

/* Fetch current turn inputs across all N environments without auto-stepping opponents (for SelfPlay on GPU).
   out_active_seat[i] = current_player (0..3) or -1 if round is done.
   out_obs [N * CB_OBS_DIM], out_mask [N * CB_ACTION_DIM].
   Returns count of environments that are NOT done yet. */
CB_API int cb_vec_get_inputs(VecCallbreakEnv *env,
                             float *out_obs,
                             uint8_t *out_mask,
                             int32_t *out_active_seat);

/* Apply chosen actions [N] (0..7 bid, 8..59 card) to all active environments.
   Returns number of illegal moves encountered (0 on normal execution). */
CB_API int cb_vec_step_actions(VecCallbreakEnv *env, const int32_t *actions);

/* Read end-of-round results for seat 0 across all N environments:
   out_rewards[i] = (score[0] - mean(opp)) / 10.0f
   out_scores[i]  = raw round score for seat 0
   out_wins[i]    = 1 if seat 0 had highest round score else 0
   out_bids[i]    = seat 0 bid (1..8)
   out_tricks[i]  = seat 0 tricks won (0..13) */
CB_API void cb_vec_get_results(const VecCallbreakEnv *env,
                               float *out_rewards,
                               float *out_scores,
                               uint8_t *out_wins,
                               int32_t *out_bids,
                               int32_t *out_tricks);

CB_API int cb_vec_obs_dim(void);
CB_API int cb_vec_action_dim(void);

#ifdef __cplusplus
}
#endif

#endif /* CALLBREAK_VEC_ENV_H */
