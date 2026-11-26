#include "vec_env.h"
#include "../agents/agent.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#define MAX_VEC_THREADS 16

typedef enum {
    JOB_NONE = 0,
    JOB_RESET = 1,
    JOB_PREPARE_RANDOM = 2,
    JOB_GET_INPUTS = 3,
    JOB_STEP_ACTIONS = 4
} VecJobKind;

typedef struct {
    VecCallbreakEnv *env;
    int worker_id;
} VecWorkerArg;

struct VecCallbreakEnv {
    int num_envs;
    int num_threads;
    uint64_t seed;

    CallbreakState *states;
    CallbreakAgent *random_bots; /* [num_envs * CB_NUM_PLAYERS] */

    /* Shared job state for persistent thread pool */
    VecJobKind job_kind;
    int global_round_base;
    float *out_obs;
    uint8_t *out_mask;
    uint8_t *out_done;
    int32_t *out_active_seat;
    const int32_t *in_actions;
    int per_worker_count[MAX_VEC_THREADS];

    /* Persistent worker synchronization */
    int workers_total; /* num_threads - 1 */
    uint64_t generation;
    int completed_workers;
    bool shutdown;
    VecWorkerArg worker_args[MAX_VEC_THREADS];

#ifdef _WIN32
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
    HANDLE threads[MAX_VEC_THREADS];
#else
    pthread_mutex_t mtx;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t threads[MAX_VEC_THREADS];
#endif
};

static void run_worker_slice(VecCallbreakEnv *env, int worker_id) {
    int n = env->num_envs;
    int t = env->num_threads;
    int base = n / t;
    int rem = n % t;
    int start = worker_id * base + (worker_id < rem ? worker_id : rem);
    int count = base + (worker_id < rem ? 1 : 0);
    int end = start + count;

    int local_acc = 0;

    if (env->job_kind == JOB_RESET) {
        for (int i = start; i < end; ++i) {
            int global_round = env->global_round_base + i;
            uint64_t rseed = env->seed ^ (UINT64_C(0xBF58476D1CE4E5B9) * (uint64_t)(global_round + 1));
            cb_init_match(&env->states[i], 1, rseed);
            env->states[i].dealer = ((global_round >= 0 ? global_round : 0)) % CB_NUM_PLAYERS;
            cb_start_round(&env->states[i]);
        }
    } else if (env->job_kind == JOB_PREPARE_RANDOM) {
        for (int i = start; i < end; ++i) {
            CallbreakState *st = &env->states[i];
            while (st->phase == CB_PHASE_BIDDING || st->phase == CB_PHASE_PLAYING) {
                int p = st->current_player;
                if (p == 0) {
                    break;
                }
                CallbreakAgent *bot = &env->random_bots[i * CB_NUM_PLAYERS + p];
                if (st->phase == CB_PHASE_BIDDING) {
                    int bid = bot->choose_bid(bot, st, cb_get_legal_bids(st));
                    cb_apply_bid(st, bid);
                } else {
                    int card = bot->choose_card(bot, st, cb_get_legal_moves(st));
                    cb_apply_card(st, card);
                }
            }

            if (st->phase == CB_PHASE_BIDDING || st->phase == CB_PHASE_PLAYING) {
                env->out_done[i] = 0;
                cb_encode_obs(st, 0, &env->out_obs[(size_t)i * CB_OBS_DIM]);
                cb_encode_legal_mask(st, &env->out_mask[(size_t)i * CB_ACTION_DIM]);
                local_acc++;
            } else {
                env->out_done[i] = 1;
                memset(&env->out_mask[(size_t)i * CB_ACTION_DIM], 0, CB_ACTION_DIM);
            }
        }
    } else if (env->job_kind == JOB_GET_INPUTS) {
        for (int i = start; i < end; ++i) {
            const CallbreakState *st = &env->states[i];
            if (st->phase == CB_PHASE_BIDDING || st->phase == CB_PHASE_PLAYING) {
                int p = st->current_player;
                env->out_active_seat[i] = (int32_t)p;
                cb_encode_obs(st, p, &env->out_obs[(size_t)i * CB_OBS_DIM]);
                cb_encode_legal_mask(st, &env->out_mask[(size_t)i * CB_ACTION_DIM]);
                local_acc++;
            } else {
                env->out_active_seat[i] = -1;
                memset(&env->out_mask[(size_t)i * CB_ACTION_DIM], 0, CB_ACTION_DIM);
            }
        }
    } else if (env->job_kind == JOB_STEP_ACTIONS) {
        for (int i = start; i < end; ++i) {
            CallbreakState *st = &env->states[i];
            if (st->phase == CB_PHASE_BIDDING) {
                if (!cb_apply_bid(st, cb_action_to_bid((int)env->in_actions[i]))) {
                    local_acc++;
                }
            } else if (st->phase == CB_PHASE_PLAYING) {
                if (!cb_apply_card(st, cb_action_to_card((int)env->in_actions[i]))) {
                    local_acc++;
                }
            }
        }
    }

    env->per_worker_count[worker_id] = local_acc;
}

#ifdef _WIN32
static unsigned __stdcall vec_worker_loop(void *arg) {
    VecWorkerArg *wa = (VecWorkerArg *)arg;
    VecCallbreakEnv *env = wa->env;
    int wid = wa->worker_id;
    uint64_t seen_gen = 0;

    for (;;) {
        EnterCriticalSection(&env->cs);
        while (!env->shutdown && env->generation == seen_gen) {
            SleepConditionVariableCS(&env->cv_work, &env->cs, INFINITE);
        }
        if (env->shutdown) {
            LeaveCriticalSection(&env->cs);
            break;
        }
        seen_gen = env->generation;
        LeaveCriticalSection(&env->cs);

        run_worker_slice(env, wid);

        EnterCriticalSection(&env->cs);
        env->completed_workers++;
        if (env->completed_workers >= env->workers_total) {
            WakeConditionVariable(&env->cv_done);
        }
        LeaveCriticalSection(&env->cs);
    }
    return 0;
}
#else
static void *vec_worker_loop(void *arg) {
    VecWorkerArg *wa = (VecWorkerArg *)arg;
    VecCallbreakEnv *env = wa->env;
    int wid = wa->worker_id;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&env->mtx);
        while (!env->shutdown && env->generation == seen_gen) {
            pthread_cond_wait(&env->cv_work, &env->mtx);
        }
        if (env->shutdown) {
            pthread_mutex_unlock(&env->mtx);
            break;
        }
        seen_gen = env->generation;
        pthread_mutex_unlock(&env->mtx);

        run_worker_slice(env, wid);

        pthread_mutex_lock(&env->mtx);
        env->completed_workers++;
        if (env->completed_workers >= env->workers_total) {
            pthread_cond_signal(&env->cv_done);
        }
        pthread_mutex_unlock(&env->mtx);
    }
    return NULL;
}
#endif

static int dispatch_parallel(VecCallbreakEnv *env, VecJobKind kind) {
    env->job_kind = kind;
    memset(env->per_worker_count, 0, sizeof(env->per_worker_count));

    if (env->workers_total > 0) {
#ifdef _WIN32
        EnterCriticalSection(&env->cs);
        env->completed_workers = 0;
        env->generation++;
        WakeAllConditionVariable(&env->cv_work);
        LeaveCriticalSection(&env->cs);
#else
        pthread_mutex_lock(&env->mtx);
        env->completed_workers = 0;
        env->generation++;
        pthread_cond_broadcast(&env->cv_work);
        pthread_mutex_unlock(&env->mtx);
#endif
    }

    run_worker_slice(env, 0);

    if (env->workers_total > 0) {
#ifdef _WIN32
        EnterCriticalSection(&env->cs);
        while (env->completed_workers < env->workers_total) {
            SleepConditionVariableCS(&env->cv_done, &env->cs, INFINITE);
        }
        LeaveCriticalSection(&env->cs);
#else
        pthread_mutex_lock(&env->mtx);
        while (env->completed_workers < env->workers_total) {
            pthread_cond_wait(&env->cv_done, &env->mtx);
        }
        pthread_mutex_unlock(&env->mtx);
#endif
    }

    int sum = 0;
    for (int w = 0; w < env->num_threads; ++w) {
        sum += env->per_worker_count[w];
    }
    return sum;
}

VecCallbreakEnv *cb_vec_create(int num_envs, int num_threads, uint64_t seed) {
    if (num_envs < 1) {
        num_envs = 1;
    }
    if (num_threads < 1) {
        num_threads = 1;
    } else if (num_threads > MAX_VEC_THREADS) {
        num_threads = MAX_VEC_THREADS;
    }
    if (num_threads > num_envs) {
        num_threads = num_envs;
    }

    VecCallbreakEnv *env = (VecCallbreakEnv *)calloc(1, sizeof(VecCallbreakEnv));
    if (env == NULL) {
        return NULL;
    }

    env->num_envs = num_envs;
    env->num_threads = num_threads;
    env->workers_total = num_threads - 1;
    env->seed = (seed != 0) ? seed : UINT64_C(0x5EED20261126);

    env->states = (CallbreakState *)calloc((size_t)num_envs, sizeof(CallbreakState));
    env->random_bots = (CallbreakAgent *)calloc((size_t)num_envs * CB_NUM_PLAYERS, sizeof(CallbreakAgent));
    if (!env->states || !env->random_bots) {
        free(env->states);
        free(env->random_bots);
        free(env);
        return NULL;
    }

    for (int i = 0; i < num_envs; ++i) {
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            uint64_t bseed = env->seed ^
                             (UINT64_C(0x9E3779B97F4A7C15) * (uint64_t)(i * CB_NUM_PLAYERS + p + 1));
            cb_random_bot_init(&env->random_bots[i * CB_NUM_PLAYERS + p], "RandomBot", bseed);
        }
    }

#ifdef _WIN32
    InitializeCriticalSection(&env->cs);
    InitializeConditionVariable(&env->cv_work);
    InitializeConditionVariable(&env->cv_done);
    for (int w = 1; w < num_threads; ++w) {
        env->worker_args[w].env = env;
        env->worker_args[w].worker_id = w;
        env->threads[w] = (HANDLE)_beginthreadex(NULL, 0, vec_worker_loop, &env->worker_args[w], 0, NULL);
    }
#else
    pthread_mutex_init(&env->mtx, NULL);
    pthread_cond_init(&env->cv_work, NULL);
    pthread_cond_init(&env->cv_done, NULL);
    for (int w = 1; w < num_threads; ++w) {
        env->worker_args[w].env = env;
        env->worker_args[w].worker_id = w;
        pthread_create(&env->threads[w], NULL, vec_worker_loop, &env->worker_args[w]);
    }
#endif

    cb_vec_reset_all(env, 0);
    return env;
}

void cb_vec_destroy(VecCallbreakEnv *env) {
    if (env == NULL) {
        return;
    }

    if (env->workers_total > 0) {
#ifdef _WIN32
        EnterCriticalSection(&env->cs);
        env->shutdown = true;
        WakeAllConditionVariable(&env->cv_work);
        LeaveCriticalSection(&env->cs);
        for (int w = 1; w < env->num_threads; ++w) {
            if (env->threads[w] != NULL) {
                WaitForSingleObject(env->threads[w], INFINITE);
                CloseHandle(env->threads[w]);
            }
        }
#else
        pthread_mutex_lock(&env->mtx);
        env->shutdown = true;
        pthread_cond_broadcast(&env->cv_work);
        pthread_mutex_unlock(&env->mtx);
        for (int w = 1; w < env->num_threads; ++w) {
            pthread_join(env->threads[w], NULL);
        }
#endif
    }

#ifdef _WIN32
    DeleteCriticalSection(&env->cs);
#else
    pthread_mutex_destroy(&env->mtx);
    pthread_cond_destroy(&env->cv_work);
    pthread_cond_destroy(&env->cv_done);
#endif

    free(env->states);
    free(env->random_bots);
    free(env);
}

void cb_vec_reset_all(VecCallbreakEnv *env, int global_round_base) {
    env->global_round_base = global_round_base;
    dispatch_parallel(env, JOB_RESET);
}

int cb_vec_prepare_learner_or_random(VecCallbreakEnv *env,
                                     float *out_obs,
                                     uint8_t *out_mask,
                                     uint8_t *out_done) {
    env->out_obs = out_obs;
    env->out_mask = out_mask;
    env->out_done = out_done;
    return dispatch_parallel(env, JOB_PREPARE_RANDOM);
}

int cb_vec_get_inputs(VecCallbreakEnv *env,
                      float *out_obs,
                      uint8_t *out_mask,
                      int32_t *out_active_seat) {
    env->out_obs = out_obs;
    env->out_mask = out_mask;
    env->out_active_seat = out_active_seat;
    return dispatch_parallel(env, JOB_GET_INPUTS);
}

int cb_vec_step_actions(VecCallbreakEnv *env, const int32_t *actions) {
    env->in_actions = actions;
    return dispatch_parallel(env, JOB_STEP_ACTIONS);
}

void cb_vec_get_results(const VecCallbreakEnv *env,
                        float *out_rewards,
                        float *out_scores,
                        uint8_t *out_wins,
                        int32_t *out_bids,
                        int32_t *out_tricks) {
    for (int i = 0; i < env->num_envs; ++i) {
        const CallbreakState *st = &env->states[i];
        float self_score = st->round_scores[0][0];
        float opp_sum = 0.0f;
        int best_seat = 0;
        float best_score = self_score;

        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            if (p != 0) {
                opp_sum += st->round_scores[0][p];
            }
            if (st->round_scores[0][p] > best_score) {
                best_score = st->round_scores[0][p];
                best_seat = p;
            }
        }

        out_rewards[i] = (self_score - (opp_sum / 3.0f)) / 10.0f;
        out_scores[i] = self_score;
        out_wins[i] = (best_seat == 0) ? 1 : 0;
        out_bids[i] = (int32_t)st->bids[0];
        out_tricks[i] = (int32_t)st->tricks_won[0];
    }
}

int cb_vec_obs_dim(void) {
    return CB_OBS_DIM;
}

int cb_vec_action_dim(void) {
    return CB_ACTION_DIM;
}
