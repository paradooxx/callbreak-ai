#ifndef CALLBREAK_NN_H
#define CALLBREAK_NN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NN_OBS_DIM     508
#define NN_HIDDEN_DIM  256
#define NN_ACTION_DIM  60

#define NN_FILE_MAGIC   0x43424E4EU /* "CBNN" */
#define NN_FILE_VERSION 1

typedef struct {
    int in_dim;
    int out_dim;

    /* Parameters: W is row-major [out_dim x in_dim], b is [out_dim] */
    float *W;
    float *b;

    /* Accumulated gradients */
    float *dW;
    float *db;

    /* Adam optimizer first and second moments */
    float *mW;
    float *vW;
    float *mb;
    float *vb;

    /* Cached forward pass buffers for backpropagation */
    float *last_in; /* [in_dim] */
    float *last_z;  /* [out_dim] pre-activation linear output */
} LinearLayer;

typedef struct {
    LinearLayer fc1;    /* 282 -> 128 (Tanh) */
    LinearLayer fc2;    /* 128 -> 128 (Tanh) */
    LinearLayer actor;  /* 128 -> 60 (Masked Softmax) */
    LinearLayer critic; /* 128 -> 1 (Linear scalar V(s)) */

    float h1[NN_HIDDEN_DIM];
    float h2[NN_HIDDEN_DIM];
    int adam_step_count;
} PolicyValueNet;

/* LinearLayer lifecycle & operations */
bool nn_linear_init(LinearLayer *layer, int in_dim, int out_dim, uint64_t *rng_state);
void nn_linear_free(LinearLayer *layer);
void nn_linear_zero_grad(LinearLayer *layer);
void nn_linear_forward(LinearLayer *layer, const float *x, float *out, bool apply_tanh);
void nn_linear_backward(LinearLayer *layer, const float *d_out, float *d_in, bool had_tanh);
void nn_linear_adam_step(LinearLayer *layer, float lr, float beta1, float beta2, float eps, int t);

/* PolicyValueNet lifecycle & operations */
bool nn_net_init(PolicyValueNet *net, uint64_t seed);
void nn_net_free(PolicyValueNet *net);
bool nn_net_copy(PolicyValueNet *dst, const PolicyValueNet *src);
void nn_net_zero_grad(PolicyValueNet *net);

/* Masked softmax: sets illegal logits to -1e9f before expf and outputs exact 0.0f for illegal actions. */
void nn_masked_softmax(const float *logits_in, const uint8_t *legal_mask, int dim,
                       float *masked_logits_out, float *probs_out);

/* Thread-safe read-only forward inference (does not mutate net buffers). */
void nn_net_infer(const PolicyValueNet *net, const float *obs, const uint8_t *legal_mask,
                  float *probs_out, float *value_out);

/* Full forward pass (caches activations for nn_net_backward). */
void nn_net_forward(PolicyValueNet *net, const float *obs, const uint8_t *legal_mask,
                    float *probs_out, float *value_out);

/* Backward pass from actor logit gradients [60] and critic scalar gradient d_value. Accumulates gradients. */
void nn_net_backward(PolicyValueNet *net, const float *d_logits, float d_value);

/* Global L2 gradient norm clipping across all layers. Returns pre-clip norm. */
float nn_net_clip_grad_norm(PolicyValueNet *net, float max_norm);

/* Perform one Adam optimizer step across all layers. */
void nn_net_adam_step(PolicyValueNet *net, float lr);

/* Binary serialization: writes layer dimensions followed by raw float32 arrays. */
bool nn_save(const char *path, const PolicyValueNet *net);
bool nn_load(const char *path, PolicyValueNet *net);

/* Save/load Adam optimizer moments (mW, vW, mb, vb) and step count for incremental training. */
bool nn_save_adam(const char *path, const PolicyValueNet *net);
bool nn_load_adam(const char *path, PolicyValueNet *net);

/* Helper: argmax over legal actions in probs[dim]. */
int nn_masked_argmax(const float *probs, const uint8_t *legal_mask, int dim);

/* Helper: sample an action from probs[dim] using rng_state. */
int nn_sample_action(const float *probs, const uint8_t *legal_mask, int dim, uint64_t *rng_state);

#ifdef __cplusplus
}
#endif

#endif /* CALLBREAK_NN_H */
