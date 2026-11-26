#include "nn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t nn_rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) {
        x = UINT64_C(0x9E3779B97F4A7C15);
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(0x2545F4914F6CDD1D);
}

static float nn_rng_uniform01(uint64_t *state) {
    /* Use top 24 bits for exact IEEE-754 float in [0, 1) */
    uint32_t bits = (uint32_t)(nn_rng_next(state) >> 40);
    return (float)bits / 16777216.0f;
}

bool nn_linear_init(LinearLayer *layer, int in_dim, int out_dim, uint64_t *rng_state) {
    if (layer == NULL || in_dim <= 0 || out_dim <= 0) {
        return false;
    }

    memset(layer, 0, sizeof(*layer));
    layer->in_dim = in_dim;
    layer->out_dim = out_dim;

    size_t w_count = (size_t)out_dim * (size_t)in_dim;
    size_t b_count = (size_t)out_dim;

    layer->W = (float *)calloc(w_count, sizeof(float));
    layer->b = (float *)calloc(b_count, sizeof(float));
    layer->dW = (float *)calloc(w_count, sizeof(float));
    layer->db = (float *)calloc(b_count, sizeof(float));
    layer->mW = (float *)calloc(w_count, sizeof(float));
    layer->vW = (float *)calloc(w_count, sizeof(float));
    layer->mb = (float *)calloc(b_count, sizeof(float));
    layer->vb = (float *)calloc(b_count, sizeof(float));
    layer->last_in = (float *)calloc((size_t)in_dim, sizeof(float));
    layer->last_z = (float *)calloc(b_count, sizeof(float));

    if (!layer->W || !layer->b || !layer->dW || !layer->db ||
        !layer->mW || !layer->vW || !layer->mb || !layer->vb ||
        !layer->last_in || !layer->last_z) {
        nn_linear_free(layer);
        return false;
    }

    /* Xavier / Glorot uniform initialization */
    float limit = sqrtf(6.0f / (float)(in_dim + out_dim));
    uint64_t local_seed = UINT64_C(0x123456789ABCDEF1);
    uint64_t *rng = (rng_state != NULL) ? rng_state : &local_seed;

    for (size_t i = 0; i < w_count; ++i) {
        float u = nn_rng_uniform01(rng);
        layer->W[i] = (2.0f * u - 1.0f) * limit;
    }

    return true;
}

void nn_linear_free(LinearLayer *layer) {
    if (layer == NULL) {
        return;
    }
    free(layer->W);
    free(layer->b);
    free(layer->dW);
    free(layer->db);
    free(layer->mW);
    free(layer->vW);
    free(layer->mb);
    free(layer->vb);
    free(layer->last_in);
    free(layer->last_z);
    memset(layer, 0, sizeof(*layer));
}

void nn_linear_zero_grad(LinearLayer *layer) {
    if (layer == NULL || layer->dW == NULL || layer->db == NULL) {
        return;
    }
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    memset(layer->dW, 0, w_count * sizeof(float));
    memset(layer->db, 0, (size_t)layer->out_dim * sizeof(float));
}

void nn_linear_forward(LinearLayer *layer, const float *x, float *out, bool apply_tanh) {
    int in_dim = layer->in_dim;
    int out_dim = layer->out_dim;

    memcpy(layer->last_in, x, (size_t)in_dim * sizeof(float));

    for (int o = 0; o < out_dim; ++o) {
        const float *w_row = &layer->W[(size_t)o * (size_t)in_dim];
        float z = layer->b[o];
        for (int i = 0; i < in_dim; ++i) {
            z += w_row[i] * x[i];
        }
        layer->last_z[o] = z;
        out[o] = apply_tanh ? tanhf(z) : z;
    }
}

void nn_linear_backward(LinearLayer *layer, const float *d_out, float *d_in, bool had_tanh) {
    int in_dim = layer->in_dim;
    int out_dim = layer->out_dim;

    if (d_in != NULL) {
        memset(d_in, 0, (size_t)in_dim * sizeof(float));
    }

    for (int o = 0; o < out_dim; ++o) {
        float dz = d_out[o];
        if (had_tanh) {
            float t = tanhf(layer->last_z[o]);
            dz *= (1.0f - t * t);
        }

        layer->db[o] += dz;

        float *dw_row = &layer->dW[(size_t)o * (size_t)in_dim];
        const float *w_row = &layer->W[(size_t)o * (size_t)in_dim];
        const float *x = layer->last_in;

        for (int i = 0; i < in_dim; ++i) {
            dw_row[i] += dz * x[i];
            if (d_in != NULL) {
                d_in[i] += w_row[i] * dz;
            }
        }
    }
}

void nn_linear_adam_step(LinearLayer *layer, float lr, float beta1, float beta2, float eps, int t) {
    if (t <= 0) {
        t = 1;
    }
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    if (bc1 < 1e-8f) {
        bc1 = 1e-8f;
    }
    if (bc2 < 1e-8f) {
        bc2 = 1e-8f;
    }

    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    for (size_t i = 0; i < w_count; ++i) {
        float g = layer->dW[i];
        float m = beta1 * layer->mW[i] + (1.0f - beta1) * g;
        float v = beta2 * layer->vW[i] + (1.0f - beta2) * g * g;
        layer->mW[i] = m;
        layer->vW[i] = v;
        float m_hat = m / bc1;
        float v_hat = v / bc2;
        layer->W[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }

    for (int o = 0; o < layer->out_dim; ++o) {
        float g = layer->db[o];
        float m = beta1 * layer->mb[o] + (1.0f - beta1) * g;
        float v = beta2 * layer->vb[o] + (1.0f - beta2) * g * g;
        layer->mb[o] = m;
        layer->vb[o] = v;
        float m_hat = m / bc1;
        float v_hat = v / bc2;
        layer->b[o] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

bool nn_net_init(PolicyValueNet *net, uint64_t seed) {
    if (net == NULL) {
        return false;
    }
    memset(net, 0, sizeof(*net));
    uint64_t rng = (seed != 0) ? seed : UINT64_C(0xA5A5A5A55A5A5A5A);

    if (!nn_linear_init(&net->fc1, NN_OBS_DIM, NN_HIDDEN_DIM, &rng) ||
        !nn_linear_init(&net->fc2, NN_HIDDEN_DIM, NN_HIDDEN_DIM, &rng) ||
        !nn_linear_init(&net->actor, NN_HIDDEN_DIM, NN_ACTION_DIM, &rng) ||
        !nn_linear_init(&net->critic, NN_HIDDEN_DIM, 1, &rng)) {
        nn_net_free(net);
        return false;
    }

    net->adam_step_count = 0;
    return true;
}

void nn_net_free(PolicyValueNet *net) {
    if (net == NULL) {
        return;
    }
    nn_linear_free(&net->fc1);
    nn_linear_free(&net->fc2);
    nn_linear_free(&net->actor);
    nn_linear_free(&net->critic);
    memset(net, 0, sizeof(*net));
}

static bool copy_layer_weights(LinearLayer *dst, const LinearLayer *src) {
    if (dst->in_dim != src->in_dim || dst->out_dim != src->out_dim) {
        return false;
    }
    size_t w_count = (size_t)src->out_dim * (size_t)src->in_dim;
    memcpy(dst->W, src->W, w_count * sizeof(float));
    memcpy(dst->b, src->b, (size_t)src->out_dim * sizeof(float));
    return true;
}

bool nn_net_copy(PolicyValueNet *dst, const PolicyValueNet *src) {
    if (dst == NULL || src == NULL || src->fc1.W == NULL) {
        return false;
    }
    if (dst->fc1.W == NULL) {
        if (!nn_net_init(dst, 1)) {
            return false;
        }
    }
    bool ok = copy_layer_weights(&dst->fc1, &src->fc1) &&
              copy_layer_weights(&dst->fc2, &src->fc2) &&
              copy_layer_weights(&dst->actor, &src->actor) &&
              copy_layer_weights(&dst->critic, &src->critic);
    if (ok) {
        dst->adam_step_count = src->adam_step_count;
    }
    return ok;
}

void nn_net_zero_grad(PolicyValueNet *net) {
    nn_linear_zero_grad(&net->fc1);
    nn_linear_zero_grad(&net->fc2);
    nn_linear_zero_grad(&net->actor);
    nn_linear_zero_grad(&net->critic);
}

void nn_masked_softmax(const float *logits_in, const uint8_t *legal_mask, int dim,
                       float *masked_logits_out, float *probs_out) {
    float max_logit = -1e30f;
    int legal_count = 0;

    for (int i = 0; i < dim; ++i) {
        bool legal = (legal_mask == NULL) || (legal_mask[i] != 0);
        float v = legal ? logits_in[i] : -1e9f;
        if (masked_logits_out != NULL) {
            masked_logits_out[i] = v;
        }
        if (legal) {
            if (legal_count == 0 || v > max_logit) {
                max_logit = v;
            }
            legal_count++;
        }
    }

    if (legal_count == 0) {
        for (int i = 0; i < dim; ++i) {
            probs_out[i] = 0.0f;
        }
        return;
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < dim; ++i) {
        bool legal = (legal_mask == NULL) || (legal_mask[i] != 0);
        if (legal) {
            float e = expf(logits_in[i] - max_logit);
            probs_out[i] = e;
            sum_exp += e;
        } else {
            probs_out[i] = 0.0f;
        }
    }

    if (sum_exp <= 0.0f) {
        float uniform = 1.0f / (float)legal_count;
        for (int i = 0; i < dim; ++i) {
            bool legal = (legal_mask == NULL) || (legal_mask[i] != 0);
            probs_out[i] = legal ? uniform : 0.0f;
        }
    } else {
        float inv_sum = 1.0f / sum_exp;
        for (int i = 0; i < dim; ++i) {
            probs_out[i] *= inv_sum;
        }
    }
}

static void linear_infer_const(const LinearLayer *layer, const float *x, float *out, bool apply_tanh) {
    int in_dim = layer->in_dim;
    int out_dim = layer->out_dim;
    for (int o = 0; o < out_dim; ++o) {
        const float *w_row = &layer->W[(size_t)o * (size_t)in_dim];
        float z = layer->b[o];
        for (int i = 0; i < in_dim; ++i) {
            z += w_row[i] * x[i];
        }
        out[o] = apply_tanh ? tanhf(z) : z;
    }
}

void nn_net_infer(const PolicyValueNet *net, const float *obs, const uint8_t *legal_mask,
                  float *probs_out, float *value_out) {
    float h1[NN_HIDDEN_DIM];
    float h2[NN_HIDDEN_DIM];
    float raw_logits[NN_ACTION_DIM];

    linear_infer_const(&net->fc1, obs, h1, true);
    linear_infer_const(&net->fc2, h1, h2, true);
    linear_infer_const(&net->actor, h2, raw_logits, false);
    nn_masked_softmax(raw_logits, legal_mask, NN_ACTION_DIM, NULL, probs_out);

    float v_scalar = 0.0f;
    linear_infer_const(&net->critic, h2, &v_scalar, false);
    if (value_out != NULL) {
        *value_out = v_scalar;
    }
}

void nn_net_forward(PolicyValueNet *net, const float *obs, const uint8_t *legal_mask,
                    float *probs_out, float *value_out) {
    nn_linear_forward(&net->fc1, obs, net->h1, true);
    nn_linear_forward(&net->fc2, net->h1, net->h2, true);

    float raw_logits[NN_ACTION_DIM];
    nn_linear_forward(&net->actor, net->h2, raw_logits, false);
    nn_masked_softmax(raw_logits, legal_mask, NN_ACTION_DIM, NULL, probs_out);

    float v_scalar = 0.0f;
    nn_linear_forward(&net->critic, net->h2, &v_scalar, false);
    if (value_out != NULL) {
        *value_out = v_scalar;
    }
}

void nn_net_backward(PolicyValueNet *net, const float *d_logits, float d_value) {
    float dh2_actor[NN_HIDDEN_DIM];
    float dh2_critic[NN_HIDDEN_DIM];
    float dh2[NN_HIDDEN_DIM];
    float dh1[NN_HIDDEN_DIM];

    nn_linear_backward(&net->actor, d_logits, dh2_actor, false);
    nn_linear_backward(&net->critic, &d_value, dh2_critic, false);

    for (int i = 0; i < NN_HIDDEN_DIM; ++i) {
        dh2[i] = dh2_actor[i] + dh2_critic[i];
    }

    nn_linear_backward(&net->fc2, dh2, dh1, true);
    nn_linear_backward(&net->fc1, dh1, NULL, true);
}

static float layer_grad_sq_sum(const LinearLayer *layer) {
    float sum = 0.0f;
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    for (size_t i = 0; i < w_count; ++i) {
        sum += layer->dW[i] * layer->dW[i];
    }
    for (int o = 0; o < layer->out_dim; ++o) {
        sum += layer->db[o] * layer->db[o];
    }
    return sum;
}

static void layer_scale_grad(LinearLayer *layer, float scale) {
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    for (size_t i = 0; i < w_count; ++i) {
        layer->dW[i] *= scale;
    }
    for (int o = 0; o < layer->out_dim; ++o) {
        layer->db[o] *= scale;
    }
}

float nn_net_clip_grad_norm(PolicyValueNet *net, float max_norm) {
    float sq_sum = layer_grad_sq_sum(&net->fc1) +
                   layer_grad_sq_sum(&net->fc2) +
                   layer_grad_sq_sum(&net->actor) +
                   layer_grad_sq_sum(&net->critic);
    float norm = sqrtf(sq_sum);
    if (max_norm > 0.0f && norm > max_norm) {
        float scale = max_norm / (norm + 1e-6f);
        layer_scale_grad(&net->fc1, scale);
        layer_scale_grad(&net->fc2, scale);
        layer_scale_grad(&net->actor, scale);
        layer_scale_grad(&net->critic, scale);
    }
    return norm;
}

void nn_net_adam_step(PolicyValueNet *net, float lr) {
    net->adam_step_count++;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;

    nn_linear_adam_step(&net->fc1, lr, beta1, beta2, eps, net->adam_step_count);
    nn_linear_adam_step(&net->fc2, lr, beta1, beta2, eps, net->adam_step_count);
    nn_linear_adam_step(&net->actor, lr, beta1, beta2, eps, net->adam_step_count);
    nn_linear_adam_step(&net->critic, lr, beta1, beta2, eps, net->adam_step_count);
}

static bool write_layer(FILE *f, const LinearLayer *layer) {
    int32_t dims[2] = {(int32_t)layer->in_dim, (int32_t)layer->out_dim};
    if (fwrite(dims, sizeof(int32_t), 2, f) != 2) {
        return false;
    }
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    if (fwrite(layer->W, sizeof(float), w_count, f) != w_count) {
        return false;
    }
    if (fwrite(layer->b, sizeof(float), (size_t)layer->out_dim, f) != (size_t)layer->out_dim) {
        return false;
    }
    return true;
}

static bool read_layer(FILE *f, LinearLayer *layer) {
    int32_t dims[2] = {0, 0};
    if (fread(dims, sizeof(int32_t), 2, f) != 2) {
        return false;
    }
    if (dims[0] != layer->in_dim || dims[1] != layer->out_dim) {
        return false;
    }
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    if (fread(layer->W, sizeof(float), w_count, f) != w_count) {
        return false;
    }
    if (fread(layer->b, sizeof(float), (size_t)layer->out_dim, f) != (size_t)layer->out_dim) {
        return false;
    }
    return true;
}

bool nn_save(const char *path, const PolicyValueNet *net) {
    if (path == NULL || net == NULL) {
        return false;
    }
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return false;
    }

    uint32_t magic = NN_FILE_MAGIC;
    int32_t header[2] = {NN_FILE_VERSION, 4};
    bool ok = (fwrite(&magic, sizeof(uint32_t), 1, f) == 1) &&
              (fwrite(header, sizeof(int32_t), 2, f) == 2) &&
              write_layer(f, &net->fc1) &&
              write_layer(f, &net->fc2) &&
              write_layer(f, &net->actor) &&
              write_layer(f, &net->critic);

    fclose(f);
    return ok;
}

bool nn_load(const char *path, PolicyValueNet *net) {
    if (path == NULL || net == NULL) {
        return false;
    }

    if (net->fc1.W == NULL) {
        if (!nn_net_init(net, 1)) {
            return false;
        }
    }

    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return false;
    }

    uint32_t magic = 0;
    int32_t header[2] = {0, 0};
    bool ok = (fread(&magic, sizeof(uint32_t), 1, f) == 1) &&
              (magic == NN_FILE_MAGIC) &&
              (fread(header, sizeof(int32_t), 2, f) == 2) &&
              (header[0] == NN_FILE_VERSION) &&
              (header[1] == 4) &&
              read_layer(f, &net->fc1) &&
              read_layer(f, &net->fc2) &&
              read_layer(f, &net->actor) &&
              read_layer(f, &net->critic);

    fclose(f);
    return ok;
}

#define NN_ADAM_MAGIC 0x43424144U /* "CBAD" */

static bool write_layer_adam(FILE *f, const LinearLayer *layer) {
    int32_t dims[2] = {(int32_t)layer->in_dim, (int32_t)layer->out_dim};
    if (fwrite(dims, sizeof(int32_t), 2, f) != 2) {
        return false;
    }
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    size_t b_count = (size_t)layer->out_dim;
    return (fwrite(layer->mW, sizeof(float), w_count, f) == w_count) &&
           (fwrite(layer->vW, sizeof(float), w_count, f) == w_count) &&
           (fwrite(layer->mb, sizeof(float), b_count, f) == b_count) &&
           (fwrite(layer->vb, sizeof(float), b_count, f) == b_count);
}

static bool read_layer_adam(FILE *f, LinearLayer *layer) {
    int32_t dims[2] = {0, 0};
    if (fread(dims, sizeof(int32_t), 2, f) != 2) {
        return false;
    }
    if (dims[0] != layer->in_dim || dims[1] != layer->out_dim) {
        return false;
    }
    size_t w_count = (size_t)layer->out_dim * (size_t)layer->in_dim;
    size_t b_count = (size_t)layer->out_dim;
    return (fread(layer->mW, sizeof(float), w_count, f) == w_count) &&
           (fread(layer->vW, sizeof(float), w_count, f) == w_count) &&
           (fread(layer->mb, sizeof(float), b_count, f) == b_count) &&
           (fread(layer->vb, sizeof(float), b_count, f) == b_count);
}

bool nn_save_adam(const char *path, const PolicyValueNet *net) {
    if (path == NULL || net == NULL) {
        return false;
    }
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return false;
    }

    uint32_t magic = NN_ADAM_MAGIC;
    int32_t header[3] = {NN_FILE_VERSION, 4, (int32_t)net->adam_step_count};
    bool ok = (fwrite(&magic, sizeof(uint32_t), 1, f) == 1) &&
              (fwrite(header, sizeof(int32_t), 3, f) == 3) &&
              write_layer_adam(f, &net->fc1) &&
              write_layer_adam(f, &net->fc2) &&
              write_layer_adam(f, &net->actor) &&
              write_layer_adam(f, &net->critic);

    fclose(f);
    return ok;
}

bool nn_load_adam(const char *path, PolicyValueNet *net) {
    if (path == NULL || net == NULL || net->fc1.W == NULL) {
        return false;
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return false;
    }

    uint32_t magic = 0;
    int32_t header[3] = {0, 0, 0};
    bool ok = (fread(&magic, sizeof(uint32_t), 1, f) == 1) &&
              (magic == NN_ADAM_MAGIC) &&
              (fread(header, sizeof(int32_t), 3, f) == 3) &&
              (header[0] == NN_FILE_VERSION) &&
              (header[1] == 4) &&
              read_layer_adam(f, &net->fc1) &&
              read_layer_adam(f, &net->fc2) &&
              read_layer_adam(f, &net->actor) &&
              read_layer_adam(f, &net->critic);

    if (ok) {
        net->adam_step_count = header[2];
    }
    fclose(f);
    return ok;
}

int nn_masked_argmax(const float *probs, const uint8_t *legal_mask, int dim) {
    int best_idx = -1;
    float best_val = -1.0f;
    for (int i = 0; i < dim; ++i) {
        if (legal_mask == NULL || legal_mask[i] != 0) {
            if (best_idx < 0 || probs[i] > best_val) {
                best_val = probs[i];
                best_idx = i;
            }
        }
    }
    return best_idx;
}

int nn_sample_action(const float *probs, const uint8_t *legal_mask, int dim, uint64_t *rng_state) {
    float r = nn_rng_uniform01(rng_state);
    float cdf = 0.0f;
    int last_legal = -1;

    for (int i = 0; i < dim; ++i) {
        if (legal_mask == NULL || legal_mask[i] != 0) {
            last_legal = i;
            cdf += probs[i];
            if (r <= cdf) {
                return i;
            }
        }
    }
    return last_legal;
}
