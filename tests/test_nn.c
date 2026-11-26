#include "nn/nn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_CHECK(cond)                                                          \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

/* Double-precision shadow evaluation of PolicyValueNet so eps = 1e-4 finite
   differences do not suffer 32-bit float catastrophic cancellation (~1e-7 / 2e-4). */
static double eval_loss_double(const PolicyValueNet *net, const float *obs, const uint8_t *mask,
                               int action, float target_v, float adv, float ent_coef,
                               const LinearLayer *perturbed_layer, int perturb_kind,
                               int perturb_idx, double delta) {
    double h1[NN_HIDDEN_DIM];
    double h2[NN_HIDDEN_DIM];
    double logits[NN_ACTION_DIM];

    /* Layer 1: fc1 (282 -> 128, Tanh) */
    for (int o = 0; o < NN_HIDDEN_DIM; ++o) {
        double z = (double)net->fc1.b[o];
        if (perturbed_layer == &net->fc1 && perturb_kind == 1 && perturb_idx == o) {
            z += delta;
        }
        for (int i = 0; i < NN_OBS_DIM; ++i) {
            int widx = o * NN_OBS_DIM + i;
            double w = (double)net->fc1.W[widx];
            if (perturbed_layer == &net->fc1 && perturb_kind == 0 && perturb_idx == widx) {
                w += delta;
            }
            z += w * (double)obs[i];
        }
        h1[o] = tanh(z);
    }

    /* Layer 2: fc2 (128 -> 128, Tanh) */
    for (int o = 0; o < NN_HIDDEN_DIM; ++o) {
        double z = (double)net->fc2.b[o];
        if (perturbed_layer == &net->fc2 && perturb_kind == 1 && perturb_idx == o) {
            z += delta;
        }
        for (int i = 0; i < NN_HIDDEN_DIM; ++i) {
            int widx = o * NN_HIDDEN_DIM + i;
            double w = (double)net->fc2.W[widx];
            if (perturbed_layer == &net->fc2 && perturb_kind == 0 && perturb_idx == widx) {
                w += delta;
            }
            z += w * h1[i];
        }
        h2[o] = tanh(z);
    }

    /* Actor head (128 -> 60, Masked Softmax) */
    double max_l = -1e300;
    int first = 1;
    for (int o = 0; o < NN_ACTION_DIM; ++o) {
        double z = (double)net->actor.b[o];
        if (perturbed_layer == &net->actor && perturb_kind == 1 && perturb_idx == o) {
            z += delta;
        }
        for (int i = 0; i < NN_HIDDEN_DIM; ++i) {
            int widx = o * NN_HIDDEN_DIM + i;
            double w = (double)net->actor.W[widx];
            if (perturbed_layer == &net->actor && perturb_kind == 0 && perturb_idx == widx) {
                w += delta;
            }
            z += w * h2[i];
        }
        logits[o] = z;
        if (mask[o] && (first || z > max_l)) {
            max_l = z;
            first = 0;
        }
    }

    double probs[NN_ACTION_DIM];
    double sum_e = 0.0;
    for (int o = 0; o < NN_ACTION_DIM; ++o) {
        if (mask[o]) {
            probs[o] = exp(logits[o] - max_l);
            sum_e += probs[o];
        } else {
            probs[o] = 0.0;
        }
    }
    for (int o = 0; o < NN_ACTION_DIM; ++o) {
        probs[o] /= sum_e;
    }

    /* Critic head (128 -> 1) */
    double val = (double)net->critic.b[0];
    if (perturbed_layer == &net->critic && perturb_kind == 1 && perturb_idx == 0) {
        val += delta;
    }
    for (int i = 0; i < NN_HIDDEN_DIM; ++i) {
        double w = (double)net->critic.W[i];
        if (perturbed_layer == &net->critic && perturb_kind == 0 && perturb_idx == i) {
            w += delta;
        }
        val += w * h2[i];
    }

    double policy_loss = -(double)adv * log(probs[action]);
    double entropy = 0.0;
    for (int o = 0; o < NN_ACTION_DIM; ++o) {
        if (mask[o] && probs[o] > 1e-30) {
            entropy -= probs[o] * log(probs[o]);
        }
    }
    double ent_loss = -(double)ent_coef * entropy;
    double dv = val - (double)target_v;
    return policy_loss + ent_loss + dv * dv;
}

static void check_layer_grads(const char *name, const LinearLayer *layer,
                              const PolicyValueNet *net, const float *obs, const uint8_t *mask,
                              int action, float target_v, float adv, float ent_coef,
                              double *max_err_out) {
    const double eps = 1e-4;
    int w_count = layer->out_dim * layer->in_dim;

    int w_step = (w_count > 64) ? (w_count / 32) : 1;
    for (int idx = 0; idx < w_count; idx += w_step) {
        double lp = eval_loss_double(net, obs, mask, action, target_v, adv, ent_coef, layer, 0, idx, +eps);
        double lm = eval_loss_double(net, obs, mask, action, target_v, adv, ent_coef, layer, 0, idx, -eps);
        double num_grad = (lp - lm) / (2.0 * eps);
        double ana_grad = (double)layer->dW[idx];
        double err = fabs(num_grad - ana_grad);
        if (err > *max_err_out) {
            *max_err_out = err;
        }
        if (err >= 1e-4) {
            fprintf(stderr, "   MISMATCH %s.W[%d]: num=%.8f ana=%.8f err=%.3e\n",
                    name, idx, num_grad, ana_grad, err);
        }
    }

    int b_step = (layer->out_dim > 32) ? (layer->out_dim / 16) : 1;
    for (int idx = 0; idx < layer->out_dim; idx += b_step) {
        double lp = eval_loss_double(net, obs, mask, action, target_v, adv, ent_coef, layer, 1, idx, +eps);
        double lm = eval_loss_double(net, obs, mask, action, target_v, adv, ent_coef, layer, 1, idx, -eps);
        double num_grad = (lp - lm) / (2.0 * eps);
        double ana_grad = (double)layer->db[idx];
        double err = fabs(num_grad - ana_grad);
        if (err > *max_err_out) {
            *max_err_out = err;
        }
        if (err >= 1e-4) {
            fprintf(stderr, "   MISMATCH %s.b[%d]: num=%.8f ana=%.8f err=%.3e\n",
                    name, idx, num_grad, ana_grad, err);
        }
    }
}

static int test_numerical_gradient(void) {
    printf("1. Running numerical gradient check (eps = 1e-4)...\n");

    PolicyValueNet net;
    TEST_CHECK(nn_net_init(&net, UINT64_C(0x13579BDF2468ACE0)));

    float obs[NN_OBS_DIM];
    for (int i = 0; i < NN_OBS_DIM; ++i) {
        obs[i] = ((i % 7) - 3) * 0.12f;
    }

    uint8_t mask[NN_ACTION_DIM];
    memset(mask, 0, sizeof(mask));
    mask[8] = 1;
    mask[12] = 1;
    mask[25] = 1;
    mask[41] = 1;
    mask[57] = 1;
    int action = 25;
    float target_v = 0.75f;
    float adv = 0.65f;
    float ent_coef = 0.02f;

    float probs[NN_ACTION_DIM];
    float val = 0.0f;
    nn_net_zero_grad(&net);
    nn_net_forward(&net, obs, mask, probs, &val);

    float entropy = 0.0f;
    for (int i = 0; i < NN_ACTION_DIM; ++i) {
        if (mask[i] && probs[i] > 1e-12f) {
            entropy -= probs[i] * logf(probs[i]);
        }
    }

    float d_logits[NN_ACTION_DIM];
    memset(d_logits, 0, sizeof(d_logits));
    for (int i = 0; i < NN_ACTION_DIM; ++i) {
        if (mask[i]) {
            float ind = (i == action) ? 1.0f : 0.0f;
            float d_pol = (probs[i] - ind) * adv;
            float log_p = (probs[i] > 1e-12f) ? logf(probs[i]) : -27.631f;
            float d_ent = ent_coef * probs[i] * (log_p + entropy);
            d_logits[i] = d_pol + d_ent;
        }
    }
    float d_value = 2.0f * (val - target_v);

    nn_net_backward(&net, d_logits, d_value);

    double max_err = 0.0;
    check_layer_grads("fc1", &net.fc1, &net, obs, mask, action, target_v, adv, ent_coef, &max_err);
    check_layer_grads("fc2", &net.fc2, &net, obs, mask, action, target_v, adv, ent_coef, &max_err);
    check_layer_grads("actor", &net.actor, &net, obs, mask, action, target_v, adv, ent_coef, &max_err);
    check_layer_grads("critic", &net.critic, &net, obs, mask, action, target_v, adv, ent_coef, &max_err);

    printf("   Max |numerical - analytical| across PolicyValueNet = %.6e\n", max_err);
    TEST_CHECK(max_err < 1e-4);

    nn_net_free(&net);
    return 0;
}

static int test_xor_training(void) {
    printf("2. Training 2-layer LinearLayer MLP on XOR with Adam...\n");

    uint64_t rng = UINT64_C(0x9876543210FEDCBA);
    LinearLayer l1, l2;
    TEST_CHECK(nn_linear_init(&l1, 2, 8, &rng));
    TEST_CHECK(nn_linear_init(&l2, 8, 1, &rng));

    const float inputs[4][2] = {
        {0.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 0.0f},
        {1.0f, 1.0f}
    };
    const float targets[4] = {0.0f, 1.0f, 1.0f, 0.0f};

    float final_loss = 0.0f;
    for (int epoch = 1; epoch <= 800; ++epoch) {
        nn_linear_zero_grad(&l1);
        nn_linear_zero_grad(&l2);
        final_loss = 0.0f;

        for (int s = 0; s < 4; ++s) {
            float h[8];
            float y = 0.0f;
            nn_linear_forward(&l1, inputs[s], h, true);
            nn_linear_forward(&l2, h, &y, false);

            float err = y - targets[s];
            final_loss += 0.5f * err * err;

            float dy = err;
            float dh[8];
            nn_linear_backward(&l2, &dy, dh, false);
            nn_linear_backward(&l1, dh, NULL, true);
        }

        nn_linear_adam_step(&l1, 0.02f, 0.9f, 0.999f, 1e-8f, epoch);
        nn_linear_adam_step(&l2, 0.02f, 0.9f, 0.999f, 1e-8f, epoch);
    }

    printf("   Final XOR MSE loss = %.6e\n", final_loss);
    for (int s = 0; s < 4; ++s) {
        float h[8];
        float y = 0.0f;
        nn_linear_forward(&l1, inputs[s], h, true);
        nn_linear_forward(&l2, h, &y, false);
        printf("   XOR(%.0f, %.0f) -> %.4f (target %.0f)\n",
               inputs[s][0], inputs[s][1], y, targets[s]);
        TEST_CHECK(fabsf(y - targets[s]) < 0.05f);
    }

    nn_linear_free(&l1);
    nn_linear_free(&l2);
    return 0;
}

static int test_save_load(void) {
    printf("3. Testing binary save/load round-trip...\n");
    PolicyValueNet a, b;
    memset(&b, 0, sizeof(b));
    TEST_CHECK(nn_net_init(&a, UINT64_C(0xCAFE1234)));

    const char *tmp_path = "test_weights_tmp.bin";
    const char *tmp_adam = "test_weights_tmp.bin.adam";
    a.adam_step_count = 42;
    a.fc1.mW[0] = 0.125f;
    a.fc1.vW[0] = 0.0625f;
    a.critic.mb[0] = -0.25f;
    a.critic.vb[0] = 0.5f;

    TEST_CHECK(nn_save(tmp_path, &a));
    TEST_CHECK(nn_save_adam(tmp_adam, &a));
    TEST_CHECK(nn_load(tmp_path, &b));
    TEST_CHECK(nn_load_adam(tmp_adam, &b));
    TEST_CHECK(b.adam_step_count == 42);
    TEST_CHECK(fabsf(b.fc1.mW[0] - 0.125f) < 1e-7f);
    TEST_CHECK(fabsf(b.fc1.vW[0] - 0.0625f) < 1e-7f);
    TEST_CHECK(fabsf(b.critic.mb[0] - (-0.25f)) < 1e-7f);
    TEST_CHECK(fabsf(b.critic.vb[0] - 0.5f) < 1e-7f);

    float obs[NN_OBS_DIM];
    for (int i = 0; i < NN_OBS_DIM; ++i) {
        obs[i] = (float)(i % 11) * 0.05f;
    }
    uint8_t mask[NN_ACTION_DIM];
    memset(mask, 1, sizeof(mask));
    mask[0] = 0;
    mask[59] = 0;

    float pa[NN_ACTION_DIM], pb[NN_ACTION_DIM], pi[NN_ACTION_DIM];
    float va = 0.0f, vb = 0.0f, vi = 0.0f;
    nn_net_forward(&a, obs, mask, pa, &va);
    nn_net_forward(&b, obs, mask, pb, &vb);
    nn_net_infer(&b, obs, mask, pi, &vi);

    TEST_CHECK(pa[0] == 0.0f && pa[59] == 0.0f);
    TEST_CHECK(fabsf(va - vb) < 1e-7f);
    TEST_CHECK(fabsf(va - vi) < 1e-7f);
    for (int i = 0; i < NN_ACTION_DIM; ++i) {
        TEST_CHECK(fabsf(pa[i] - pb[i]) < 1e-7f);
        TEST_CHECK(fabsf(pa[i] - pi[i]) < 1e-7f);
    }

    PolicyValueNet c;
    memset(&c, 0, sizeof(c));
    TEST_CHECK(nn_net_copy(&c, &a));
    nn_net_infer(&c, obs, mask, pb, &vb);
    TEST_CHECK(fabsf(va - vb) < 1e-7f);
    nn_net_free(&c);

    remove(tmp_path);
    remove(tmp_adam);
    nn_net_free(&a);
    nn_net_free(&b);
    printf("   Save/load exact match verified.\n");
    return 0;
}

int main(void) {
    test_numerical_gradient();
    test_xor_training();
    test_save_load();
    printf("ALL NN UNIT TESTS PASSED\n");
    return 0;
}
