#pragma once

#include <cstddef>
#include "training/SpatialRelation.hpp"
#include <string>
#include <vector>

namespace RuntimeLossGrad {

struct GlobalSSIM {
    double loss = 0.0;
    std::vector<float> grad;
};

struct LossWithGrad {
    double loss = 0.0;
    std::vector<float> grad;
    double relation_loss = 0.0;
};

struct PixelLossOptions {
    float huber_delta = 1.0f;
    float charbonnier_eps = 1e-3f;
    float gaussian_nll_sigma = 1.0f;
    const std::vector<float> *weights = nullptr;
    const std::vector<SpatialRelation> *relations = nullptr;
    bool relation_only = false;
};

float sigmoid_scalar(float x);

std::string canonical_pixel_loss_name(std::string name);
// Shared reconstruction selection names. Categorical CE is a token/logit
// operation and is intentionally separate from elementwise pixel losses.
std::string canonical_reconstruction_loss_name(std::string name);
bool is_cross_entropy_loss(const std::string &name);

// Position-major raw logits [seq_len, vocab_size], followed optionally by a
// packed model tail. One integer target per position; padding is ignored.
// Returns mean CE and gradients for the logits prefix only. An all-PAD batch
// returns zero loss/gradients. Invalid dimensions or non-PAD IDs are rejected.
LossWithGrad text_cross_entropy(const float *logits, size_t logits_size,
                                const std::vector<int> &target_ids, int seq_len, int vocab_size,
                                int padding_id);

LossWithGrad pixel_loss_and_grad(const float *pred, const float *target, size_t count,
                                 const std::string &loss_type,
                                 const PixelLossOptions &options = {});

LossWithGrad pixel_loss_and_grad(const std::vector<float> &pred, const std::vector<float> &target,
                                 const std::string &loss_type,
                                 const PixelLossOptions &options = {});

GlobalSSIM ssim_global_hwc(const std::vector<float> &pred, const std::vector<float> &target, int w,
                           int h, int c, float k1, float k2, float L);

void avgpool2x2_hwc(const std::vector<float> &in, int w, int h, int c, std::vector<float> &out,
                    int &out_w, int &out_h);

void avgpool2x2_back_hwc(const std::vector<float> &grad_out, int in_w, int in_h, int c,
                         std::vector<float> &grad_in);

LossWithGrad spectral_dct_l1_hwc(const std::vector<float> &pred, const std::vector<float> &target,
                                 int w, int h, int c);

} // namespace RuntimeLossGrad
