// Scalar vectors evaluated against the public k-diffusion/ComfyUI reference
// functions. D(x,sigma)=0.3*x+0.2*sin(sigma), x=2, sigmas=[2,1.3,0.7,0.2,0].
// Stochastic increments are fixed to +0.125 (independent of RNG
// implementations).
#pragma once
#include <array>
struct SamplingReference {
    const char *name;
    double output;
};
inline constexpr std::array<SamplingReference, 14> sampling_references{{
    {"euler", 0.2404708537361937},
    {"euler_ancestral", 0.18150211730527577},
    {"heun", 0.14298594234927814},
    {"lms", 0.21384797845896603},
    {"dpm2", 0.17135565777890793},
    {"dpm2_ancestral", -0.0014562499785426564},
    {"dpmpp_2m", 0.1909895107314372},
    {"dpmpp_2m_sde", 0.10639990362861235},
    {"dpmpp_3m_sde", 0.07430783174922115},
    {"dpmpp_2s_ancestral", 0.11623904309298919},
    {"ddpm", 0.18150211730527552},
    {"lcm", 0.1366036808356419},
    {"ipndm", 0.20849665376241072},
    {"res_multistep", 0.1811952111528381},
}};
