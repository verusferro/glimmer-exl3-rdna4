#pragma once
#include <cstdint>
typedef int32_t llama_token;
#define LLAMA_TOKEN_NULL (-1)
struct llama_token_data {
    llama_token id;
    float logit;
    float p;
};
