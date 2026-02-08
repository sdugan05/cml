#include "util.h"

#include <stdio.h>

                                                                                

typedef enum {
    SCALAR = 0,
    VECTOR = 1,
    MATRIX = 2,
    TENSOR_3D = 3
} tensor_type;

typedef struct {
    f32* data;
    u32* shape;
    u32* stride;
    u64 size;
    u32 dimensions;
} Tensor;

void debug_print_matrix(Tensor* t);

                                                                                

Tensor* tensor_create(mem_arena* arena, u32* shape, u32 dimensions);
b32 tensor_fill(Tensor* tensor, f32* data);

                                                                                

b32 tensor_add(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_sub(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_mul(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_div(Tensor* out, const Tensor* a, const Tensor* b);

                                                                                

b32 tensor_matmul(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_reshape(Tensor* out, const Tensor* tensor, u32* shape, u32 dimensions);
b32 tensor_transpose(Tensor* out, const Tensor* tensor);

                                                                                

b32 tensor_sum(Tensor* out, const Tensor* tensor, i32 axis, b32 keep_dimensions);
b32 tensor_mean(Tensor* out, const Tensor* tensor, i32 axis, b32 keep_dimensions);
b32 tensor_max(Tensor* out, const Tensor* tensor, i32 axis, b32 keep_dimensions);

                                                                                

b32 relu(Tensor* out, const Tensor* tensor);
b32 sigmoid(Tensor* out, const Tensor* tensor);
b32 tensor_tanh(Tensor* out, const Tensor* tensor);
b32 gelu(Tensor* out, const Tensor* tensor);
b32 softmax(Tensor* out, const Tensor* tensor);

                                                                                


