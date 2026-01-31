#include "base.h"

#include "arena.h"
#include "arena.c"

                                                                                

typedef struct {
    f32* data;
    u64 size;
    u32* shape;
    u32 dimensions;
} Tensor;

                                                                                

Tensor* tensor_create(mem_arena* arena, u32* shape, u32 dimensions);

                                                                                

// Arithmetic operations
b32 tensor_add(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_sub(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_mul(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_div(Tensor* out, const Tensor* a, const Tensor* b);

                                                                                

b32 tensor_matmul(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_reshape(Tensor* out, const Tensor* a, const u32* size, u32 dimensions);
b32 tensor_transpose(Tensor* out, const Tensor* tensor);

                                                                                

b32 tensor_sum(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);
b32 tensor_mean(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);
b32 tensor_max(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);

                                                                                

int main() {
    printf("Saul's Tensor Library\n");
    mem_arena* perm_arena = arena_create(GiB(1), MiB(1));
    

    printf("Test: tensor_add\n");

    u32 shape[] = {4};
    Tensor* alpha = tensor_create(perm_arena, shape, 1);
    Tensor* beta = tensor_create(perm_arena, shape, 1);

    Tensor* gamma = tensor_create(perm_arena, shape, 1);

    alpha->data[0] = 1;  alpha->data[1] = 2;  alpha->data[2] = 3;  alpha->data[3] = 4;
    beta->data[0] = 10; beta->data[1] = 20; beta->data[2] = 30; beta->data[3] = 40;

    b32 ok = tensor_add(gamma, alpha, beta);
    printf("  %s\n", ok ? "PASS" : "FAIL");
    
    printf("Output tensor: (");
    for (u64 i = 0; i < gamma->size; i++) {
        printf("%f", gamma->data[i]);
        if (i < gamma->size - 1) {
            printf(", ");
        }
    }
    printf(")\n");

    
    arena_destroy(perm_arena);
    return 0;
}

                                                                                

Tensor* tensor_create(mem_arena* arena, u32* shape, u32 dimensions) {
    Tensor* tensor = PUSH_STRUCT(arena, Tensor);

    tensor->dimensions = dimensions;

    tensor->shape = PUSH_ARRAY(arena, u32, dimensions);
    for (u32 i = 0; i < dimensions; i++) {
        tensor->shape[i] = shape[i];
    }

    u64 size = 1;
    for (u32 i = 0; i < dimensions; i++) {
        size *= (u64)tensor->shape[i];
    }
    tensor->size = size;

    tensor->data = PUSH_ARRAY(arena, f32, size);

    return tensor;
}

                                                                                

b32 tensor_add(Tensor* out, const Tensor* a, const Tensor* b) {
    // Default behavoir - Same dimensions
    if (a->dimensions == b->dimensions && out->dimensions == a->dimensions) {
        for (u32 i = 0; i < a->dimensions; i++) {
            if (a->shape[i] != b->shape[i]) { return false; }
            if (out->shape[i] != a->shape[i]) { return false; }
        }

        for (u64 i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] + b->data[i];
        }
    }

    // TODO: Scalar broadcasting
    else { return false; }

    return true;
}

// TODO:: Implement basic tensor operations
b32 tensor_sub(Tensor* out, const Tensor* a, const Tensor* b);

b32 tensor_mul(Tensor* out, const Tensor* a, const Tensor* b);

b32 tensor_div(Tensor* out, const Tensor* a, const Tensor* b);

                                                                                

b32 tensor_matmul(Tensor* out, const Tensor* a, const Tensor* b);

b32 tensor_reshape(Tensor* out, const Tensor* a, const u32* size, u32 dimensions);

b32 tensor_transpose(Tensor* out, const Tensor* tensor);

                                                                                

b32 tensor_sum(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);

b32 tensor_mean(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);

b32 tensor_max(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);

