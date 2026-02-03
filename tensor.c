#include "base.h"

#include "arena.h"
#include "arena.c"

                                                                                

typedef enum {
    SCALAR = 0,
    VECTOR = 1,
    MATRIX = 2,
    TENSOR_3D = 3
} tensor_type;

typedef struct {
    f32* data;
    u64 size;
    u32* shape;
    u32 dimensions;
    u32* stride;
} Tensor;

                                                                                

Tensor* tensor_create(mem_arena* arena, u32* shape, u32 dimensions);
b32 tensor_fill(Tensor* tensor, f32* data);

                                                                                

// Arithmetic operations
b32 tensor_add(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_sub(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_mul(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_div(Tensor* out, const Tensor* a, const Tensor* b);

                                                                                

b32 tensor_matmul(Tensor* out, const Tensor* a, const Tensor* b);
b32 tensor_reshape(Tensor* out, const Tensor* tensor, u32* size, u32 dimensions);
b32 tensor_transpose(Tensor* out, const Tensor* tensor);

                                                                                

b32 tensor_sum(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);
b32 tensor_mean(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);
b32 tensor_max(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions);

                                                                                

b32 relu(Tensor* out, const Tensor* tensor);
b32 sigmoid(Tensor* out, const Tensor* tensor);
b32 tensor_tanh(Tensor* out, const Tensor* tensor);
b32 gelu(Tensor* out, const Tensor* tensor);
b32 softmax(Tensor* out, const Tensor* tensor);

                                                                                

void debug_print_matrix(Tensor* t) {
    if (t->dimensions == 2) {
        u32 rows = t->shape[0];
        u32 cols = t->shape[1];
        for (u32 i = 0; i < rows; i++) {
            for (u32 j = 0; j < cols; j++) {
                printf("%f, ", t->data[i * cols + j]);
            }
            printf("\n");
        }
    }
}

                                                                                

int main() {
    printf("Saul's Tensor Library\n");
    mem_arena* perm_arena = arena_create(GiB(1), MiB(1));
    
    printf("Test: tensor_add\n");
    
    u32 shape[] = {4, 2};
    Tensor* alpha = tensor_create(perm_arena, shape, MATRIX);
    Tensor* beta = tensor_create(perm_arena, shape, MATRIX);

    Tensor* gamma = tensor_create(perm_arena, shape, MATRIX);

    f32 a_data[] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
    f32 b_data[] = {7.0, 8.0, 9.0, 10.0, 11.0, 12.0};

    tensor_fill(alpha, a_data);
    tensor_fill(beta, b_data);

    
    printf("Test transpose function: \n");
    printf("Matrix alpha: \n");
    debug_print_matrix(alpha);
    u32 d_shape[] = {shape[1], shape[0]};
    Tensor* delta = tensor_create(perm_arena, d_shape, MATRIX);

    tensor_transpose(delta, alpha);

    printf("Matrix delta: \n");
    debug_print_matrix(delta);

    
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

    tensor->stride = PUSH_ARRAY(arena, u32, dimensions);
    tensor->stride[dimensions - 1] = 1;
    for (u32 i = dimensions - 2; i >= 0; i--) {
        tensor->stride[i] = tensor->stride[i + 1] * tensor->shape[i + 1];
    }

    u64 size = 1;
    for (u32 i = 0; i < dimensions; i++) {
        size *= (u64)tensor->shape[i];
    }
    tensor->size = size;

    tensor->data = PUSH_ARRAY(arena, f32, size);

    return tensor;
}

b32 tensor_fill(Tensor* tensor, f32* data) {
    for (u64 i = 0; i < tensor->size; i++) {
        tensor->data[i] = data[i];
    }

    return true;
}

                                                                                
// ARITHMETIC
                                                                                

b32 tensor_add(Tensor* out, const Tensor* a, const Tensor* b) {
    // Default behavoir - Same dimensions, same size
    if (a->dimensions == b->dimensions && out->dimensions == a->dimensions && a->size == b->size) {
        for (u32 i = 0; i < a->dimensions; i++) {
            if (a->shape[i] != b->shape[i]) { return false; }
            if (out->shape[i] != a->shape[i]) { return false; }
        }

        for (u64 i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] + b->data[i];
        }

        return true;
    }

    // Scalar broadcasting
    else {
        if (a->size == 1) {
            if (out->dimensions != b->dimensions) { return false; }
            for (u32 i = 0; i < b->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            f32 scalar = a->data[0];
            for (u64 i = 0; i < b->size; i++) {
                out->data[i] = b->data[i] + scalar;
            }
            return true;
        }
        if (b->size == 1) {
            if (out->dimensions != a->dimensions) { return false; }
            for (u32 i = 0; i < a->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            f32 scalar = b->data[0];
            for (u64 i = 0; i < a->size; i++) {
                out->data[i] = a->data[i] + scalar;
            }
            return true;
        }

        // Vector broadcasting
        if (out->dimensions == a->dimensions && b->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (b->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = a->data[i] + b->data[j];
            }
        }
        if (out->dimensions == b->dimensions && a->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (a->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = b->data[i] + a->data[j];
            }
        }
    }

    return false;
}

b32 tensor_sub(Tensor* out, const Tensor* a, const Tensor* b) {
    // Default behavoir - Same dimensions, same size
    if (a->dimensions == b->dimensions && out->dimensions == a->dimensions && a->size == b->size) {
        for (u32 i = 0; i < a->dimensions; i++) {
            if (a->shape[i] != b->shape[i]) { return false; }
            if (out->shape[i] != a->shape[i]) { return false; }
        }

        for (u64 i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] - b->data[i];
        }

        return true;
    }

    // Scalar broadcasting
    else {
        if (a->size == 1) {
            if (out->dimensions != b->dimensions) { return false; }
            for (u32 i = 0; i < b->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            f32 scalar = a->data[0];
            for (u64 i = 0; i < b->size; i++) {
                out->data[i] = b->data[i] - scalar;
            }
            return true;
        }
        if (b->size == 1) {
            if (out->dimensions != a->dimensions) { return false; }
            for (u32 i = 0; i < a->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            f32 scalar = b->data[0];
            for (u64 i = 0; i < a->size; i++) {
                out->data[i] = a->data[i] - scalar;
            }
            return true;
        }

        // Vector broadcasting
        if (out->dimensions == a->dimensions && b->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (b->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = a->data[i] - b->data[j];
            }
        }
        if (out->dimensions == b->dimensions && a->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (a->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = b->data[i] - a->data[j];
            }
        }
    }

    return false;
}

b32 tensor_mul(Tensor* out, const Tensor* a, const Tensor* b) {
    // Default behavoir - Same dimensions, same size
    if (a->dimensions == b->dimensions && out->dimensions == a->dimensions && a->size == b->size) {
        for (u32 i = 0; i < a->dimensions; i++) {
            if (a->shape[i] != b->shape[i]) { return false; }
            if (out->shape[i] != a->shape[i]) { return false; }
        }

        for (u64 i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] * b->data[i];
        }

        return true;
    }

    // Scalar broadcasting
    else {
        if (a->size == 1) {
            if (out->dimensions != b->dimensions) { return false; }
            for (u32 i = 0; i < b->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            f32 scalar = a->data[0];
            for (u64 i = 0; i < b->size; i++) {
                out->data[i] = b->data[i] * scalar;
            }
            return true;
        }
        if (b->size == 1) {
            if (out->dimensions != a->dimensions) { return false; }
            for (u32 i = 0; i < a->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            f32 scalar = b->data[0];
            for (u64 i = 0; i < a->size; i++) {
                out->data[i] = a->data[i] * scalar;
            }
            return true;
        }

        // Vector broadcasting
        if (out->dimensions == a->dimensions && b->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (b->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = a->data[i] * b->data[j];
            }
        }
        if (out->dimensions == b->dimensions && a->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (a->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = b->data[i] * a->data[j];
            }
        }
    }

    return false;
}

b32 tensor_div(Tensor* out, const Tensor* a, const Tensor* b) {
    // Default behavoir - Same dimensions, same size
    if (a->dimensions == b->dimensions && out->dimensions == a->dimensions && a->size == b->size) {
        for (u32 i = 0; i < a->dimensions; i++) {
            if (a->shape[i] != b->shape[i]) { return false; }
            if (out->shape[i] != a->shape[i]) { return false; }
        }

        for (u64 i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] / b->data[i];
        }
        return true;
    }

    // Scalar broadcasting
    else {
        if (a->size == 1) {
            if (out->dimensions != b->dimensions) { return false; }
            for (u32 i = 0; i < b->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            f32 scalar = a->data[0];
            for (u64 i = 0; i < b->size; i++) {
                out->data[i] = b->data[i] / scalar;
            }
            return true;
        }
        if (b->size == 1) {
            if (out->dimensions != a->dimensions) { return false; }
            for (u32 i = 0; i < a->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            f32 scalar = b->data[0];
            for (u64 i = 0; i < a->size; i++) {
                out->data[i] = a->data[i] / scalar;
            }
            return true;
        }

        // Vector broadcasting
        if (out->dimensions == a->dimensions && b->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != a->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (b->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = a->data[i] / b->data[j];
            }
        }
        if (out->dimensions == b->dimensions && a->dimensions == 1) {
            for (u32 i = 0; i < out->dimensions; i++) {
                if (out->shape[i] != b->shape[i]) { return false; }
            }

            u32 highest_dimension_index = out->dimensions - 1; 
            u32 highest_dimenstion_shape = out->shape[highest_dimension_index];
            if (a->shape[0] != highest_dimenstion_shape) { return false; }

            for (u64 i = 0; i < out->size; i++) {
                u64 j = i % (u64)highest_dimenstion_shape;
                out->data[i] = b->data[i] / a->data[j];
            }
        }
    }

    return false;
}

                                                                                
// TRANSFORMATION
                                                                                

b32 tensor_matmul(Tensor* out, const Tensor* a, const Tensor* b) {
    // For 2-dimensional matricies a, b
    if (a->dimensions == 2 && b->dimensions == 2) {
        if (out->dimensions != 2) { return false; }

        if (a->shape[1] != b->shape[0]) { return false; }
        if (out->shape[0] != a->shape[0]) { return false; }
        if (out->shape[1] != b->shape[1]) { return false; }

        for (u64 i = 0; i < out->shape[0]; i++) {
            for (u64 j = 0; j < out->shape[1]; j++) {
                f32 sum = 0.0f;
                for (u64 k = 0; k < a->shape[1]; k++) {
                    sum += a->data[k + i * a->shape[1]] * b->data[j + k * b->shape[1]];
                }
                out->data[j + i * out->shape[1]] = sum;
            }
        }

        return true;
    }

    return false;
}

b32 tensor_reshape(Tensor* out, const Tensor* tensor, u32* shape, u32 dimensions) {
    u64 new_size = 1;
    for (u32 i = 0; i < dimensions; i++) {
        new_size *= shape[i];
    }
    if (tensor->size != new_size) { return false; }

    out->data = tensor->data;
    out->shape = shape;
    out->dimensions = dimensions;
    out->size = new_size;

    return true;
}

b32 tensor_transpose(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size) { return false; }

    if (tensor->dimensions == 2) {
        u32 rows = tensor->shape[0];
        u32 cols = tensor->shape[1];

        u32 out_rows = out->shape[0];
        u32 out_cols = out->shape[1];

        for (u64 i = 0; i < tensor->size; i++) {
            // 0, 1,     ->      0, 2, 4 
            // 2, 3              1, 3, 5
            // 4, 5
            //
            // 0,1,2,3,4,5     ->    0,2,4,1,3,5

            u32 idx_row = i / cols;
            u32 idx_col = i % cols;

            out->data[out_cols * (idx_col) + idx_row] = tensor->data[i];
        }
        return true;
    }

    return false;
}

                                                                                

b32 tensor_sum(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions) {
    if (axis > tensor->dimensions) { return false; }

    if (axis == -1) {
        f32 sum = 0.0f;
        for (u64 i = 0; i < tensor->size; i++) {
            sum += tensor->data[i];
        }
        out->data[0] = sum;
    }

    return true;
}

b32 tensor_mean(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions) {
    if (axis > tensor->dimensions) { return false; }

    if (axis == -1) {
        f32 sum = 0.0f;
        for (u64 i = 0; i < tensor->size; i++) {
            sum += tensor->data[i];
        }
        f32 mean = sum / (f32)tensor->size;
        out->data[0] = mean;
    }

    return true;
}

b32 tensor_max(Tensor* out, const Tensor* tensor, u32 axis, b32 keep_dimensions) {
    if (axis > tensor->dimensions) { return false; }

    if (axis == -1) {
        f32 max = tensor->data[0];
        for (u64 i = 0; i < tensor->size; i++) {
            if (tensor->data[i] > max) {
                max = tensor->data[i];
            }
        }
        out->data[0] = max;
    }

    return true;
}

                                                                                
// ACTIVATION FUNCTIONS
                                                                                

b32 relu(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    for (u64 i = 0; i < tensor->size; i++) {
        out->data[i] = MAX(tensor->data[i], 0);
    }

    return true;
}

b32 sigmoid(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    // TODO: Sigmoid function

    return true;
}

b32 tensor_tanh(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    for (u64 i = 0; i < tensor->size; i++) {
        out->data[i] = tanhf(tensor->data[i]);
    }

    return true;
}

b32 gelu(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    // TODO: GELU Function

    return true;
}

b32 softmax(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    // TODO: Softmas Function

    return true;
}

                                                                                




