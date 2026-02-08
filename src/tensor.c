#include "tensor.h"

// Tensor library - Saul Dugan 2026

                                                                                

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
    } else {
        for (u64 i = 0; i < t->size; i++) {
            printf("%f, ", t->data[i]);
        }
        printf("\n");
    }
}

                                                                                

Tensor* tensor_create(mem_arena* arena, u32* shape, u32 dimensions) {
    Tensor* tensor = PUSH_STRUCT(arena, Tensor);

    if (dimensions == 0) {
        // Normalize scalars to a 1D tensor of shape {1}.
        dimensions = 1;
    }

    tensor->dimensions = dimensions;

    tensor->shape = PUSH_ARRAY(arena, u32, dimensions);
    if (shape == NULL) {
        for (u32 i = 0; i < dimensions; i++) {
            tensor->shape[i] = 1;
        }
    } else {
        for (u32 i = 0; i < dimensions; i++) {
            // Avoid zero-sized dimensions; treat as scalar-ish.
            tensor->shape[i] = shape[i] == 0 ? 1 : shape[i];
        }
    }

    tensor->stride = PUSH_ARRAY(arena, u32, dimensions);
    tensor->stride[dimensions - 1] = 1;
    if (dimensions > 1) {
        for (i32 i = (i32)dimensions - 2; i >= 0; --i) {
            tensor->stride[i] = tensor->stride[i + 1] * tensor->shape[i + 1];
        }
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
            return true;
        }
        else if (out->dimensions == b->dimensions && a->dimensions == 1) {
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
            return true;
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
            return true;
        }
        else if (out->dimensions == b->dimensions && a->dimensions == 1) {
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
            return true;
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
            return true;
        }
        else if (out->dimensions == b->dimensions && a->dimensions == 1) {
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
            return true;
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
            return true;
        }
        else if (out->dimensions == b->dimensions && a->dimensions == 1) {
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
            return true;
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

    if (out->dimensions != dimensions) { return false; }
    if (out->shape == NULL || out->stride == NULL) { return false; }

    out->data = tensor->data;
    out->size = new_size;

    for (u32 i = 0; i < dimensions; i++) {
        out->shape[i] = shape[i];
    }

    out->stride[dimensions - 1] = 1;
    if (dimensions > 1) {
        for (i32 i = (i32)dimensions - 2; i >= 0; --i) {
            out->stride[i] = out->stride[i + 1] * out->shape[i + 1];
        }
    }

    return true;
}

b32 tensor_transpose(Tensor* out, const Tensor* tensor) {
    if (tensor->dimensions != 2 || out->dimensions != 2) { return false; }
    if (out->size != tensor->size) { return false; }

    u32 rows = tensor->shape[0];
    u32 cols = tensor->shape[1];
    if (out->shape[0] != cols) { return false; }
    if (out->shape[1] != rows) { return false; }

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

                                                                                

b32 tensor_sum(Tensor* out, const Tensor* tensor, i32 axis, b32 keep_dimensions) {
    if (keep_dimensions) { return false; }
    if (axis < -1 || axis >= (i32)tensor->dimensions) { return false; }

    if (axis == -1) {
        if (out->size != 1) { return false; }
        f32 sum = 0.0f;
        for (u64 i = 0; i < tensor->size; i++) {
            sum += tensor->data[i];
        }
        out->data[0] = sum;
        return true;
    }

    if (tensor->dimensions != 2) { return false; }

    u32 rows = tensor->shape[0];
    u32 cols = tensor->shape[1];

    if (axis == 0) {
        if (out->dimensions != 1 || out->shape[0] != cols) { return false; }
        for (u32 j = 0; j < cols; j++) {
            f32 sum = 0.0f;
            for (u32 i = 0; i < rows; i++) {
                sum += tensor->data[i * cols + j];
            }
            out->data[j] = sum;
        }
        return true;
    }

    if (axis == 1) {
        if (out->dimensions != 1 || out->shape[0] != rows) { return false; }
        for (u32 i = 0; i < rows; i++) {
            f32 sum = 0.0f;
            for (u32 j = 0; j < cols; j++) {
                sum += tensor->data[i * cols + j];
            }
            out->data[i] = sum;
        }
        return true;
    }

    return false;
}

b32 tensor_mean(Tensor* out, const Tensor* tensor, i32 axis, b32 keep_dimensions) {
    if (keep_dimensions) { return false; }
    if (axis < -1 || axis >= (i32)tensor->dimensions) { return false; }

    if (axis == -1) {
        if (out->size != 1) { return false; }
        f32 sum = 0.0f;
        for (u64 i = 0; i < tensor->size; i++) {
            sum += tensor->data[i];
        }
        out->data[0] = sum / (f32)tensor->size;
        return true;
    }

    if (tensor->dimensions != 2) { return false; }

    u32 rows = tensor->shape[0];
    u32 cols = tensor->shape[1];

    if (axis == 0) {
        if (out->dimensions != 1 || out->shape[0] != cols) { return false; }
        for (u32 j = 0; j < cols; j++) {
            f32 sum = 0.0f;
            for (u32 i = 0; i < rows; i++) {
                sum += tensor->data[i * cols + j];
            }
            out->data[j] = sum / (f32)rows;
        }
        return true;
    }

    if (axis == 1) {
        if (out->dimensions != 1 || out->shape[0] != rows) { return false; }
        for (u32 i = 0; i < rows; i++) {
            f32 sum = 0.0f;
            for (u32 j = 0; j < cols; j++) {
                sum += tensor->data[i * cols + j];
            }
            out->data[i] = sum / (f32)cols;
        }
        return true;
    }

    return false;
}

b32 tensor_max(Tensor* out, const Tensor* tensor, i32 axis, b32 keep_dimensions) {
    if (keep_dimensions) { return false; }
    if (axis < -1 || axis >= (i32)tensor->dimensions) { return false; }

    if (axis == -1) {
        if (out->size != 1) { return false; }
        f32 max = tensor->data[0];
        for (u64 i = 1; i < tensor->size; i++) {
            if (tensor->data[i] > max) {
                max = tensor->data[i];
            }
        }
        out->data[0] = max;
        return true;
    }

    if (tensor->dimensions != 2) { return false; }

    u32 rows = tensor->shape[0];
    u32 cols = tensor->shape[1];

    if (axis == 0) {
        if (out->dimensions != 1 || out->shape[0] != cols) { return false; }
        for (u32 j = 0; j < cols; j++) {
            f32 max = tensor->data[j];
            for (u32 i = 1; i < rows; i++) {
                f32 v = tensor->data[i * cols + j];
                if (v > max) {
                    max = v;
                }
            }
            out->data[j] = max;
        }
        return true;
    }

    if (axis == 1) {
        if (out->dimensions != 1 || out->shape[0] != rows) { return false; }
        for (u32 i = 0; i < rows; i++) {
            f32 max = tensor->data[i * cols];
            for (u32 j = 1; j < cols; j++) {
                f32 v = tensor->data[i * cols + j];
                if (v > max) {
                    max = v;
                }
            }
            out->data[i] = max;
        }
        return true;
    }

    return false;
}

                                                                                
// ACTIVATION FUNCTIONS
                                                                                

b32 relu(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    for (u64 i = 0; i < tensor->size; i++) {
        out->data[i] = MAX(tensor->data[i], 0.0f);
    }

    return true;
}

b32 sigmoid(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    for (u64 i = 0; i < tensor->size; i++) {
        f32 x = tensor->data[i];
        if (x >= 0.0f) {
            out->data[i] = 1.0f / (1.0f + expf(-x));
        } else {
            f32 ex = expf(x);
            out->data[i] = ex / (1.0f + ex);
        }
    }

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

    // tanh approximation (common in ML implementations)
    const f32 sqrt_2_over_pi = 0.7978845608028654f;
    for (u64 i = 0; i < tensor->size; i++) {
        f32 x = tensor->data[i];
        out->data[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
    }

    return true;
}

b32 softmax(Tensor* out, const Tensor* tensor) {
    if (out->size != tensor->size || out->dimensions != tensor->dimensions) {
        return false;
    }

    for (u32 d = 0; d < tensor->dimensions; d++) {
        if (out->shape[d] != tensor->shape[d]) {
            return false;
        }
    }

    if (tensor->dimensions == 1) {
        u32 n = tensor->shape[0];
        if (n == 0) { return false; }

        f32 max = tensor->data[0];
        for (u32 i = 1; i < n; i++) {
            f32 v = tensor->data[i];
            if (v > max) { max = v; }
        }

        f32 sum = 0.0f;
        for (u32 i = 0; i < n; i++) {
            f32 e = expf(tensor->data[i] - max);
            out->data[i] = e;
            sum += e;
        }
        if (sum == 0.0f) { return false; }

        for (u32 i = 0; i < n; i++) {
            out->data[i] /= sum;
        }
        return true;
    }

    if (tensor->dimensions == 2) {
        u32 rows = tensor->shape[0];
        u32 cols = tensor->shape[1];
        if (cols == 0) { return false; }

        for (u32 r = 0; r < rows; r++) {
            u64 row_off = (u64)r * (u64)cols;

            f32 max = tensor->data[row_off];
            for (u32 c = 1; c < cols; c++) {
                f32 v = tensor->data[row_off + c];
                if (v > max) { max = v; }
            }

            f32 sum = 0.0f;
            for (u32 c = 0; c < cols; c++) {
                f32 e = expf(tensor->data[row_off + c] - max);
                out->data[row_off + c] = e;
                sum += e;
            }
            if (sum == 0.0f) { return false; }

            for (u32 c = 0; c < cols; c++) {
                out->data[row_off + c] /= sum;
            }
        }
        return true;
    }

    return false;
}

                                                                                
