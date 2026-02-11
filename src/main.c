#include "tensor.h"
#include "model.h"

#include <raylib.h>

int main() {
    printf("Saul's Tensor Library\n");

    mem_arena* test_arena = arena_create(GiB(1), MiB(1));

                                                                                

    // Lets make a tensor and perform ReLU on it.

    // First, lets make a tensor of shape {2, 3} and fill it with some values.
    f32 values[] = {
        -1.0f, 2.0f, -3.0f,
        4.0f, -5.0f, 6.0f
    };

    Tensor* our_tensor = tensor_create(test_arena, (u32[]){2, 3}, 2);
    our_tensor->data = values;

    printf("Input tensor:\n");
    debug_print_matrix(our_tensor);

    Tensor* relu_output = tensor_create(test_arena, (u32[]){2, 3}, 2);

    b32 relu_ok = relu(relu_output, our_tensor);

    if (relu_ok) {
        printf("Output tensor after ReLU:\n");
        debug_print_matrix(relu_output);
    }

    Tensor* sigmoid_output = tensor_create(test_arena, (u32[]){2, 3}, 2);

    b32 sigmoid_ok = sigmoid(sigmoid_output, our_tensor);

    if (sigmoid_ok) {
        printf("Output tensor after sigmoid:\n");
        debug_print_matrix(sigmoid_output);
    }

    f32 logits[] = {1.0f, 2.0f, 3.0f};
    Tensor* logits_tensor = tensor_create(test_arena, (u32[]){3}, 1);
    logits_tensor->data = logits;

    Tensor* softmax_output = tensor_create(test_arena, (u32[]){3}, 1);

    b32 softmax_ok = softmax(softmax_output, logits_tensor);

    if (softmax_ok) {
        printf("Output tensor after softmax:\n");
        debug_print_matrix(softmax_output);
    }

    run_mnist_training();

                                                                                

    arena_destroy(test_arena);
    return 0;
}
