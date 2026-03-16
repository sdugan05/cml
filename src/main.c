#include "tensor.h"
#include "model.h"
#include "util.h"

#include <raylib.h>

#define RAYGUI_IMPLEMENTATION
#include "raygui.h"

void demo();

void draw_matrix(Tensor* tensor, int x, int y, f32 alpha, f32 beta, f32 gamma) {
    // This is a very basic function to draw a tensor as a grid of rectangles.
    // It assumes the tensor is 2D and has a small shape for demonstration purposes.

    if (tensor->dimensions != 2) {
        DrawText("Only 2D tensors can be visualized!", x, y, 20, RED);
        return;
    }

    u32 rows = tensor->shape[0];
    u32 cols = tensor->shape[1];
    f32* data = (f32*)tensor->data;

    int cell_size = 64;
    f32 sigmoid_data[rows * cols];
    u32 sigmoid_shape[] = {rows, cols};
    Tensor sigmoid_output = {
        .data = sigmoid_data,
        .shape = sigmoid_shape,
        .stride = (u32[]){cols, 1},
        .size = rows * cols,
        .dimensions = 2
    };
    tensor_tanh(&sigmoid_output, tensor);

    for (u32 i = 0; i < rows; i++) {
        for (u32 j = 0; j < cols; j++) {
            f32 value = data[i * cols + j];
            Color cell_color = (Color)
                {
                sinf(sigmoid_output.data[i * cols + j]* 2 * M_PI) * 255 * alpha,
                sinf(sigmoid_output.data[i * cols + j]* 2 * M_PI + ( ( 2 * M_PI ) / 3 )) * 255 * beta,
                sinf(sigmoid_output.data[i * cols + j]* 2 * M_PI + ( ( 4 * M_PI ) / 3 )) * 255 * gamma,
                255
                };
            // print rgb values for debugging
            DrawRectangle(x + j * cell_size, y + i * cell_size, cell_size - 2, cell_size - 2, cell_color);
            DrawText(TextFormat("%.2f", value), x + j * cell_size + 5, y + i * cell_size + 5, 20, BLACK);
        }
    }
}

int main() {
    printf("Saul's Tensor Library\n");

    // Test some tensor operations.
    // demo();

                                                                                

    // Pre loop initialization
    mem_arena* test_arena = arena_create(GiB(1), MiB(1));
    Tensor* test_tensor = tensor_create(test_arena, (u32[]){2, 3}, 2);
    test_tensor->data = (f32[]){
        -1.0f, 2.0f, -3.0f,
        4.0f, -5.0f, 6.0f
    };
    // some bigger tensor for testing
    Tensor* big_tensor = tensor_create(test_arena, (u32[]){10, 10}, 2);
    // data with values between -4 and 4 (copilot: generate all 100 values)
    f32 big_tensor_data[10*10];
    // use for loop to generate data
    for (u32 i = 0; i < 100; i++) {
        big_tensor_data[i] = (f32)(sinf(i)) * 3;
    }
    big_tensor->data = big_tensor_data;

    f32 alpha = 0.5f;
    f32 beta = 0.5f;
    f32 gamma = 0.5f;


                                                                                

    // Network visualization using raylib.
    InitWindow(1600, 900, "Tensor Visualization");
    SetTargetFPS(60);
    while (!WindowShouldClose()) 
    {
        BeginDrawing();
        ClearBackground(RAYWHITE);
        DrawText("Check the console for tensor outputs!", 10, 10, 20, DARKGRAY);

        
        // Okay so what do i need to do here?

        {
            // add three slides to control the alpha, beta, and gamma values for the color mapping
            GuiSliderBar((Rectangle){1200, 40, 200, 20}, "Alpha", TextFormat("%.2f", alpha), &alpha, 0.0f, 1.0f);
            GuiSliderBar((Rectangle){1200, 70, 200, 20}, "Beta", TextFormat("%.2f", beta), &beta, 0.0f, 1.0f);
            GuiSliderBar((Rectangle){1200, 100, 200, 20}, "Gamma", TextFormat("%.2f", gamma), &gamma, 0.0f, 1.0f);

            draw_matrix(test_tensor, 100, 100, alpha, beta, gamma);
            draw_matrix(big_tensor, 500, 100, alpha, beta, gamma);


        }

        

        EndDrawing();
    }
    // i love god! 
    
    CloseWindow();

                                                                                

    return 0;
}


void demo() {
    // Create a memory arena for our tensors to live in. This is lots of space and the tensors are very happy.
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

    arena_destroy(test_arena);
}
