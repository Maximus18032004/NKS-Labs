#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define IN_SIZE 784
#define OUT_SIZE 10
#define SIDE 28
#define LR 0.5f
#define M_PI 3.14159265f

__device__ float sigmoid(float z)
{
    return 1.0f / (1.0f + expf(-z));
}

__global__ void forward_kernel(const float* x, const float* w, const float* b, float* y)
{
    int i = threadIdx.x;

    if (i < OUT_SIZE)
    {
        float sum = 0.0f;

        for (int j = 0; j < IN_SIZE; j++)
        {
            sum += x[j] * w[i * IN_SIZE + j];
        }

        sum += b[i];
        y[i] = sigmoid(sum);
    }
}

__global__ void train_kernel(const float* x, float* w, float* b, const float* y, int target)
{
    int out_idx = blockIdx.x;
    int in_idx = threadIdx.x;

    if (out_idx < OUT_SIZE && in_idx < IN_SIZE)
    {
        float t = (out_idx == target) ? 1.0f : 0.0f;
        float delta = (y[out_idx] - t) * y[out_idx] * (1.0f - y[out_idx]);

        int w_idx = out_idx * IN_SIZE + in_idx;
        w[w_idx] -= LR * delta * x[in_idx];

        if (in_idx == 0)
        {
            atomicAdd(&b[out_idx], -LR * delta);
        }
    }
}

void init_he(float* w, int size, int n_in)
{
    float std_dev = sqrtf(2.0f / (float)n_in);

    for (int i = 0; i < size; i++)
    {
        float u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
        float u2 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);

        float normal = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
        w[i] = normal * std_dev;
    }
}

int main()
{
    srafnd((unsigned int)time(NULL));

    float *x, *w, *b, *y;

    cudaMallocManaged(&x, IN_SIZE * sizeof(float));
    cudaMallocManaged(&w, IN_SIZE * OUT_SIZE * sizeof(float));
    cudaMallocManaged(&b, OUT_SIZE * sizeof(float));
    cudaMallocManaged(&y, OUT_SIZE * sizeof(float));

    printf("Input Image (Digit 1):\n");
    for (int i = 0; i < IN_SIZE; i++)
    {
        int col = i % SIDE;
        x[i] = (col == SIDE / 2) ? 1.0f : 0.0f;

        printf(x[i] > 0 ? "#" : ".");
        if (col == SIDE - 1)
            printf("\n");
    }

    init_he(w, IN_SIZE * OUT_SIZE, IN_SIZE);

    for (int i = 0; i < OUT_SIZE; i++)
    {
        b[i] = 0.0f;
    }

    int target_digit = 1;

    printf("\nStarting Training (10 iterations)...\n");

    for (int epoch = 0; epoch < 100; epoch++)
    {
        forward_kernel<<<1, OUT_SIZE>>>(x, w, b, y);
        cudaDeviceSynchronize();

        train_kernel<<<OUT_SIZE, IN_SIZE>>>(x, w, b, y, target_digit);
        cudaDeviceSynchronize();

        float loss = 0.5f * powf(1.0f - y[target_digit], 2.0f);

        printf("Iteration %d | Prediction for '1': %.6f | Loss: %.6f\n",
               epoch,
               y[target_digit],
               loss);
    }

    cudaFree(x);
    cudaFree(w);
    cudaFree(b);
    cudaFree(y);

    printf("\nTraining finished.\n");
    return 0;
}