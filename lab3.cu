#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <cuda_runtime.h>

// --- ГИПЕРПАРАМЕТРЫ МОДЕЛИ ---
#define MAX_VOCAB 1024
#define MAX_TOKEN_LEN 32
#define EMBED_DIM 64
#define CONTEXT_LEN 16
#define LEARNING_RATE 0.001f
#define EPOCHS 2000
#define MAX_TOKENS 2048

// Размер плитки для shared memory
#define TILE 16

// --- СТРУКТУРЫ ДАННЫХ ---
typedef struct {
    char words[MAX_VOCAB][MAX_TOKEN_LEN];
    int size;
} Vocabulary;

// --- ГЛОБАЛЬНЫЕ УКАЗАТЕЛИ ---
// Веса модели
float *d_W_embed, *d_W_q, *d_W_k, *d_W_v, *d_W_out;

// Градиенты
float *d_dW_embed, *d_dW_q, *d_dW_k, *d_dW_v, *d_dW_out;

// Активации и промежуточные буферы
float *d_X, *d_q, *d_k, *d_v, *d_attn_out, *d_logits;
float *d_attn_probs;
float *d_logits_grad, *d_attn_error, *d_dq, *d_dk, *d_dv;
float *d_dX_q, *d_dX_k, *d_dX_v, *d_dX;

// Входное окно токенов
int *d_tokens_window;

// --- ФУНКЦИИ ПРЕПРОЦЕССИНГА НА CPU ---
int get_token_id(Vocabulary *vocab, char *word) {
    for (int i = 0; i < vocab->size; i++) {
        if (strcmp(vocab->words[i], word) == 0) return i;
    }

    if (vocab->size < MAX_VOCAB) {
        strcpy(vocab->words[vocab->size], word);
        return vocab->size++;
    }

    return -1;
}

void init_weights_managed(float* ptr, size_t size_bytes) {
    size_t n = size_bytes / sizeof(float);
    for (size_t i = 0; i < n; i++) {
        ptr[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s -> %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

// --- ВСПОМОГАТЕЛЬНЫЕ CUDA-ЯДРА ---
__global__ void zero_kernel(float *arr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) arr[idx] = 0.0f;
}

__global__ void add_tensors3(float *a, float *b, float *c, float *out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx] + c[idx];
    }
}

__global__ void embedding_forward(const int *tokens, const float *W_embed, float *X,
                                  int seq_len, int dim) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < seq_len && col < dim) {
        int token_id = tokens[row];
        X[row * dim + col] = W_embed[token_id * dim + col];
    }
}

__global__ void embedding_backward(const int *tokens, const float *dX, float *dW_embed,
                                   int seq_len, int dim) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < seq_len && col < dim) {
        int token_id = tokens[row];
        atomicAdd(&dW_embed[token_id * dim + col], dX[row * dim + col]);
    }
}

// --- ЯДРА CUDA ---

// ЗАДАНИЕ №1: SGD
__global__ void sgd_step_kernel(float* w, float* dw, int size, float lr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        w[idx] -= lr * dw[idx];
        dw[idx] = 0.0f;
    }
}

// ЗАДАНИЕ №2: Scaled Dot-Product Attention
__global__ void attention_forward(float* Q, float* K, float* V, float* probs, float* out,
                                  int seq_len, int dim) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float scores[CONTEXT_LEN][CONTEXT_LEN];

    for (int i = 0; i < seq_len; i++) {
        float max_score = -1e30f;

        for (int j = 0; j < seq_len; j++) {
            if (j > i) {
                scores[i][j] = -1e30f; // causal mask
                continue;
            }

            float dot = 0.0f;
            for (int d = 0; d < dim; d++) {
                dot += Q[i * dim + d] * K[j * dim + d];
            }
            dot /= sqrtf((float)dim);
            scores[i][j] = dot;

            if (dot > max_score) {
                max_score = dot;
            }
        }

        float sum_exp = 0.0f;
        for (int j = 0; j <= i; j++) {
            sum_exp += expf(scores[i][j] - max_score);
        }

        for (int j = 0; j < seq_len; j++) {
            float p = 0.0f;
            if (j <= i) {
                p = expf(scores[i][j] - max_score) / sum_exp;
            }
            probs[i * seq_len + j] = p;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        for (int d = 0; d < dim; d++) {
            float sum = 0.0f;
            for (int j = 0; j < seq_len; j++) {
                sum += probs[i * seq_len + j] * V[j * dim + d];
            }
            out[i * dim + d] = sum;
        }
    }
}

// ЗАДАНИЕ №3: Cross-Entropy Backward
__global__ void cross_entropy_backward(float* logits, int next_token_id, float* d_logits, int vocab_size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= vocab_size) return;

    int row = CONTEXT_LEN - 1;
    float* last_logits = logits + row * MAX_VOCAB;

    __shared__ float max_val;
    __shared__ float sum_exp;

    if (threadIdx.x == 0) {
        float m = -FLT_MAX;
        for (int k = 0; k < vocab_size; k++) {
            if (last_logits[k] > m) m = last_logits[k];
        }
        max_val = m;

        float s = 0.0f;
        for (int k = 0; k < vocab_size; k++) {
            s += expf(last_logits[k] - max_val);
        }
        sum_exp = s;
    }
    __syncthreads();

    float prob = expf(last_logits[j] - max_val) / sum_exp;
    float target = (j == next_token_id) ? 1.0f : 0.0f;

    d_logits[row * MAX_VOCAB + j] = prob - target;
}

// ЗАДАНИЕ №4: Универсальное матричное умножение через shared memory
__global__ void matmul_forward(float* A, float* B, float* C, int N, int M, int P) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (M + TILE - 1) / TILE; t++) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        if (row < N && a_col < M) {
            As[threadIdx.y][threadIdx.x] = A[row * M + a_col];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (b_row < M && col < P) {
            Bs[threadIdx.y][threadIdx.x] = B[b_row * P + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < P) {
        C[row * P + col] = sum;
    }
}

// dW = A^T * dC
__global__ void matmul_backward_weights(float* A, float* dC, float* dW, int N, int M, int P) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y; // M
    int col = blockIdx.x * TILE + threadIdx.x; // P

    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
        int n_idx_a = t * TILE + threadIdx.x;
        int n_idx_b = t * TILE + threadIdx.y;

        if (row < M && n_idx_a < N) {
            As[threadIdx.y][threadIdx.x] = A[n_idx_a * M + row];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (n_idx_b < N && col < P) {
            Bs[threadIdx.y][threadIdx.x] = dC[n_idx_b * P + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < P) {
        dW[row * P + col] += sum;
    }
}

// dA = dC * B^T
__global__ void matmul_backward_input(float* dC, float* B, float* dA, int N, int M, int P) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y; // N
    int col = blockIdx.x * TILE + threadIdx.x; // M

    float sum = 0.0f;

    for (int t = 0; t < (P + TILE - 1) / TILE; t++) {
        int p_idx_a = t * TILE + threadIdx.x;
        int p_idx_b = t * TILE + threadIdx.y;

        if (row < N && p_idx_a < P) {
            As[threadIdx.y][threadIdx.x] = dC[row * P + p_idx_a];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < M && p_idx_b < P) {
            Bs[threadIdx.y][threadIdx.x] = B[col * P + p_idx_b];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < M) {
        dA[row * M + col] = sum;
    }
}

// Backward для attention
__global__ void attention_backward(float* Q, float* K, float* V, float* probs, float* dOut,
                                   float* dQ, float* dK, float* dV, int seq_len, int dim) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float dP[CONTEXT_LEN][CONTEXT_LEN];
    float dS[CONTEXT_LEN][CONTEXT_LEN];

    for (int j = 0; j < seq_len; j++) {
        for (int d = 0; d < dim; d++) {
            float sum = 0.0f;
            for (int i = 0; i < seq_len; i++) {
                sum += probs[i * seq_len + j] * dOut[i * dim + d];
            }
            dV[j * dim + d] = sum;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < seq_len; j++) {
            if (j > i) {
                dP[i][j] = 0.0f;
                continue;
            }

            float sum = 0.0f;
            for (int d = 0; d < dim; d++) {
                sum += dOut[i * dim + d] * V[j * dim + d];
            }
            dP[i][j] = sum;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        float row_sum = 0.0f;
        for (int k = 0; k <= i; k++) {
            row_sum += probs[i * seq_len + k] * dP[i][k];
        }

        for (int j = 0; j < seq_len; j++) {
            if (j > i) {
                dS[i][j] = 0.0f;
                continue;
            }
            float p = probs[i * seq_len + j];
            dS[i][j] = p * (dP[i][j] - row_sum);
        }
    }

    float scale = 1.0f / sqrtf((float)dim);

    for (int i = 0; i < seq_len; i++) {
        for (int d = 0; d < dim; d++) {
            float sum = 0.0f;
            for (int j = 0; j <= i; j++) {
                sum += dS[i][j] * K[j * dim + d];
            }
            dQ[i * dim + d] = sum * scale;
        }
    }

    for (int j = 0; j < seq_len; j++) {
        for (int d = 0; d < dim; d++) {
            float sum = 0.0f;
            for (int i = j; i < seq_len; i++) {
                sum += dS[i][j] * Q[i * dim + d];
            }
            dK[j * dim + d] = sum * scale;
        }
    }
}

// --- ВСПОМОГАТЕЛЬНЫЕ CPU-ФУНКЦИИ ---
int argmax_cpu(float *arr, int n) {
    int best_idx = 0;
    float best_val = arr[0];

    for (int i = 1; i < n; i++) {
        if (arr[i] > best_val) {
            best_val = arr[i];
            best_idx = i;
        }
    }

    return best_idx;
}

void zero_all_iteration_buffers() {
    int x_size = CONTEXT_LEN * EMBED_DIM;
    int prob_size = CONTEXT_LEN * CONTEXT_LEN;
    int logits_size = CONTEXT_LEN * MAX_VOCAB;
    int proj_size = EMBED_DIM * EMBED_DIM;
    int embed_size = MAX_VOCAB * EMBED_DIM;
    int out_size = EMBED_DIM * MAX_VOCAB;

    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_X, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_q, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_k, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_v, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_attn_out, x_size);
    zero_kernel<<<(prob_size + 255) / 256, 256>>>(d_attn_probs, prob_size);
    zero_kernel<<<(logits_size + 255) / 256, 256>>>(d_logits, logits_size);
    zero_kernel<<<(logits_size + 255) / 256, 256>>>(d_logits_grad, logits_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_attn_error, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dq, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dk, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dv, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dX_q, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dX_k, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dX_v, x_size);
    zero_kernel<<<(x_size + 255) / 256, 256>>>(d_dX, x_size);

    zero_kernel<<<(embed_size + 255) / 256, 256>>>(d_dW_embed, embed_size);
    zero_kernel<<<(proj_size + 255) / 256, 256>>>(d_dW_q, proj_size);
    zero_kernel<<<(proj_size + 255) / 256, 256>>>(d_dW_k, proj_size);
    zero_kernel<<<(proj_size + 255) / 256, 256>>>(d_dW_v, proj_size);
    zero_kernel<<<(out_size + 255) / 256, 256>>>(d_dW_out, out_size);

    check_cuda(cudaDeviceSynchronize(), "zero_all_iteration_buffers -> cudaDeviceSynchronize");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Укажите входной файл: %s <input.txt>\n", argv[0]);
        return 1;
    }

    srand((unsigned int)time(NULL));

    // --- 1. ОБРАБОТКА ТЕКСТА ---
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        printf("Файл не найден\n");
        return 1;
    }

    Vocabulary vocab = { .size = 0 };
    int tokens[MAX_TOKENS];
    int token_count = 0;
    char word[MAX_TOKEN_LEN];

    while (fscanf(f, "%31s", word) == 1 && token_count < MAX_TOKENS) {
        int id = get_token_id(&vocab, word);
        if (id < 0) {
            printf("Превышен лимит словаря MAX_VOCAB = %d\n", MAX_VOCAB);
            fclose(f);
            return 1;
        }
        tokens[token_count++] = id;
    }
    fclose(f);

    printf("Загружено токенов: %d, Размер словаря: %d\n", token_count, vocab.size);

    if (token_count < CONTEXT_LEN + 1) {
        printf("Недостаточно токенов для обучения. Нужно минимум %d слов.\n", CONTEXT_LEN + 1);
        return 1;
    }

    // --- 2. ВЫДЕЛЕНИЕ ПАМЯТИ ---
    size_t embed_bytes = MAX_VOCAB * EMBED_DIM * sizeof(float);
    size_t proj_bytes = EMBED_DIM * EMBED_DIM * sizeof(float);
    size_t out_bytes = EMBED_DIM * MAX_VOCAB * sizeof(float);

    size_t x_bytes = CONTEXT_LEN * EMBED_DIM * sizeof(float);
    size_t probs_bytes = CONTEXT_LEN * CONTEXT_LEN * sizeof(float);
    size_t logits_bytes = CONTEXT_LEN * MAX_VOCAB * sizeof(float);
    size_t tokens_bytes = CONTEXT_LEN * sizeof(int);

    check_cuda(cudaMallocManaged(&d_W_embed, embed_bytes), "cudaMallocManaged d_W_embed");
    check_cuda(cudaMallocManaged(&d_W_q, proj_bytes), "cudaMallocManaged d_W_q");
    check_cuda(cudaMallocManaged(&d_W_k, proj_bytes), "cudaMallocManaged d_W_k");
    check_cuda(cudaMallocManaged(&d_W_v, proj_bytes), "cudaMallocManaged d_W_v");
    check_cuda(cudaMallocManaged(&d_W_out, out_bytes), "cudaMallocManaged d_W_out");

    check_cuda(cudaMallocManaged(&d_dW_embed, embed_bytes), "cudaMallocManaged d_dW_embed");
    check_cuda(cudaMallocManaged(&d_dW_q, proj_bytes), "cudaMallocManaged d_dW_q");
    check_cuda(cudaMallocManaged(&d_dW_k, proj_bytes), "cudaMallocManaged d_dW_k");
    check_cuda(cudaMallocManaged(&d_dW_v, proj_bytes), "cudaMallocManaged d_dW_v");
    check_cuda(cudaMallocManaged(&d_dW_out, out_bytes), "cudaMallocManaged d_dW_out");

    check_cuda(cudaMallocManaged(&d_X, x_bytes), "cudaMallocManaged d_X");
    check_cuda(cudaMallocManaged(&d_q, x_bytes), "cudaMallocManaged d_q");
    check_cuda(cudaMallocManaged(&d_k, x_bytes), "cudaMallocManaged d_k");
    check_cuda(cudaMallocManaged(&d_v, x_bytes), "cudaMallocManaged d_v");
    check_cuda(cudaMallocManaged(&d_attn_out, x_bytes), "cudaMallocManaged d_attn_out");
    check_cuda(cudaMallocManaged(&d_logits, logits_bytes), "cudaMallocManaged d_logits");
    check_cuda(cudaMallocManaged(&d_attn_probs, probs_bytes), "cudaMallocManaged d_attn_probs");

    check_cuda(cudaMallocManaged(&d_logits_grad, logits_bytes), "cudaMallocManaged d_logits_grad");
    check_cuda(cudaMallocManaged(&d_attn_error, x_bytes), "cudaMallocManaged d_attn_error");
    check_cuda(cudaMallocManaged(&d_dq, x_bytes), "cudaMallocManaged d_dq");
    check_cuda(cudaMallocManaged(&d_dk, x_bytes), "cudaMallocManaged d_dk");
    check_cuda(cudaMallocManaged(&d_dv, x_bytes), "cudaMallocManaged d_dv");
    check_cuda(cudaMallocManaged(&d_dX_q, x_bytes), "cudaMallocManaged d_dX_q");
    check_cuda(cudaMallocManaged(&d_dX_k, x_bytes), "cudaMallocManaged d_dX_k");
    check_cuda(cudaMallocManaged(&d_dX_v, x_bytes), "cudaMallocManaged d_dX_v");
    check_cuda(cudaMallocManaged(&d_dX, x_bytes), "cudaMallocManaged d_dX");

    check_cuda(cudaMallocManaged(&d_tokens_window, tokens_bytes), "cudaMallocManaged d_tokens_window");

    // --- 3. ИНИЦИАЛИЗАЦИЯ ---
    init_weights_managed(d_W_embed, embed_bytes);
    init_weights_managed(d_W_q, proj_bytes);
    init_weights_managed(d_W_k, proj_bytes);
    init_weights_managed(d_W_v, proj_bytes);
    init_weights_managed(d_W_out, out_bytes);

    check_cuda(cudaDeviceSynchronize(), "after init_weights_managed");

    zero_all_iteration_buffers();

    dim3 block2d(TILE, TILE);

    dim3 grid_embed((EMBED_DIM + TILE - 1) / TILE, (CONTEXT_LEN + TILE - 1) / TILE);
    dim3 grid_proj((EMBED_DIM + TILE - 1) / TILE, (CONTEXT_LEN + TILE - 1) / TILE);
    dim3 grid_logits((MAX_VOCAB + TILE - 1) / TILE, (CONTEXT_LEN + TILE - 1) / TILE);

    dim3 grid_w_proj((EMBED_DIM + TILE - 1) / TILE, (EMBED_DIM + TILE - 1) / TILE);
    dim3 grid_w_out((MAX_VOCAB + TILE - 1) / TILE, (EMBED_DIM + TILE - 1) / TILE);

    // --- 4. ЦИКЛ ОБУЧЕНИЯ ---
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        for (int i = 0; i < token_count - CONTEXT_LEN - 1; i++) {
            for (int t = 0; t < CONTEXT_LEN; t++) {
                d_tokens_window[t] = tokens[i + t];
            }
            int next_token_id = tokens[i + CONTEXT_LEN];

            zero_all_iteration_buffers();

            // Forward Pass
            embedding_forward<<<grid_embed, block2d>>>(d_tokens_window, d_W_embed, d_X, CONTEXT_LEN, EMBED_DIM);
            matmul_forward<<<grid_proj, block2d>>>(d_X, d_W_q, d_q, CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            matmul_forward<<<grid_proj, block2d>>>(d_X, d_W_k, d_k, CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            matmul_forward<<<grid_proj, block2d>>>(d_X, d_W_v, d_v, CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            attention_forward<<<1, 1>>>(d_q, d_k, d_v, d_attn_probs, d_attn_out, CONTEXT_LEN, EMBED_DIM); // определяем релевантность каждого слова в контексте текущего токена 
            matmul_forward<<<grid_logits, block2d>>>(d_attn_out, d_W_out, d_logits, CONTEXT_LEN, EMBED_DIM, MAX_VOCAB);

            check_cuda(cudaGetLastError(), "Forward kernels");
            check_cuda(cudaDeviceSynchronize(), "Forward synchronize");

            // Backward Pass
            cross_entropy_backward<<<(MAX_VOCAB + 255) / 256, 256>>>(d_logits, next_token_id, d_logits_grad, vocab.size);

            matmul_backward_weights<<<grid_w_out, block2d>>>(d_attn_out, d_logits_grad, d_dW_out,
                                                             CONTEXT_LEN, EMBED_DIM, MAX_VOCAB);

            matmul_backward_input<<<grid_proj, block2d>>>(d_logits_grad, d_W_out, d_attn_error,
                                                          CONTEXT_LEN, EMBED_DIM, MAX_VOCAB);

            attention_backward<<<1, 1>>>(d_q, d_k, d_v, d_attn_probs, d_attn_error,
                                         d_dq, d_dk, d_dv, CONTEXT_LEN, EMBED_DIM);

            matmul_backward_weights<<<grid_w_proj, block2d>>>(d_X, d_dq, d_dW_q,
                                                              CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            matmul_backward_weights<<<grid_w_proj, block2d>>>(d_X, d_dk, d_dW_k,
                                                              CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            matmul_backward_weights<<<grid_w_proj, block2d>>>(d_X, d_dv, d_dW_v,
                                                              CONTEXT_LEN, EMBED_DIM, EMBED_DIM);

            matmul_backward_input<<<grid_proj, block2d>>>(d_dq, d_W_q, d_dX_q,
                                                          CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            matmul_backward_input<<<grid_proj, block2d>>>(d_dk, d_W_k, d_dX_k,
                                                          CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
            matmul_backward_input<<<grid_proj, block2d>>>(d_dv, d_W_v, d_dX_v,
                                                          CONTEXT_LEN, EMBED_DIM, EMBED_DIM);

            add_tensors3<<<(CONTEXT_LEN * EMBED_DIM + 255) / 256, 256>>>(
                d_dX_q, d_dX_k, d_dX_v, d_dX, CONTEXT_LEN * EMBED_DIM
            );

            embedding_backward<<<grid_embed, block2d>>>(
                d_tokens_window, d_dX, d_dW_embed, CONTEXT_LEN, EMBED_DIM
            );

            check_cuda(cudaGetLastError(), "Backward kernels");
            check_cuda(cudaDeviceSynchronize(), "Backward synchronize");

            // SGD
            sgd_step_kernel<<<(MAX_VOCAB * EMBED_DIM + 255) / 256, 256>>>(
                d_W_embed, d_dW_embed, MAX_VOCAB * EMBED_DIM, LEARNING_RATE
            );
            sgd_step_kernel<<<(EMBED_DIM * EMBED_DIM + 255) / 256, 256>>>(
                d_W_q, d_dW_q, EMBED_DIM * EMBED_DIM, LEARNING_RATE
            );
            sgd_step_kernel<<<(EMBED_DIM * EMBED_DIM + 255) / 256, 256>>>(
                d_W_k, d_dW_k, EMBED_DIM * EMBED_DIM, LEARNING_RATE
            );
            sgd_step_kernel<<<(EMBED_DIM * EMBED_DIM + 255) / 256, 256>>>(
                d_W_v, d_dW_v, EMBED_DIM * EMBED_DIM, LEARNING_RATE
            );
            sgd_step_kernel<<<(EMBED_DIM * MAX_VOCAB + 255) / 256, 256>>>(
                d_W_out, d_dW_out, EMBED_DIM * MAX_VOCAB, LEARNING_RATE
            );

            check_cuda(cudaGetLastError(), "SGD kernels");
            check_cuda(cudaDeviceSynchronize(), "SGD synchronize");
        }

        if (epoch % 10 == 0) {
            printf("Эпоха %d завершена\n", epoch);
        }
    }

    // --- 5. ВЫВОД РЕЗУЛЬТАТОВ ---
    {
        int start = token_count - CONTEXT_LEN - 1;

        for (int t = 0; t < CONTEXT_LEN; t++) {
            d_tokens_window[t] = tokens[start + t];
        }

        zero_all_iteration_buffers();

        embedding_forward<<<grid_embed, block2d>>>(d_tokens_window, d_W_embed, d_X, CONTEXT_LEN, EMBED_DIM);
        matmul_forward<<<grid_proj, block2d>>>(d_X, d_W_q, d_q, CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
        matmul_forward<<<grid_proj, block2d>>>(d_X, d_W_k, d_k, CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
        matmul_forward<<<grid_proj, block2d>>>(d_X, d_W_v, d_v, CONTEXT_LEN, EMBED_DIM, EMBED_DIM);
        attention_forward<<<1, 1>>>(d_q, d_k, d_v, d_attn_probs, d_attn_out, CONTEXT_LEN, EMBED_DIM);
        matmul_forward<<<grid_logits, block2d>>>(d_attn_out, d_W_out, d_logits, CONTEXT_LEN, EMBED_DIM, MAX_VOCAB);

        check_cuda(cudaGetLastError(), "Final forward kernels");
        check_cuda(cudaDeviceSynchronize(), "Final forward synchronize");

        int row = CONTEXT_LEN - 1;
        int pred_id = argmax_cpu(&d_logits[row * MAX_VOCAB], vocab.size);

        printf("Входной текст заканчивается словами: \"%s %s\"\n",
               vocab.words[d_tokens_window[CONTEXT_LEN - 2]],
               vocab.words[d_tokens_window[CONTEXT_LEN - 1]]);
        printf("Предсказанное следующее слово: %s\n", vocab.words[pred_id]);
    }

    // --- 6. ЗАВЕРШЕНИЕ ---
    cudaFree(d_W_embed);
    cudaFree(d_W_q);
    cudaFree(d_W_k);
    cudaFree(d_W_v);
    cudaFree(d_W_out);

    cudaFree(d_dW_embed);
    cudaFree(d_dW_q);
    cudaFree(d_dW_k);
    cudaFree(d_dW_v);
    cudaFree(d_dW_out);

    cudaFree(d_X);
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_attn_out);
    cudaFree(d_logits);
    cudaFree(d_attn_probs);

    cudaFree(d_logits_grad);
    cudaFree(d_attn_error);
    cudaFree(d_dq);
    cudaFree(d_dk);
    cudaFree(d_dv);
    cudaFree(d_dX_q);
    cudaFree(d_dX_k);
    cudaFree(d_dX_v);
    cudaFree(d_dX);

    cudaFree(d_tokens_window);

    printf("Обучение завершено.\n");
    return 0;
}