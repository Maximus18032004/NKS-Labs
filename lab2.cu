#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda_runtime.h>
#include <jpeglib.h>

#define CHANNELS 3
#define KERNEL_SIZE 3
#define OUT_CHANNELS 64

const int K_AREA   = KERNEL_SIZE * KERNEL_SIZE; // 9
const int K_VOLUME = CHANNELS * K_AREA;         // 27

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// input:  [C][H][W] plane-major
// weight: [F][C][KY][KX]
// output: [F][H][W]
__global__ void direct_conv_kernel(const float* input,
                                   const float* weights,
                                   float* output,
                                   int W, int H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int f = blockIdx.z;

    if (x < W && y < H && f < OUT_CHANNELS) {
        float sum = 0.0f;

        for (int c = 0; c < CHANNELS; c++) {
            for (int ky = 0; ky < KERNEL_SIZE; ky++) {
                for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                    int ix = x + kx - 1; // padding = 1
                    int iy = y + ky - 1;

                    float in_val = 0.0f;
                    if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                        size_t in_idx = (size_t)c * W * H + (size_t)iy * W + ix;
                        in_val = input[in_idx];
                    }

                    size_t w_idx = (size_t)f * K_VOLUME
                                 + (size_t)c * K_AREA
                                 + (size_t)ky * KERNEL_SIZE
                                 + kx;

                    sum += in_val * weights[w_idx];
                }
            }
        }

        // ReLU
        if (sum < 0.0f) sum = 0.0f;

        size_t out_idx = (size_t)f * W * H + (size_t)y * W + x;
        output[out_idx] = sum;
    }
}

void save_jpeg(const char* filename, float* data, int w, int h)
{
    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;

    FILE* outfile = fopen(filename, "wb");
    if (!outfile) {
        fprintf(stderr, "Cannot open output file: %s\n", filename);
        return;
    }

    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, outfile);

    cinfo.image_width = w;
    cinfo.image_height = h;
    cinfo.input_components = 1;
    cinfo.in_color_space = JCS_GRAYSCALE;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, 90, TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    unsigned char* row_buffer = (unsigned char*)malloc(w);

    while (cinfo.next_scanline < cinfo.image_height) {
        for (int i = 0; i < w; i++) {
            float val = data[(size_t)cinfo.next_scanline * w + i] * 255.0f;
            if (val > 255.0f) val = 255.0f;
            if (val < 0.0f)   val = 0.0f;
            row_buffer[i] = (unsigned char)val;
        }
        jpeg_write_scanlines(&cinfo, &row_buffer, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    fclose(outfile);
    free(row_buffer);
}

int main()
{
    struct jpeg_decompress_struct cinfo_in;
    struct jpeg_error_mgr jerr_in;

    FILE* infile = fopen("lab2cnn_img/input_hd.jpg", "rb");
    if (!infile) {
        printf("Error: input_hd.jpg not found!\n");
        return 1;
    }

    cinfo_in.err = jpeg_std_error(&jerr_in);
    jpeg_create_decompress(&cinfo_in);
    jpeg_stdio_src(&cinfo_in, infile);
    jpeg_read_header(&cinfo_in, TRUE);
    jpeg_start_decompress(&cinfo_in);

    const int W = cinfo_in.output_width;
    const int H = cinfo_in.output_height;

    printf("Image: %dx%d\n", W, H);

    size_t img_sz    = (size_t)W * H * CHANNELS;
    size_t out_sz    = (size_t)W * H * OUT_CHANNELS;
    size_t weight_sz = (size_t)OUT_CHANNELS * K_VOLUME;

    // рџ”Ґ Unified Memory
    float *in = NULL, *w = NULL, *out = NULL;

    CUDA_CHECK(cudaMallocManaged(&in,  img_sz * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&w,   weight_sz * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&out, out_sz * sizeof(float)));

    // ===== Р§РўР•РќРР• JPEG Р’ plane-major =====
    JSAMPARRAY buffer = (*cinfo_in.mem->alloc_sarray)(
        (j_common_ptr)&cinfo_in, JPOOL_IMAGE, W * 3, 1);

    while (cinfo_in.output_scanline < cinfo_in.output_height) {
        jpeg_read_scanlines(&cinfo_in, buffer, 1);
        int y = (int)cinfo_in.output_scanline - 1;

        for (int x = 0; x < W; x++) {
            unsigned char r = buffer[0][x * 3 + 0];
            unsigned char g = buffer[0][x * 3 + 1];
            unsigned char b = buffer[0][x * 3 + 2];

            in[(size_t)0 * W * H + (size_t)y * W + x] = r / 255.0f;
            in[(size_t)1 * W * H + (size_t)y * W + x] = g / 255.0f;
            in[(size_t)2 * W * H + (size_t)y * W + x] = b / 255.0f;
        }
    }

    jpeg_finish_decompress(&cinfo_in);
    jpeg_destroy_decompress(&cinfo_in);
    fclose(infile);

    // ===== РРќРР¦РРђР›РР—РђР¦РРЇ Р’Р•РЎРћР’ =====

    const float laplace[9] = {
         0.0f,  1.0f, 0.0f,
         1.0f, -4.0f, 1.0f,
         0.0f,  1.0f, 0.0f
    };

    // РїРµСЂРІС‹Рµ 3 С„РёР»СЊС‚СЂР° вЂ” Р›Р°РїР»Р°СЃ
    for (int f = 0; f < 3; f++) {
        for (int c = 0; c < CHANNELS; c++) {
            for (int ky = 0; ky < KERNEL_SIZE; ky++) {
                for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                    size_t idx = (size_t)f * K_VOLUME
                               + (size_t)c * K_AREA
                               + (size_t)ky * KERNEL_SIZE
                               + kx;

                    w[idx] = laplace[ky * KERNEL_SIZE + kx];
                }
            }
        }
    }

    // РѕСЃС‚Р°Р»СЊРЅС‹Рµ вЂ” СЃР»СѓС‡Р°Р№РЅС‹Рµ
    srand(42);
    for (int f = 3; f < OUT_CHANNELS; f++) {
        for (int i = 0; i < K_VOLUME; i++) {
            size_t idx = (size_t)f * K_VOLUME + i;
            w[idx] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
        }
    }

    // ===== Р—РђРџРЈРЎРљ CUDA =====

    dim3 threads(16, 16);
    dim3 blocks((W + 15) / 16,
                (H + 15) / 16,
                OUT_CHANNELS);

    direct_conv_kernel<<<blocks, threads>>>(in, w, out, W, H);
    CUDA_CHECK(cudaGetLastError());

    // вќ— РљР›Р®Р§Р•Р’РђРЇ РЎРРќРҐР РћРќРР—РђР¦РРЇ
    CUDA_CHECK(cudaDeviceSynchronize());

    // ===== РЎРћРҐР РђРќР•РќРР• =====

    printf("Saving results...\n");

    for (int i = 0; i < OUT_CHANNELS; i++) {
        char filename[32];
        snprintf(filename, sizeof(filename), "map_%02d.jpg", i);

        save_jpeg(filename,
                  out + (size_t)i * W * H,
                  W, H);
    }

    // ===== РћР§РРЎРўРљРђ =====

    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(w));
    CUDA_CHECK(cudaFree(out));

    printf("Done!\n");
    return 0;
}