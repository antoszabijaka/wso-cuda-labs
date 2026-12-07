#include "Mandelbrot_cuda.h"

int main(int argc, char **argv)
{
    if (argc != 8)
    {
        fprintf(stderr, "Użycie: %s LD_Re LD_Im PG_Re PG_Im Poziom Pion Iteracje\n", argv[0]);
        return EXIT_FAILURE;
    }

    double X0 = atof(argv[1]), Y0 = atof(argv[2]);
    double X1 = atof(argv[3]), Y1 = atof(argv[4]);
    int xPixels = atoi(argv[5]), yPixels = atoi(argv[6]), nIter = atoi(argv[7]);
    int pixelCount = xPixels * yPixels;

    size_t bytes = (size_t)pixelCount * sizeof(int);
    int *hostArray = (int *)calloc(pixelCount, sizeof(int));
    int *deviceArray;
    cudaMalloc((void **)&deviceArray, bytes);

    printf("Rozgrzewanie GPU przez 20 sekund...\n");
    int warmupThreads = 256;
    int warmupBlocks = (pixelCount + warmupThreads - 1) / warmupThreads;
    auto warmupStart = std::chrono::steady_clock::now();
    while (true)
    {
        cudaMandelbrot_1D<<<warmupBlocks, warmupThreads>>>(X0, Y0, X1, Y1, xPixels, yPixels, nIter, deviceArray);
        cudaDeviceSynchronize();
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - warmupStart).count() >= 20.0)
        {
            break;
        }
    }
    printf("Rozgrzewka zakonczona. Start pomiarow...\n");

    // Pomiary kernela 1D
    FILE *f = fopen("wyniki_1D.csv", "w");
    fprintf(f, "run;32;64;128;256;512;1024\n");

    int blockSizes1D[] = {32, 64, 128, 256, 512, 1024};

    for (int r = 0; r < 21; r++)
    {
        fprintf(f, "%d", r + 1);

        for (int threadsPerBlock : blockSizes1D)
        {
            int blocksPerGrid = (pixelCount + threadsPerBlock - 1) / threadsPerBlock;
            auto t0 = std::chrono::steady_clock::now();
            cudaMandelbrot_1D<<<blocksPerGrid, threadsPerBlock>>>(X0, Y0, X1, Y1, xPixels, yPixels, nIter, deviceArray);
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            fprintf(f, ";%f", std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        fprintf(f, "\n");
    }
    fclose(f);

    // Pomiary kernela 2D
    f = fopen("wyniki_2D.csv", "w");
    fprintf(f, "run;512x2;256x4;128x8;64x16;32x32;16x64;8x128;4x256;2x512\n");

    dim3 blockSizes2D[] = {
        {512, 2}, {256, 4}, {128, 8}, {64, 16}, {32, 32}, {16, 64}, {8, 128}, {4, 256}, {2, 512}};

    for (int r = 0; r < 21; r++)
    {
        fprintf(f, "%d", r + 1);
        for (dim3 block : blockSizes2D)
        {
            dim3 grid((xPixels + block.x - 1) / block.x, (yPixels + block.y - 1) / block.y);
            auto t0 = std::chrono::steady_clock::now();
            cudaMandelbrot_2D<<<grid, block>>>(X0, Y0, X1, Y1, xPixels, yPixels, nIter, deviceArray);
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            fprintf(f, ";%f", std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        fprintf(f, "\n");
    }
    fclose(f);

    // Asynchroniczność i synchronizacja
    int threadsPerBlock = 256;
    int blocksPerGrid = pixelCount / threadsPerBlock + 1;
    auto t0 = std::chrono::steady_clock::now();
    cudaMandelbrot_1D<<<blocksPerGrid, threadsPerBlock>>>(X0, Y0, X1, Y1, xPixels, yPixels, nIter, deviceArray);
    auto t1 = std::chrono::steady_clock::now();
    printf("Po wywolaniu kernela:     %f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    cudaDeviceSynchronize();

    t0 = std::chrono::steady_clock::now();
    cudaMandelbrot_1D<<<blocksPerGrid, threadsPerBlock>>>(X0, Y0, X1, Y1, xPixels, yPixels, nIter, deviceArray);
    cudaDeviceSynchronize();
    t1 = std::chrono::steady_clock::now();
    printf("Kernel + synchronizacja:  %f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    
    t0 = std::chrono::steady_clock::now();
    cudaMandelbrot_1D<<<blocksPerGrid, threadsPerBlock>>>(X0, Y0, X1, Y1, xPixels, yPixels, nIter, deviceArray);
    cudaMemcpy(hostArray, deviceArray, bytes, cudaMemcpyDeviceToHost);
    t1 = std::chrono::steady_clock::now();
    printf("Kernel + cudaMemcpy device to host:   %f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    
    makePicture(hostArray, xPixels, yPixels, nIter);
    makePictureBMP(hostArray, xPixels, yPixels, nIter);
    cudaFree(deviceArray);
    free(hostArray);

    return 0;
}

void computeMandelbrot_2D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array)
{
    double deltaX = (X1 - X0) / (xPixels - 1);
    double deltaY = (Y1 - Y0) / (yPixels - 1);
    double x, y, Zx, Zy, tZx, tZy;
    for (int row = 0; row < yPixels; row++)
    {
        y = Y0 + row * deltaY;
        for (int column = 0; column < xPixels; column++)
        {
            x = X0 + column * deltaX;
            Zx = 0.0;
            Zy = 0.0;
            int k = 0;
            while (k < nIter && (Zx * Zx + Zy * Zy) < 4.0)
            {
                tZx = Zx * Zx - Zy * Zy + x;
                tZy = 2.0 * Zx * Zy + y;
                Zx = tZx;
                Zy = tZy;
                k++;
            }
            array[row * xPixels + column] = k;
        }
    }
}

void computeMandelbrot_1D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array)
{
    double deltaX = (X1 - X0) / (xPixels - 1);
    double deltaY = (Y1 - Y0) / (yPixels - 1);
    double x, y, Zx, Zy, tZx, tZy;
    int pixelCount = xPixels * yPixels;

    for (int indx = 0; indx < pixelCount; indx++)
    {
        int row = indx / xPixels;
        int column = indx % xPixels;
        x = X0 + column * deltaX;
        y = Y0 + row * deltaY;
        Zx = 0.0;
        Zy = 0.0;
        int k = 0;
        while (k < nIter && (Zx * Zx + Zy * Zy) < 4.0)
        {
            tZx = Zx * Zx - Zy * Zy + x;
            tZy = 2.0 * Zx * Zy + y;
            Zx = tZx;
            Zy = tZy;
            k++;
        }
        array[indx] = k;
    }
}

__global__ void cudaMandelbrot_1D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array)
{
    double deltaX = (X1 - X0) / (xPixels - 1), deltaY = (Y1 - Y0) / (yPixels - 1);
    int indx = blockIdx.x * blockDim.x + threadIdx.x;
    if (indx < xPixels * yPixels)
    {
        int row = indx / xPixels;
        int column = indx % xPixels;
        double x = X0 + column * deltaX;
        double y = Y0 + row * deltaY;
        double Zx = 0.0, Zy = 0.0, tZx;
        int k = 0;
        while (k < nIter && (Zx * Zx + Zy * Zy) < 4.0)
        {
            tZx = Zx * Zx - Zy * Zy + x;
            Zy = 2.0 * Zx * Zy + y;
            Zx = tZx;
            k++;
        }
        array[indx] = k;
    }
}

__global__ void cudaMandelbrot_2D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array)
{
    double deltaX = (X1 - X0) / (xPixels - 1), deltaY = (Y1 - Y0) / (yPixels - 1);
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (column < xPixels && row < yPixels)
    {
        double x = X0 + column * deltaX;
        double y = Y0 + row * deltaY;
        double Zx = 0.0, Zy = 0.0, tZx;
        int k = 0;
        while (k < nIter && (Zx * Zx + Zy * Zy) < 4.0)
        {
            tZx = Zx * Zx - Zy * Zy + x;
            Zy = 2.0 * Zx * Zy + y;
            Zx = tZx;
            k++;
        }
        array[row * xPixels + column] = k;
    }
}

void makePicture(int *Mandel, int width, int height, int MAX)
{
    int red_value, green_value, blue_value;
    float scale = 256.0 / MAX;
    int MyPalette[41][3] = {
        {255, 255, 255}, // 0
        {255, 255, 255}, // 1 not used
        {255, 255, 255}, // 2 not used
        {255, 255, 255}, // 3 not used
        {255, 255, 255}, // 4 not used
        {255, 180, 255}, // 5
        {255, 180, 255}, // 6 not used
        {255, 180, 255}, // 7 not used
        {248, 128, 240}, // 8
        {248, 128, 240}, // 9 not used
        {240, 64, 224},  // 10
        {240, 64, 224},  // 11 not used
        {232, 32, 208},  // 12
        {224, 16, 192},  // 13
        {216, 8, 176},   // 14
        {208, 4, 160},   // 15
        {200, 2, 144},   // 16
        {192, 1, 128},   // 17
        {184, 0, 112},   // 18
        {176, 0, 96},    // 19
        {168, 0, 80},    // 20
        {160, 0, 64},    // 21
        {152, 0, 48},    // 22
        {144, 0, 32},    // 23
        {136, 0, 16},    // 24
        {128, 0, 0},     // 25
        {120, 16, 0},    // 26
        {112, 32, 0},    // 27
        {104, 48, 0},    // 28
        {96, 64, 0},     // 29
        {88, 80, 0},     // 30
        {80, 96, 0},     // 31
        {72, 112, 0},    // 32
        {64, 128, 0},    // 33
        {56, 144, 0},    // 34
        {48, 160, 0},    // 35
        {40, 176, 0},    // 36
        {32, 192, 0},    // 37
        {16, 224, 0},    // 38
        {8, 240, 0},     // 39
        {0, 0, 0}        // 40
    };
    FILE *f = fopen("Mandel.ppm", "wb");
    if (!f)
    {
        perror("Mandel.ppm");
        return;
    }
    fprintf(f, "P6\n%i %i 255\n", width, height);
    for (int j = height - 1; j >= 0; j--)
    {
        for (int i = 0; i < width; i++)
        {
            int indx = (int)floor(5.0 * scale * log2f(1.0f * Mandel[j * width + i] + 1));
            indx = std::max(0, std::min(40, indx));
            red_value = MyPalette[indx][0];
            green_value = MyPalette[indx][2];
            blue_value = MyPalette[indx][1];
            fputc(red_value, f);   // 0 .. 255
            fputc(green_value, f); // 0 .. 255
            fputc(blue_value, f);  // 0 .. 255
        }
    }
    fclose(f);
}

void makePictureBMP(int *Mandel, int width, int height, int MAX)
{
    int MyPalette[41][3] = {
        {255, 255, 255}, // 0
        {255, 255, 255}, // 1 not used
        {255, 255, 255}, // 2 not used
        {255, 255, 255}, // 3 not used
        {255, 255, 255}, // 4 not used
        {255, 180, 255}, // 5
        {255, 180, 255}, // 6 not used
        {255, 180, 255}, // 7 not used
        {248, 128, 240}, // 8
        {248, 128, 240}, // 9 not used
        {240, 64, 224},  // 10
        {240, 64, 224},  // 11 not used
        {232, 32, 208},  // 12
        {224, 16, 192},  // 13
        {216, 8, 176},   // 14
        {208, 4, 160},   // 15
        {200, 2, 144},   // 16
        {192, 1, 128},   // 17
        {184, 0, 112},   // 18
        {176, 0, 96},    // 19
        {168, 0, 80},    // 20
        {160, 0, 64},    // 21
        {152, 0, 48},    // 22
        {144, 0, 32},    // 23
        {136, 0, 16},    // 24
        {128, 0, 0},     // 25
        {120, 16, 0},    // 26
        {112, 32, 0},    // 27
        {104, 48, 0},    // 28
        {96, 64, 0},     // 29
        {88, 80, 0},     // 30
        {80, 96, 0},     // 31
        {72, 112, 0},    // 32
        {64, 128, 0},    // 33
        {56, 144, 0},    // 34
        {48, 160, 0},    // 35
        {40, 176, 0},    // 36
        {32, 192, 0},    // 37
        {16, 224, 0},    // 38
        {8, 240, 0},     // 39
        {0, 0, 0}        // 40
    };
    float scale = 256.0f / MAX;
    int rowSize = width * 3;
    int padding = (4 - (rowSize % 4)) % 4;
    int rowSizeWithPadding = rowSize + padding;
    uint32_t imageSize = rowSizeWithPadding * height;
    uint32_t fileSize = 54 + imageSize;
    FILE *file = fopen("Mandelbrot.bmp", "wb");
    if (file == NULL)
    {
        printf("Nie można utworzyć pliku Mandelbrot.bmp\n");
        return;
    }
    unsigned char signature[2] = {'B', 'M'};
    fwrite(signature, 1, 2, file);
    fwrite(&fileSize, 4, 1, file);
    uint32_t reserved = 0;
    fwrite(&reserved, 4, 1, file);
    uint32_t pixelOffset = 54;
    fwrite(&pixelOffset, 4, 1, file);
    uint32_t infoHeaderSize = 40;
    fwrite(&infoHeaderSize, 4, 1, file);
    int32_t bmpWidth = width;
    fwrite(&bmpWidth, 4, 1, file);
    int32_t bmpHeight = height;
    fwrite(&bmpHeight, 4, 1, file);
    uint16_t planes = 1;
    fwrite(&planes, 2, 1, file);
    uint16_t bitsPerPixel = 24;
    fwrite(&bitsPerPixel, 2, 1, file);
    uint32_t compression = 0;
    fwrite(&compression, 4, 1, file);
    fwrite(&imageSize, 4, 1, file);
    int32_t xPixelsPerMeter = 0;
    int32_t yPixelsPerMeter = 0;
    fwrite(&xPixelsPerMeter, 4, 1, file);
    fwrite(&yPixelsPerMeter, 4, 1, file);
    uint32_t colorsUsed = 0;
    uint32_t importantColors = 0;
    fwrite(&colorsUsed, 4, 1, file);
    fwrite(&importantColors, 4, 1, file);

    // BMP: kolejność BGR, wiersze od dołu; kolory identyczne jak w PPM.
    unsigned char paddingBytes[3] = {0, 0, 0};
    for (int j = 0; j < height; j++)
    {
        for (int i = 0; i < width; i++)
        {
            int indx = (int)floor(5.0f * scale * log2f(1.0f * Mandel[j * width + i] + 1));
            indx = std::max(0, std::min(40, indx));
            unsigned char red =
                (unsigned char)MyPalette[indx][0];
            unsigned char green =
                (unsigned char)MyPalette[indx][2];
            unsigned char blue =
                (unsigned char)MyPalette[indx][1];
            unsigned char pixel[3];
            pixel[0] = blue;
            pixel[1] = green;
            pixel[2] = red;
            fwrite(pixel, 1, 3, file);
        }
        fwrite(paddingBytes, 1, padding, file);
    }
    fclose(file);
}