//  Created by Witold Rudnicki and Antoni Fritz

#include "Mandelbrot.h"
#include <math.h>
#include <chrono>
#include <iostream>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#define NO_FREETYPE

int main(int argc, char **argv)
{

    if (argc != 8)
    {
        printf("Wywołanie %s LD_Re, LD_Im, PG_Re, PG_Im, Poziom, Pion, Iteracje\n ", argv[0]);
    }

    double X0 = atof(argv[1]);
    double Y0 = atof(argv[2]);

    double X1 = atof(argv[3]);
    double Y1 = atof(argv[4]);

    int xPixels = atoi(argv[5]);
    int yPixels = atoi(argv[6]);

    int nIter = atoi(argv[7]);

    int* cpu_array = (int *)malloc(sizeof(int) * xPixels * yPixels);

    printf("Computations for rectangle: { (%lf %lf), (%lf %lf) }\n", X0, Y0, X1, Y1);
    printf("Max number of iterations per pixel: %d\n", nIter);

    auto start2 = std::chrono::steady_clock::now();
    int sum = computeMandelbrot1D(X0, Y0, X1, Y1, xPixels, yPixels, nIter, cpu_array);
    auto stop = std::chrono::steady_clock::now();
    auto diff = stop - start2;

    printf("Total number of %d iterations took: ", sum);
    std::cout << std::chrono::duration<double, std::milli>(diff).count() << " ms" << std::endl;

    makePictureBMP(cpu_array, xPixels, yPixels, nIter);
    free(cpu_array);
    return 0;
}

int computeMandelbrot1D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array)
{
    double deltaX = (X1 - X0) / (xPixels - 1);
    double deltaY = (Y1 - Y0) / (yPixels - 1);
    double x, y, Zx, Zy, tZx;
    int sum = 0;

    for (int indx = 0; indx < xPixels * yPixels; indx++)
    {
        const int row = indx / xPixels;
        const int column = indx % xPixels;
        x = X0 + column * deltaX;
        y = Y0 + row * deltaY;

        Zx = 0.0;
        Zy = 0.0;
        int k = 0;
        while (k < nIter && Zx * Zx + Zy * Zy < 4.0)
        {
            tZx = Zx * Zx - Zy * Zy + x;
            Zy = 2.0 * Zx * Zy + y;
            Zx = tZx;
            k++;
        }

        array[indx] = k;
        sum += k;
    }
    return sum;
}

int computeMandelbrot2D(double X0, double Y0, double X1, double Y1, int xPixels, int yPixels, int nIter, int *array)
{
    double deltaX = (X1 - X0) / (xPixels - 1);
    double deltaY = (Y1 - Y0) / (yPixels - 1);
    double x, y, Zx, Zy, tZx;
    int sum = 0;

    for (int row = 0; row < yPixels; row++)
    {
        y = Y0 + row * deltaY;
        for (int col = 0; col < xPixels; col++)
        {
            x = X0 + col * deltaX;
            Zx = 0.0;
            Zy = 0.0;
            int k = 0;
            while (k < nIter && Zx * Zx + Zy * Zy < 4.0)
            {
                tZx = Zx * Zx - Zy * Zy + x;
                Zy = 2.0 * Zx * Zy + y;
                Zx = tZx;
                k++;
            }

            array[row * xPixels + col] = k;
            sum += k;
        }
    }
    return sum;
}

void makePictureBMP(int *Mandel, int width, int height, int MAX)
{
    // Paleta kolorów używana do zamiany liczby iteracji na kolor piksela.
    int palette[41][3] = {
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

    // W 24-bitowym BMP każdy piksel zajmuje 3 bajty.
    // Każdy wiersz obrazu musi mieć długość podzielną przez 4 bajty.
    const float colorScale = 256.0f / MAX;
    const int pixelRowSize = width * 3;
    const int rowPaddingSize = (4 - (pixelRowSize % 4)) % 4;
    const int paddedRowSize = pixelRowSize + rowPaddingSize;
    const uint32_t imageSize = paddedRowSize * height;
    const uint32_t fileSize = 54 + imageSize;

    FILE *file = fopen("Mandelbrot.bmp", "wb");
    if (file == NULL)
    {
        printf("Nie można utworzyć pliku Mandelbrot.bmp\n");
        return;
    }

    // Zapis nagłówka pliku BMP. Pola są zapisywane kolejno,
    // zgodnie z wymaganym układem nagłówka BMP.
    const unsigned char signature[2] = {'B', 'M'};
    fwrite(signature, 1, sizeof(signature), file);
    fwrite(&fileSize, 4, 1, file);
    const uint32_t reserved = 0;
    fwrite(&reserved, 4, 1, file);
    const uint32_t pixelOffset = 54;
    fwrite(&pixelOffset, 4, 1, file);
    const uint32_t infoHeaderSize = 40;
    fwrite(&infoHeaderSize, 4, 1, file);
    const int32_t bmpWidth = width;
    fwrite(&bmpWidth, 4, 1, file);
    const int32_t bmpHeight = height;
    fwrite(&bmpHeight, 4, 1, file);
    const uint16_t planes = 1;
    fwrite(&planes, 2, 1, file);
    const uint16_t bitsPerPixel = 24;
    fwrite(&bitsPerPixel, 2, 1, file);
    const uint32_t compression = 0;
    fwrite(&compression, 4, 1, file);
    fwrite(&imageSize, 4, 1, file);
    const int32_t xPixelsPerMeter = 0;
    const int32_t yPixelsPerMeter = 0;
    fwrite(&xPixelsPerMeter, 4, 1, file);
    fwrite(&yPixelsPerMeter, 4, 1, file);
    const uint32_t colorsUsed = 0;
    const uint32_t importantColors = 0;
    fwrite(&colorsUsed, 4, 1, file);
    fwrite(&importantColors, 4, 1, file);

    // Piksele 24-bitowego BMP zapisuje się w kolejności BGR.
    // Wiersze są tu zapisywane od góry do dołu, tak jak w dotychczasowym kodzie.
    unsigned char paddingBytes[3] = {0, 0, 0};
    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            // Wartość piksela to liczba iteracji zapisana w tablicy Mandelbrota.
            const int iterationCount = Mandel[y * width + x];

            // Logarytmiczne skalowanie rozkłada kolory bardziej równomiernie.
            int paletteIndex = (int)floor(
                5.0f * colorScale * log2f(1.0f * iterationCount + 1));
            paletteIndex = std::max(0, std::min(40, paletteIndex));

            // Dobieramy kanały z palety i układamy je w kolejności B, G, R.
            const unsigned char red = (unsigned char)palette[paletteIndex][0];
            const unsigned char green = (unsigned char)palette[paletteIndex][2];
            const unsigned char blue = (unsigned char)palette[paletteIndex][1];
            const unsigned char pixel[3] = {blue, green, red};
            fwrite(pixel, 1, 3, file);
        }

        // Dopełnienie jest potrzebne, aby następny wiersz zaczynał się
        // pod adresem podzielnym przez 4.
        fwrite(paddingBytes, 1, rowPaddingSize, file);
    }

    fclose(file);
}