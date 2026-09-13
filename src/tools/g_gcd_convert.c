/*
 * g_gcd_convert - convert the GCD/CPM electrode matrices between the binary
 *                 (row-major float32) format used by the simulation and a
 *                 human-readable text format.
 *
 * This is the GROMACS equivalent of the itptools "cvtBinaryToText" /
 * "cvtTextToBinary" sub-programs, kept for inspecting/debugging the
 * pre-computed electrode matrices (MatrixA.bin, inv_MatrixA_cc.bin, ...).
 *
 * Usage:
 *   g_gcd_convert -f in.bin  -o out.txt -to-text [-nrow R] [-ncol C]
 *   g_gcd_convert -f in.txt  -o out.bin -to-bin
 *
 * Binary files are raw row-major float32. For -to-text the dimensions default
 * to a square matrix inferred from the file size; -nrow/-ncol can override
 * (e.g. for the itptools "allMatrixA.bin" which stacks two N x N blocks).
 * The text format is whitespace-separated floats, one matrix row per line.
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage:\n"
            "  %s -f in.bin  -o out.txt -to-text [-nrow R] [-ncol C]\n"
            "  %s -f in.txt  -o out.bin -to-bin\n"
            "\n"
            "  -f        input file\n"
            "  -o        output file\n"
            "  -to-text  convert binary (row-major float32) -> text\n"
            "  -to-bin   convert text -> binary (row-major float32)\n"
            "  -nrow/-ncol  number of rows/columns (default: square, inferred)\n",
            prog, prog);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (p == NULL)
    {
        fprintf(stderr, "g_gcd_convert: out of memory (%lu bytes)\n", (unsigned long)n);
        exit(1);
    }
    return p;
}

int main(int argc, char *argv[])
{
    const char *fin = NULL;
    const char *fout = NULL;
    int         to_text = -1; /* -1 unset, 0 = -to-bin, 1 = -to-text */
    int         nrow = 0, ncol = 0;
    int         i, j;

    for (i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-f") == 0 && i + 1 < argc)
        {
            fin = argv[++i];
        }
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
        {
            fout = argv[++i];
        }
        else if (strcmp(argv[i], "-to-text") == 0)
        {
            to_text = 1;
        }
        else if (strcmp(argv[i], "-to-bin") == 0)
        {
            to_text = 0;
        }
        else if (strcmp(argv[i], "-nrow") == 0 && i + 1 < argc)
        {
            nrow = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "-ncol") == 0 && i + 1 < argc)
        {
            ncol = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            usage(argv[0]);
            return 0;
        }
        else
        {
            fprintf(stderr, "g_gcd_convert: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (fin == NULL || fout == NULL || to_text < 0)
    {
        usage(argv[0]);
        return 1;
    }

    if (to_text)
    {
        /* ----------------------------- binary -> text -------------------- */
        FILE *fb = fopen(fin, "rb");
        if (fb == NULL)
        {
            fprintf(stderr, "g_gcd_convert: cannot open '%s'\n", fin);
            return 1;
        }
        fseek(fb, 0, SEEK_END);
        long bytes = ftell(fb);
        fseek(fb, 0, SEEK_SET);
        if (bytes <= 0 || (bytes % (long)sizeof(float)) != 0)
        {
            fprintf(stderr, "g_gcd_convert: '%s' is not a float32 file\n", fin);
            fclose(fb);
            return 1;
        }
        long nfloat = bytes / (long)sizeof(float);
        if (nrow <= 0 || ncol <= 0)
        {
            int n = (int)(sqrt((double)nfloat) + 0.5);
            if ((long)n * n != nfloat)
            {
                fprintf(stderr,
                        "g_gcd_convert: '%s' is not square (%ld floats); "
                        "specify -nrow and -ncol.\n", fin, nfloat);
                fclose(fb);
                return 1;
            }
            nrow = ncol = n;
        }
        if ((long)nrow * (long)ncol != nfloat)
        {
            fprintf(stderr, "g_gcd_convert: -nrow %d x -ncol %d = %ld does not match %ld floats\n",
                    nrow, ncol, (long)nrow * (long)ncol, nfloat);
            fclose(fb);
            return 1;
        }
        float *buf = (float *)xmalloc((size_t)nfloat * sizeof(float));
        if (fread(buf, sizeof(float), (size_t)nfloat, fb) != (size_t)nfloat)
        {
            fprintf(stderr, "g_gcd_convert: short read on '%s'\n", fin);
            fclose(fb);
            return 1;
        }
        fclose(fb);

        FILE *ft = fopen(fout, "w");
        if (ft == NULL)
        {
            fprintf(stderr, "g_gcd_convert: cannot write '%s'\n", fout);
            return 1;
        }
        for (i = 0; i < nrow; i++)
        {
            for (j = 0; j < ncol; j++)
            {
                fprintf(ft, "%.8e ", (double)buf[(size_t)i * (size_t)ncol + (size_t)j]);
            }
            fprintf(ft, "\n");
        }
        fclose(ft);
        printf("g_gcd_convert: wrote %s (%d x %d)\n", fout, nrow, ncol);
        free(buf);
    }
    else
    {
        /* ----------------------------- text -> binary -------------------- */
        FILE *ft = fopen(fin, "r");
        if (ft == NULL)
        {
            fprintf(stderr, "g_gcd_convert: cannot open '%s'\n", fin);
            return 1;
        }
        /* First pass: count the whitespace-separated numbers. */
        long nval = 0;
        int  c, cur = 0;
        while ((c = fgetc(ft)) != EOF)
        {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
            {
                if (cur)
                {
                    nval++;
                }
                cur = 0;
            }
            else
            {
                cur = 1;
            }
        }
        if (cur)
        {
            nval++;
        }
        if (nval == 0)
        {
            fprintf(stderr, "g_gcd_convert: '%s' contains no numbers\n", fin);
            fclose(ft);
            return 1;
        }
        if (nrow > 0 && ncol > 0 && (long)nrow * (long)ncol != nval)
        {
            fprintf(stderr, "g_gcd_convert: -nrow %d x -ncol %d = %ld does not match %ld values\n",
                    nrow, ncol, (long)nrow * (long)ncol, nval);
            fclose(ft);
            return 1;
        }
        rewind(ft);

        float *buf = (float *)xmalloc((size_t)nval * sizeof(float));
        long   k    = 0;
        while (k < nval && fscanf(ft, "%f", &buf[k]) == 1)
        {
            k++;
        }
        fclose(ft);
        if (k != nval)
        {
            fprintf(stderr, "g_gcd_convert: parsed %ld of %ld values from '%s'\n", k, nval, fin);
            return 1;
        }

        FILE *fb = fopen(fout, "wb");
        if (fb == NULL)
        {
            fprintf(stderr, "g_gcd_convert: cannot write '%s'\n", fout);
            return 1;
        }
        if (fwrite(buf, sizeof(float), (size_t)nval, fb) != (size_t)nval)
        {
            fprintf(stderr, "g_gcd_convert: write error on '%s'\n", fout);
            fclose(fb);
            return 1;
        }
        fclose(fb);
        printf("g_gcd_convert: wrote %s (%ld floats)\n", fout, nval);
        free(buf);
    }

    return 0;
}
