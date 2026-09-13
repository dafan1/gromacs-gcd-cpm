/*
 * g_gcd_matrix - build the pre-computed electrode inverse matrix used by the
 *                GCD/CPM constant-potential (and constant-current) method.
 *
 * The simulation reads a square inverse matrix of size
 *   CPM (constant potential):  N+1   (N electrode sites + 1 constraint)
 *   GCD (constant current):    N+2   (N electrode sites + 2 constraints)
 * from the file given with -cpmmatrix. This tool produces that file from the
 * raw electrode interaction matrix A (N x N, float32, as produced by the
 * itptools "matrix" sub-program / MatrixA.bin).
 *
 * Two modes:
 *   -m1   M1 = [[A, -1], [1^T, 0]]                       -> (N+1)^2 inverse
 *   -m2   M2 = [[A, -D^T], [D, 0]]                       -> (N+2)^2 inverse
 *         with D[0] = indicator of the UserSetPot>0 electrode atoms and
 *         D[1] = indicator of the UserSetPot<0 atoms. The polarity and N are
 *         read from the GCD/CPM control file (itpgcd.bin, -control).
 *
 * The output is row-major float32, exactly what gmx_pme_do() expects. The
 * matrix is inverted in double precision (bundled LAPACK dgetrf/dgetri via
 * matrix_invert()) for stability and then written back as float32.
 *
 * NOTE: unlike itptools "getGCD", the two constraint groups of -m2 are defined
 * by the actual electrode polarity read from itpgcd.bin, not by "first half /
 * second half" of the atoms. This keeps the sign convention consistent with
 * the simulation code for any electrode ordering.
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "gmx_matrix.h"

/* The on-disk "real" of the control file (double build -> double). */
#ifdef GMX_DOUBLE
typedef double gcd_real;
#else
typedef float gcd_real;
#endif

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [-f MatrixA.bin] [-o inv_MatrixA_cc.bin] [-m1|-m2] [-control itpgcd.bin]\n"
            "\n"
            "  -f        input raw electrode matrix A (N x N float32)   [MatrixA.bin]\n"
            "  -o        output inverse matrix (row-major float32)      [inv_MatrixA_cc.bin]\n"
            "  -m1       build the N+1 inverse for constant potential (CPM)\n"
            "  -m2       build the N+2 inverse for constant current (GCD); needs -control\n"
            "  -control  GCD/CPM control file (itpgcd.bin), used by -m2  [itpgcd.bin]\n",
            prog);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (p == NULL)
    {
        fprintf(stderr, "g_gcd_matrix: out of memory (%lu bytes)\n", (unsigned long)n);
        exit(1);
    }
    return p;
}

int main(int argc, char *argv[])
{
    const char *fin    = "MatrixA.bin";
    const char *fout   = "inv_MatrixA_cc.bin";
    const char *fctrl  = "itpgcd.bin";
    int         mode   = 0; /* 0 = -m1 (CPM), 1 = -m2 (GCD) */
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
        else if (strcmp(argv[i], "-control") == 0 && i + 1 < argc)
        {
            fctrl = argv[++i];
        }
        else if (strcmp(argv[i], "-m1") == 0)
        {
            mode = 0;
        }
        else if (strcmp(argv[i], "-m2") == 0)
        {
            mode = 1;
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            usage(argv[0]);
            return 0;
        }
        else
        {
            fprintf(stderr, "g_gcd_matrix: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    /* ------------------------------------------------------------------ *
     * Read the raw N x N matrix A (float32).
     * ------------------------------------------------------------------ */
    FILE *fa = fopen(fin, "rb");
    if (fa == NULL)
    {
        fprintf(stderr, "g_gcd_matrix: cannot open input matrix '%s'\n", fin);
        return 1;
    }
    fseek(fa, 0, SEEK_END);
    long abytes = ftell(fa);
    fseek(fa, 0, SEEK_SET);
    if (abytes <= 0 || (abytes % (long)sizeof(float)) != 0)
    {
        fprintf(stderr, "g_gcd_matrix: '%s' is not a float32 file\n", fin);
        fclose(fa);
        return 1;
    }
    long nfloat = abytes / (long)sizeof(float);
    int  N      = (int)(sqrt((double)nfloat) + 0.5);
    if ((long)N * (long)N != nfloat)
    {
        fprintf(stderr, "g_gcd_matrix: '%s' does not hold a square matrix (%ld floats)\n",
                fin, nfloat);
        fclose(fa);
        return 1;
    }
    float *A = (float *)xmalloc((size_t)nfloat * sizeof(float));
    if (fread(A, sizeof(float), (size_t)nfloat, fa) != (size_t)nfloat)
    {
        fprintf(stderr, "g_gcd_matrix: short read on '%s'\n", fin);
        fclose(fa);
        return 1;
    }
    fclose(fa);

    int n = N + ((mode == 1) ? 2 : 1);
    printf("g_gcd_matrix: %s  N=%d  mode=%s  -> %d x %d inverse\n",
           fin, N, (mode == 1) ? "-m2 (GCD, N+2)" : "-m1 (CPM, N+1)", n, n);

    /* ------------------------------------------------------------------ *
     * Build the augmented matrix M (double, contiguous, row pointers).
     * ------------------------------------------------------------------ */
    double  *M = (double *)xmalloc((size_t)n * (size_t)n * sizeof(double));
    double **a = (double **)xmalloc((size_t)n * sizeof(double *));
    for (i = 0; i < n; i++)
    {
        a[i] = M + (size_t)i * (size_t)n;
    }
    for (i = 0; i < N; i++)
    {
        for (j = 0; j < N; j++)
        {
            a[i][j] = (double)A[(size_t)i * (size_t)N + (size_t)j];
        }
    }
    free(A);

    if (mode == 0)
    {
        /* M1 = [[A, -1], [1^T, 0]] */
        for (i = 0; i < N; i++)
        {
            a[i][N] = -1.0;
        }
        for (j = 0; j < N; j++)
        {
            a[N][j] = 1.0;
        }
        a[N][N] = 0.0;
    }
    else
    {
        /* Read itpgcd.bin: NUserSelectGrid and the per-record (pot, uid). */
        FILE *fc = fopen(fctrl, "rb");
        if (fc == NULL)
        {
            fprintf(stderr, "g_gcd_matrix: -m2 needs the control file '%s'\n", fctrl);
            return 1;
        }
        /* Layout (see gmx_pme_do): 4 int, 2 real, 5 int, 1 int, 1 real, 2 int,
         * 4 real, then NUserSelectGrid (int), then N records of 4 real + 1 int. */
        long off_nusg = 4 * (long)sizeof(int) + 2 * (long)sizeof(gcd_real)
                        + 5 * (long)sizeof(int) + (long)sizeof(int)
                        + (long)sizeof(gcd_real) + 2 * (long)sizeof(int)
                        + 4 * (long)sizeof(gcd_real);
        fseek(fc, off_nusg, SEEK_SET);
        int Nctrl = 0;
        if (fread(&Nctrl, sizeof(int), 1, fc) != 1)
        {
            fprintf(stderr, "g_gcd_matrix: cannot read NUserSelectGrid from '%s'\n", fctrl);
            fclose(fc);
            return 1;
        }
        if (Nctrl != N)
        {
            fprintf(stderr, "g_gcd_matrix: NUserSelectGrid=%d in '%s' but A is %d x %d\n",
                    Nctrl, fctrl, N, N);
            fclose(fc);
            return 1;
        }
        int *isPos = (int *)xmalloc((size_t)N * sizeof(int));
        int *isNeg = (int *)xmalloc((size_t)N * sizeof(int));
        for (i = 0; i < N; i++)
        {
            isPos[i] = 0;
            isNeg[i] = 0;
        }
        int npos = 0, nneg = 0, bad = 0;
        for (i = 0; i < N; i++)
        {
            gcd_real rec[4];
            int      uid = -1;
            if (fread(rec, sizeof(gcd_real), 4, fc) != 4
                || fread(&uid, sizeof(int), 1, fc) != 1)
            {
                fprintf(stderr, "g_gcd_matrix: short read on control record %d\n", i);
                fclose(fc);
                return 1;
            }
            if (uid < 0 || uid >= N)
            {
                bad++;
                continue;
            }
            if (rec[3] > 0.0)
            {
                isPos[uid] = 1;
                npos++;
            }
            else if (rec[3] < 0.0)
            {
                isNeg[uid] = 1;
                nneg++;
            }
        }
        fclose(fc);
        if (bad > 0 || npos == 0 || nneg == 0 || npos + nneg != N)
        {
            fprintf(stderr,
                    "g_gcd_matrix: electrode polarity is not a clean two-group split "
                    "(pos=%d neg=%d bad=%d N=%d). Check UserSetPot/UserElectrodeID in '%s'.\n",
                    npos, nneg, bad, N, fctrl);
            return 1;
        }
        printf("g_gcd_matrix: polarity from '%s': %d positive, %d negative electrode atoms\n",
               fctrl, npos, nneg);

        /* M2 = [[A, -D^T], [D, 0]], D[0] = positive, D[1] = negative. */
        for (i = 0; i < N; i++)
        {
            if (isPos[i])
            {
                a[i][N] = -1.0;
            }
            if (isNeg[i])
            {
                a[i][N + 1] = -1.0;
            }
        }
        for (i = 0; i < N; i++)
        {
            if (isPos[i])
            {
                a[N][i] = 1.0;
            }
            if (isNeg[i])
            {
                a[N + 1][i] = 1.0;
            }
        }
        free(isPos);
        free(isNeg);
    }

    /* ------------------------------------------------------------------ *
     * Invert (double) and write float32 row-major.
     * ------------------------------------------------------------------ */
    int info = matrix_invert(NULL, n, a);
    if (info != 0)
    {
        fprintf(stderr, "g_gcd_matrix: matrix_invert() failed at row %d\n", info);
        return 1;
    }

    FILE *fo = fopen(fout, "wb");
    if (fo == NULL)
    {
        fprintf(stderr, "g_gcd_matrix: cannot write '%s'\n", fout);
        return 1;
    }
    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            float v = (float)a[i][j];
            if (fwrite(&v, sizeof(float), 1, fo) != 1)
            {
                fprintf(stderr, "g_gcd_matrix: write error on '%s'\n", fout);
                fclose(fo);
                return 1;
            }
        }
    }
    fclose(fo);

    printf("g_gcd_matrix: wrote %s (%ld bytes)\n", fout,
           (long)n * (long)n * (long)sizeof(float));

    free(a);
    free(M);
    return 0;
}
