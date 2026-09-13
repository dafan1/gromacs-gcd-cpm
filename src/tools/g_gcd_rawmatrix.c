/*
 * g_gcd_rawmatrix - build the raw electrode interaction matrix A (N x N) used
 *                   by the GCD/CPM constant-potential method.
 *
 * This is the GROMACS port of the itptools "matrix" sub-program. It evaluates
 * the Ewald electrode-electrode interaction kernel:
 *
 *   A_ij = real-space (erfc difference, minimum image over 9 cells)
 *        + self term
 *        + 3DC slab correction (only when -3dc 1)
 *        + reciprocal-space sum (explicit k-space, not PME)
 *
 * and writes A as row-major float32 (MatrixA.bin), which is the input of
 * g_gcd_matrix (-m1 / -m2). The electrode atoms are the first N atoms of the
 * .gro file, as in itptools.
 *
 * Usage:
 *   g_gcd_rawmatrix -f start.gro -n 7840 -o MatrixA.bin -k 28 38 280
 *
 * The defaults (-cutoff 1.2, -ewald 3.0967, -eta 1.979, -3dc 1) reproduce the
 * commands recorded for this project, e.g. data/MXENE/code.txt:
 *   itptools matrix -s / -f start.gro -n 7840 -k [28,38,280] -ewald 3.0967
 * Note: lengths are handled in Angstrom internally, so -ewald is in
 * Angstrom^-1 (itptools' built-in default was 0.2602844; this project uses
 * 3.0967). -k is the reciprocal-space grid (fourier-nx/y/z); it must be given
 * for production systems. -3dc defaults to 1 because itptools enables the 3DC
 * slab correction unless told otherwise.
 *
 * The reciprocal-space sum is O(N^2 * kx*ky*kz) and is parallelised with
 * OpenMP; it can take several minutes for large systems.
 *
 * Validated against the itptools binary: for openelectrode2 with identical
 * parameters the two matrices agree to ~5e-8 (relative), i.e. float32
 * precision.
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -f start.gro -n <N> [-o MatrixA.bin] [options]\n"
            "\n"
            "  -f      input .gro file (coordinates + box)\n"
            "  -n      number of electrode atoms (the first N atoms)\n"
            "  -o      output raw matrix (row-major float32)  [MatrixA.bin]\n"
            "  -cutoff real-space Coulomb cutoff in nm        [1.2]\n"
            "  -ewald  Ewald coefficient in Angstrom^-1       [3.0967]\n"
            "  -eta    Gaussian width parameter in Angstrom^-1[1.979]\n"
            "  -k      reciprocal grid nx ny nz               [1 1 1]\n"
            "  -3dc    1 for the 3DC slab correction, else 0  [1]\n"
            "  -txt    also write MatrixA.txt\n",
            prog);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (p == NULL)
    {
        fprintf(stderr, "g_gcd_rawmatrix: out of memory (%lu bytes)\n", (unsigned long)n);
        exit(1);
    }
    return p;
}

/* Read the first n atoms (coordinates in Angstrom, z shifted to the box
 * centre) and the box (Angstrom) from a .gro file. */
static void read_gro(const char *fn, int n, double **x_out, double box[3])
{
    FILE *f = fopen(fn, "r");
    char  line[512];
    int   nall, i;
    double *x;

    if (f == NULL)
    {
        fprintf(stderr, "g_gcd_rawmatrix: cannot open '%s'\n", fn);
        exit(1);
    }
    if (fgets(line, sizeof(line), f) == NULL || fgets(line, sizeof(line), f) == NULL)
    {
        fprintf(stderr, "g_gcd_rawmatrix: '%s' is too short\n", fn);
        exit(1);
    }
    nall = atoi(line);
    if (n <= 0 || n > nall)
    {
        fprintf(stderr, "g_gcd_rawmatrix: -n %d is invalid (file has %d atoms)\n", n, nall);
        exit(1);
    }
    x = (double *)xmalloc((size_t)n * 3 * sizeof(double));
    for (i = 0; i < nall; i++)
    {
        double xx, yy, zz;
        if (fgets(line, sizeof(line), f) == NULL)
        {
            fprintf(stderr, "g_gcd_rawmatrix: unexpected end of '%s'\n", fn);
            exit(1);
        }
        if (i < n)
        {
            if (sscanf(line + 20, "%lf %lf %lf", &xx, &yy, &zz) != 3)
            {
                fprintf(stderr, "g_gcd_rawmatrix: cannot parse atom %d in '%s'\n", i + 1, fn);
                exit(1);
            }
            x[3 * i + 0] = xx * 10.0;
            x[3 * i + 1] = yy * 10.0;
            x[3 * i + 2] = zz * 10.0;
        }
    }
    if (fgets(line, sizeof(line), f) == NULL ||
        sscanf(line, "%lf %lf %lf", &box[0], &box[1], &box[2]) != 3)
    {
        fprintf(stderr, "g_gcd_rawmatrix: cannot read the box line of '%s'\n", fn);
        exit(1);
    }
    fclose(f);
    box[0] *= 10.0;
    box[1] *= 10.0;
    box[2] *= 10.0;
    for (i = 0; i < n; i++)
    {
        x[3 * i + 2] -= box[2] / 2.0;
    }
    *x_out = x;
}

int main(int argc, char *argv[])
{
    const char *fgro = NULL;
    const char *fout = "MatrixA.bin";
    int         natoms = 0;
    double      cutoff = 1.2;         /* nm */
    double      g_ewald = 3.0967;     /* Angstrom^-1 (project value) */
    double      eta = 1.979;          /* Angstrom^-1 */
    int         kpoint[3] = { 1, 1, 1 };
    int         b3dc = 1;             /* itptools default: slab correction on */
    int         btxt = 0;
    int         i, j;

    for (i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-f") == 0 && i + 1 < argc)
        {
            fgro = argv[++i];
        }
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
        {
            fout = argv[++i];
        }
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc)
        {
            natoms = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "-cutoff") == 0 && i + 1 < argc)
        {
            cutoff = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "-ewald") == 0 && i + 1 < argc)
        {
            g_ewald = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "-eta") == 0 && i + 1 < argc)
        {
            eta = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "-3dc") == 0 && i + 1 < argc)
        {
            b3dc = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "-txt") == 0)
        {
            btxt = 1;
        }
        else if (strcmp(argv[i], "-k") == 0 && i + 3 < argc)
        {
            kpoint[0] = atoi(argv[++i]);
            kpoint[1] = atoi(argv[++i]);
            kpoint[2] = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            usage(argv[0]);
            return 0;
        }
        else
        {
            fprintf(stderr, "g_gcd_rawmatrix: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (fgro == NULL || natoms <= 0)
    {
        usage(argv[0]);
        return 1;
    }

    double *x;
    double  box[3];
    read_gro(fgro, natoms, &x, box);
    double volume = box[0] * box[1] * box[2];
    double cutoffA = cutoff * 10.0; /* nm -> Angstrom */

    printf("g_gcd_rawmatrix: %s  N=%d  box=(%.3f %.3f %.3f) A\n",
           fgro, natoms, box[0], box[1], box[2]);
    printf("  cutoff=%.4f nm  ewald=%.7f A^-1  eta=%.4f A^-1  k=%d %d %d  3dc=%d\n",
           cutoff, g_ewald, eta, kpoint[0], kpoint[1], kpoint[2], b3dc);

    /* ---------------- reciprocal-space setup (itptools calcKspaceFcCache) --- */
    double unitk[3], squnitk[3], gsqmx;
    double g_ewald_sq_inv = -1.0 / (g_ewald * g_ewald) / 4.0;
    int    kmax = kpoint[0];
    if (kpoint[1] > kmax) kmax = kpoint[1];
    if (kpoint[2] > kmax) kmax = kpoint[2];
    for (i = 0; i < 3; i++)
    {
        unitk[i]   = 2.0 * M_PI / box[i];
        squnitk[i] = unitk[i] * unitk[i];
    }
    {
        double gsqmxn[3];
        for (i = 0; i < 3; i++)
        {
            gsqmxn[i] = squnitk[i] * (double)kpoint[i] * (double)kpoint[i];
        }
        gsqmx = gsqmxn[0];
        if (gsqmxn[1] > gsqmx) gsqmx = gsqmxn[1];
        if (gsqmxn[2] > gsqmx) gsqmx = gsqmxn[2];
        gsqmx *= 1.00001;
    }

    double *fcCache1 = (double *)xmalloc((size_t)kmax * 3 * sizeof(double));
    for (i = 0; i < kmax * 3; i++)
    {
        fcCache1[i] = 0.0;
    }
    /* fcCache2 is a dense (kx+1)*(ky+1)*(kz+1) array, row-major. */
    size_t c2n = (size_t)(kpoint[0] + 1) * (size_t)(kpoint[1] + 1) * (size_t)(kpoint[2] + 1);
    double *fcCache2 = (double *)xmalloc(c2n * sizeof(double));
    for (i = 0; i < (int)c2n; i++)
    {
        fcCache2[i] = 0.0;
    }
#define FC2(a, b, c) fcCache2[((size_t)(a) * (size_t)(kpoint[1] + 1) + (size_t)(b)) * (size_t)(kpoint[2] + 1) + (size_t)(c)]

    for (i = 1; i <= kmax; i++)
    {
        double sqk;
        sqk = (double)i * i * squnitk[0];
        if (sqk <= gsqmx) fcCache1[(i - 1) * 3 + 0] = exp(sqk * g_ewald_sq_inv) / sqk / 4.0;
        sqk = (double)i * i * squnitk[1];
        if (sqk <= gsqmx) fcCache1[(i - 1) * 3 + 1] = exp(sqk * g_ewald_sq_inv) / sqk / 4.0;
        sqk = (double)i * i * squnitk[2];
        if (sqk <= gsqmx) fcCache1[(i - 1) * 3 + 2] = exp(sqk * g_ewald_sq_inv) / sqk / 4.0;
    }
    for (i = 1; i <= kpoint[0]; i++)
    {
        int l;
        for (l = 1; l <= kpoint[1]; l++)
        {
            double sqk = squnitk[0] * i * i + squnitk[1] * l * l;
            if (sqk <= gsqmx) FC2(i, l, 0) = exp(sqk * g_ewald_sq_inv) / sqk / 2.0;
        }
    }
    for (i = 1; i <= kpoint[2]; i++)
    {
        int l;
        for (l = 1; l <= kpoint[1]; l++)
        {
            double sqk = squnitk[1] * l * l + squnitk[2] * i * i;
            if (sqk <= gsqmx) FC2(0, l, i) = exp(sqk * g_ewald_sq_inv) / sqk / 2.0;
        }
    }
    for (i = 1; i <= kpoint[2]; i++)
    {
        int k;
        for (k = 1; k <= kpoint[0]; k++)
        {
            double sqk = squnitk[0] * k * k + squnitk[2] * i * i;
            if (sqk <= gsqmx) FC2(k, 0, i) = exp(sqk * g_ewald_sq_inv) / sqk / 2.0;
        }
    }
    for (i = 1; i <= kpoint[2]; i++)
    {
        int k, l;
        for (k = 1; k <= kpoint[0]; k++)
        {
            for (l = 1; l <= kpoint[1]; l++)
            {
                double sqk = squnitk[0] * k * k + squnitk[1] * l * l + squnitk[2] * i * i;
                if (sqk <= gsqmx) FC2(k, l, i) = exp(sqk * g_ewald_sq_inv) / sqk;
            }
        }
    }

    /* ---------------- assemble A ------------------------------------------ */
    double *A = (double *)xmalloc((size_t)natoms * (size_t)natoms * sizeof(double));
    for (i = 0; i < natoms * natoms; i++)
    {
        A[i] = 0.0;
    }
#define AAT(a, b) A[(size_t)(a) * (size_t)natoms + (size_t)(b)]

    /* reciprocal space (lower triangle, then symmetrise) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2)
#endif
    for (i = 0; i < natoms; i++)
    {
        int ii = i, jj, k, l, m;
        for (jj = 0; jj <= ii; jj++)
        {
            double dx[3], val = 0.0, sqk;
            for (m = 0; m < 3; m++)
            {
                dx[m] = x[3 * ii + m] - x[3 * jj + m];
            }
            for (m = 1; m <= kmax; m++)
            {
                sqk = (double)m * m * squnitk[0];
                if (sqk <= gsqmx) val += fcCache1[(m - 1) * 3 + 0] * cos(m * unitk[0] * dx[0]);
                sqk = (double)m * m * squnitk[1];
                if (sqk <= gsqmx) val += fcCache1[(m - 1) * 3 + 1] * cos(m * unitk[1] * dx[1]);
                sqk = (double)m * m * squnitk[2];
                if (sqk <= gsqmx) val += fcCache1[(m - 1) * 3 + 2] * cos(m * unitk[2] * dx[2]);
            }
            for (k = 1; k <= kpoint[0]; k++)
            {
                for (l = 1; l <= kpoint[1]; l++)
                {
                    sqk = squnitk[0] * k * k + squnitk[1] * l * l;
                    if (sqk <= gsqmx)
                        val += FC2(k, l, 0) * cos(k * unitk[0] * dx[0]) * cos(l * unitk[1] * dx[1]);
                }
            }
            for (m = 1; m <= kpoint[2]; m++)
            {
                for (l = 1; l <= kpoint[1]; l++)
                {
                    sqk = squnitk[1] * l * l + squnitk[2] * m * m;
                    if (sqk <= gsqmx)
                        val += FC2(0, l, m) * cos(l * unitk[1] * dx[1]) * cos(m * unitk[2] * dx[2]);
                }
            }
            for (m = 1; m <= kpoint[2]; m++)
            {
                for (k = 1; k <= kpoint[0]; k++)
                {
                    sqk = squnitk[0] * k * k + squnitk[2] * m * m;
                    if (sqk <= gsqmx)
                        val += FC2(k, 0, m) * cos(k * unitk[0] * dx[0]) * cos(m * unitk[2] * dx[2]);
                }
            }
            for (m = 1; m <= kpoint[2]; m++)
            {
                for (k = 1; k <= kpoint[0]; k++)
                {
                    for (l = 1; l <= kpoint[1]; l++)
                    {
                        sqk = squnitk[0] * k * k + squnitk[1] * l * l + squnitk[2] * m * m;
                        if (sqk <= gsqmx)
                            val += FC2(k, l, m) * cos(k * unitk[0] * dx[0])
                                                * cos(l * unitk[1] * dx[1])
                                                * cos(m * unitk[2] * dx[2]);
                    }
                }
            }
            AAT(ii, jj) = val;
        }
    }
    for (i = 0; i < natoms; i++)
    {
        for (j = 0; j < i; j++)
        {
            AAT(j, i) = AAT(i, j);
        }
    }
    {
        double fac = 32.0 * M_PI / volume;
        for (i = 0; i < natoms * natoms; i++)
        {
            A[i] *= fac;
        }
    }

    /* real space: sum over 9 periodic images (itptools calc_rReal) */
    {
        static const int ratio[9][2] = {
            { 0, 0 }, { 0, 1 }, { 0, -1 }, { 1, 0 }, { 1, 1 }, { 1, -1 }, { -1, 0 }, { -1, 1 }, { -1, -1 }
        };
        double c2 = cutoffA * cutoffA;
        double eta_sqrt2 = eta / sqrt(2.0);
        int    img, jj;
        for (i = 0; i < natoms; i++)
        {
            for (jj = 0; jj < natoms; jj++)
            {
                for (img = 0; img < 9; img++)
                {
                    double ddx = x[3 * i + 0] - (x[3 * jj + 0] + box[0] * ratio[img][0]);
                    double ddy = x[3 * i + 1] - (x[3 * jj + 1] + box[1] * ratio[img][1]);
                    double ddz = x[3 * i + 2] - x[3 * jj + 2];
                    double r2  = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (r2 < c2 && r2 > 1e-7)
                    {
                        double r = sqrt(r2);
                        AAT(i, jj) += (erfc(g_ewald * r) - erfc(eta_sqrt2 * r)) / r;
                    }
                }
            }
        }
    }

    /* self term (itptools calc_rSelf) */
    for (i = 0; i < natoms; i++)
    {
        AAT(i, i) += (sqrt(2.0) * eta - 2.0 * g_ewald) / sqrt(M_PI);
    }

    /* 3DC slab correction (itptools calc_rSlab) */
    if (b3dc)
    {
        for (i = 0; i < natoms; i++)
        {
            for (j = 0; j < natoms; j++)
            {
                AAT(i, j) += 4.0 * M_PI * x[3 * i + 2] * x[3 * j + 2] / volume;
            }
        }
    }

    /* ---------------- write ------------------------------------------------ */
    FILE *fo = fopen(fout, "wb");
    if (fo == NULL)
    {
        fprintf(stderr, "g_gcd_rawmatrix: cannot write '%s'\n", fout);
        return 1;
    }
    for (i = 0; i < natoms; i++)
    {
        for (j = 0; j < natoms; j++)
        {
            float v = (float)AAT(i, j);
            if (fwrite(&v, sizeof(float), 1, fo) != 1)
            {
                fprintf(stderr, "g_gcd_rawmatrix: write error on '%s'\n", fout);
                fclose(fo);
                return 1;
            }
        }
    }
    fclose(fo);
    printf("g_gcd_rawmatrix: wrote %s (%ld bytes)\n", fout,
           (long)natoms * (long)natoms * (long)sizeof(float));

    if (btxt)
    {
        char txt[1024];
        snprintf(txt, sizeof(txt), "%s.txt", fout);
        FILE *ft = fopen(txt, "w");
        if (ft != NULL)
        {
            for (i = 0; i < natoms; i++)
            {
                for (j = 0; j < natoms; j++)
                {
                    fprintf(ft, "%.8e ", AAT(i, j));
                }
                fprintf(ft, "\n");
            }
            fclose(ft);
            printf("g_gcd_rawmatrix: wrote %s\n", txt);
        }
    }

    free(x);
    free(A);
    free(fcCache1);
    free(fcCache2);
    return 0;
}
