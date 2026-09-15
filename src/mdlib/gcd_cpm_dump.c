/*
 * gcd_cpm_dump.c - implementation of the optional GCD/CPM electrode dump.
 *
 * See include/gcd_cpm_dump.h for the file layout.  The MD core only writes
 * raw data here; all analysis is done offline by g_gcd_electrode.
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "typedefs.h"
#include "gmx_fatal.h"
#include "gcd_cpm_dump.h"

/* Set from the mdrun option -cpmdump (defined in src/kernel/mdrun.c). */
char *gcd_dump_file = NULL;
char *gcd_griddump_file = NULL;

/* Dump intervals in MD steps (mdrun options -cpmdumpnst / -cpmdumpgridnst).
 * 0 or 1 means every charge solve. */
int gcd_dump_nst = 0;
int gcd_griddump_nst = 0;

static const char GCD_DUMP_MAGIC[8] = { 'G','C','D','D','U','M','P','1' };
static const char GCD_GRID_MAGIC[8] = { 'G','C','D','G','R','I','D','1' };

void gcd_dump_write(const char *prefix, long long step, double time,
                    int nrec, const int *recid, const int *grp,
                    const real *pos, const real *q, const real *phi)
{
    char   fn[1024];
    FILE  *fp;
    int    i;
    int    ncol = 2;
    int    need_header;

    if (prefix == NULL || prefix[0] == '\0')
    {
        return;
    }

    snprintf(fn, sizeof(fn), "%s.dump", prefix);

    /* Fresh run (step 0) truncates; a continuation appends.  "ab+" lets us
     * inspect the size to decide whether the header is still needed. */
    fp = fopen(fn, (step > 0) ? "ab+" : "wb+");
    if (fp == NULL)
    {
        gmx_fatal(FARGS, "GCD/CPM dump: cannot open '%s'.", fn);
    }

    if (step > 0)
    {
        if (fseek(fp, 0, SEEK_END) != 0)
        {
            fclose(fp);
            gmx_fatal(FARGS, "GCD/CPM dump: cannot seek in '%s'.", fn);
        }
        need_header = (ftell(fp) == 0);
    }
    else
    {
        need_header = 1;
    }

    if (need_header)
    {
        fwrite(GCD_DUMP_MAGIC, sizeof(char), sizeof(GCD_DUMP_MAGIC), fp);
        fwrite(&nrec, sizeof(int), 1, fp);
        fwrite(&ncol, sizeof(int), 1, fp);
        for (i = 0; i < nrec; i++)
        {
            int id = (recid != NULL) ? recid[i] : i;
            fwrite(&id, sizeof(int), 1, fp);
        }
        for (i = 0; i < nrec; i++)
        {
            int gg = (grp != NULL) ? grp[i] : 0;
            fwrite(&gg, sizeof(int), 1, fp);
        }
        for (i = 0; i < 3*nrec; i++)
        {
            float pf = (pos != NULL) ? (float)pos[i] : 0.0f;
            fwrite(&pf, sizeof(float), 1, fp);
        }
    }

    fwrite(&step, sizeof(long long), 1, fp);
    fwrite(&time, sizeof(double), 1, fp);
    for (i = 0; i < nrec; i++)
    {
        float qf = (float)q[i];
        fwrite(&qf, sizeof(float), 1, fp);
    }
    for (i = 0; i < nrec; i++)
    {
        float pf = (float)phi[i];
        fwrite(&pf, sizeof(float), 1, fp);
    }

    fclose(fp);
}

void gcd_grid_dump_write(const char *prefix, long long step, double time,
                         int pnx, int pny, int pnz,
                         int nkx, int nky, int nkz,
                         int six, int siy, int siz, int order,
                         const double box[9], const real *grid)
{
    char   fn[1024];
    FILE  *fp;
    long   npn = (long)pnx*pny*pnz;
    long   i;
    int    need_header;

    if (prefix == NULL || prefix[0] == '\0')
    {
        return;
    }

    snprintf(fn, sizeof(fn), "%s.grid", prefix);

    fp = fopen(fn, (step > 0) ? "ab+" : "wb+");
    if (fp == NULL)
    {
        gmx_fatal(FARGS, "GCD/CPM grid dump: cannot open '%s'.", fn);
    }

    if (step > 0)
    {
        if (fseek(fp, 0, SEEK_END) != 0)
        {
            fclose(fp);
            gmx_fatal(FARGS, "GCD/CPM grid dump: cannot seek in '%s'.", fn);
        }
        need_header = (ftell(fp) == 0);
    }
    else
    {
        need_header = 1;
    }

    if (need_header)
    {
        fwrite(GCD_GRID_MAGIC, sizeof(char), sizeof(GCD_GRID_MAGIC), fp);
        fwrite(&pnx, sizeof(int), 1, fp);
        fwrite(&pny, sizeof(int), 1, fp);
        fwrite(&pnz, sizeof(int), 1, fp);
        fwrite(&nkx, sizeof(int), 1, fp);
        fwrite(&nky, sizeof(int), 1, fp);
        fwrite(&nkz, sizeof(int), 1, fp);
        fwrite(&six, sizeof(int), 1, fp);
        fwrite(&siy, sizeof(int), 1, fp);
        fwrite(&siz, sizeof(int), 1, fp);
        fwrite(&order, sizeof(int), 1, fp);
        fwrite(box, sizeof(double), 9, fp);
    }

    fwrite(&step, sizeof(long long), 1, fp);
    fwrite(&time, sizeof(double), 1, fp);
    for (i = 0; i < npn; i++)
    {
        float vf = (float)grid[i];
        fwrite(&vf, sizeof(float), 1, fp);
    }

    fclose(fp);
}
