/*
 * g_gcd_couple - electrode-ion coupling via the GCD/CPM potential grid.
 *
 * Reads a <prefix>.grid dump (mdrun -cpmdumpgrid) and a trajectory, and for
 * every ion (a molecule of the -ref group) interpolates the electrostatic
 * potential from the grid at its centre.  The ion count is then histogrammed
 * against the potential, giving rho(phi) and the potential of mean force.
 *
 * Usage:
 *   g_gcd_couple -grid <prefix> -f traj.trr -s topol.tpr -n index.ndx \
 *                -ref <iongroup> [-o out] [-nbin 100] [-low -5] [-up 5] \
 *                [-b 0] [-e -1] [-cen 2] [-molmode 0]
 *
 * Outputs:
 *   <out>.pmf.dat  phi(V) count density   (time-integrated histogram)
 *   <out>.pot.dat  step time mean_phi(V)  (per-frame mean over the ions)
 *
 * The grid is rank-local; this tool reads the single-rank <prefix>.grid.  For
 * a DD run stitch the per-rank files first (cpm_scripts/gridio.py) or use the
 * in-plane phi(z) PMF (cpm_scripts/pmf_profile.py).
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "typedefs.h"
#include "vec.h"
#include "smalloc.h"
#include "macros.h"
#include "statutil.h"
#include "tpxio.h"
#include "index.h"
#include "filenm.h"
#include "copyrite.h"
#include "gcd_analysis.h"

#define GRID_HDR (8 + 10*4 + 9*8)   /* magic + 10 int32 + 9 double */
#define POT_UNIT 0.010364272

typedef struct {
    int        pnx, pny, pnz;      /* global (stitched) grid dims */
    int        nkx, nky, nkz;
    int        order;
    double     box[9];
    long       nrec;
    long long *step;
    double    *time;
    int        nrank;
    FILE     **rfp;
    int       *rpnx, *rpny, *rpnz; /* rank-local dims */
    int       *rsx, *rsy, *rsz;    /* rank-local offsets */
    long      *rrecsize;
} gcd_potgrid_t;

static int grid_read_header(FILE *fp, int *pnx, int *pny, int *pnz,
                            int *nkx, int *nky, int *nkz,
                            int *six, int *siy, int *siz, int *order, double box[9])
{
    char magic[8];
    int  iv[10];

    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "GCDGRID1", 8) != 0)
    {
        return 1;
    }
    if (fread(iv, sizeof(int), 10, fp) != 10 ||
        fread(box, sizeof(double), 9, fp) != 9)
    {
        return 1;
    }
    *pnx = iv[0]; *pny = iv[1]; *pnz = iv[2];
    *nkx = iv[3]; *nky = iv[4]; *nkz = iv[5];
    *six = iv[6]; *siy = iv[7]; *siz = iv[8]; *order = iv[9];
    return 0;
}

static int grid_open(gcd_potgrid_t *G, const char *prefix)
{
    char fn[1024];
    int  i, r, have_single;

    memset(G, 0, sizeof(*G));

    snprintf(fn, sizeof(fn), "%s.grid", prefix);
    {
        FILE *t = fopen(fn, "rb");
        have_single = (t != NULL);
        if (t != NULL)
        {
            fclose(t);
        }
    }

    if (have_single)
    {
        G->nrank = 1;
    }
    else
    {
        G->nrank = 0;
        while (1)
        {
            FILE *t;
            snprintf(fn, sizeof(fn), "%s.r%d.grid", prefix, G->nrank);
            t = fopen(fn, "rb");
            if (t == NULL)
            {
                break;
            }
            fclose(t);
            G->nrank++;
        }
        if (G->nrank == 0)
        {
            fprintf(stderr, "g_gcd_couple: no grid file for prefix '%s'\n", prefix);
            return 1;
        }
    }

    snew(G->rfp, G->nrank);
    snew(G->rpnx, G->nrank); snew(G->rpny, G->nrank); snew(G->rpnz, G->nrank);
    snew(G->rsx, G->nrank); snew(G->rsy, G->nrank); snew(G->rsz, G->nrank);
    snew(G->rrecsize, G->nrank);

    for (r = 0; r < G->nrank; r++)
    {
        int    nkx, nky, nkz, order;
        double box[9];
        if (G->nrank == 1)
        {
            snprintf(fn, sizeof(fn), "%s.grid", prefix);
        }
        else
        {
            snprintf(fn, sizeof(fn), "%s.r%d.grid", prefix, r);
        }
        G->rfp[r] = fopen(fn, "rb");
        if (G->rfp[r] == NULL)
        {
            fprintf(stderr, "g_gcd_couple: cannot open '%s'\n", fn);
            return 1;
        }
        if (grid_read_header(G->rfp[r], &G->rpnx[r], &G->rpny[r], &G->rpnz[r],
                             &nkx, &nky, &nkz, &G->rsx[r], &G->rsy[r], &G->rsz[r],
                             &order, box) != 0)
        {
            fprintf(stderr, "g_gcd_couple: bad header in '%s'\n", fn);
            return 1;
        }
        G->rrecsize[r] = 16 + 4L*G->rpnx[r]*G->rpny[r]*G->rpnz[r];
        if (r == 0)
        {
            G->nkx = nkx; G->nky = nky; G->nkz = nkz;
            G->order = order;
            memcpy(G->box, box, sizeof(box));
        }
    }

    G->pnx = G->pny = G->pnz = 0;
    for (r = 0; r < G->nrank; r++)
    {
        if (G->rsx[r] + G->rpnx[r] > G->pnx) G->pnx = G->rsx[r] + G->rpnx[r];
        if (G->rsy[r] + G->rpny[r] > G->pny) G->pny = G->rsy[r] + G->rpny[r];
        if (G->rsz[r] + G->rpnz[r] > G->pnz) G->pnz = G->rsz[r] + G->rpnz[r];
    }

    {
        long sz;
        fseek(G->rfp[0], 0, SEEK_END);
        sz = ftell(G->rfp[0]);
        G->nrec = (sz - GRID_HDR)/G->rrecsize[0];
        if (G->nrec <= 0)
        {
            fprintf(stderr, "g_gcd_couple: no grid records\n");
            return 1;
        }
        snew(G->step, G->nrec);
        snew(G->time, G->nrec);
        for (i = 0; i < G->nrec; i++)
        {
            fseek(G->rfp[0], GRID_HDR + (long)i*G->rrecsize[0], SEEK_SET);
            if (fread(&G->step[i], sizeof(long long), 1, G->rfp[0]) != 1 ||
                fread(&G->time[i], sizeof(double), 1, G->rfp[0]) != 1)
            {
                fprintf(stderr, "g_gcd_couple: truncated grid record %d\n", i);
                return 1;
            }
        }
    }
    return 0;
}

/* nearest record by step */
static int grid_find(const gcd_potgrid_t *G, long long step)
{
    int i, best = 0;
    long long bd = -1;
    for (i = 0; i < G->nrec; i++)
    {
        long long d = G->step[i] - step;
        if (d < 0) d = -d;
        if (bd < 0 || d < bd) { bd = d; best = i; }
    }
    return best;
}

static void grid_read_record(const gcd_potgrid_t *G, int r, float *g)
{
    long n = (long)G->pnx*G->pny*G->pnz;
    long i;
    int  rr;

    for (i = 0; i < n; i++)
    {
        g[i] = 0.0f;
    }
    for (rr = 0; rr < G->nrank; rr++)
    {
        float *tmp = NULL;
        long   np = (long)G->rpnx[rr]*G->rpny[rr]*G->rpnz[rr];
        int    ix, iy, iz;
        snew(tmp, np);
        fseek(G->rfp[rr], GRID_HDR + (long)r*G->rrecsize[rr] + 16, SEEK_SET);
        if (fread(tmp, sizeof(float), np, G->rfp[rr]) != (size_t)np)
        {
            fprintf(stderr, "g_gcd_couple: short read rank %d record %d\n", rr, r);
        }
        for (ix = 0; ix < G->rpnx[rr]; ix++)
        {
            for (iy = 0; iy < G->rpny[rr]; iy++)
            {
                long sbase = ((long)ix*G->rpny[rr] + iy)*G->rpnz[rr];
                long gbase = (((long)(G->rsx[rr] + ix)*G->pny
                               + (G->rsy[rr] + iy))*G->pnz + G->rsz[rr]);
                for (iz = 0; iz < G->rpnz[rr]; iz++)
                {
                    g[gbase + iz] = tmp[sbase + iz];
                }
            }
        }
        sfree(tmp);
    }
}

static double grid_interp(const gcd_potgrid_t *G, const float *g, const rvec x)
{
    int    off = G->order/2 - 1;
    double spx = G->box[0]/G->nkx;
    double spy = G->box[4]/G->nky;
    double spz = G->box[8]/G->nkz;
    double jx, jy, jz, fx, fy, fz, c00, c01, c10, c11, c0, c1;
    int    jx0, jy0, jz0, jx1, jy1, jz1;
    int    ax0, ax1, ay0, ay1, az0, az1;

    jx = x[0]/spx; jy = x[1]/spy; jz = x[2]/spz;
    jx = fmod(jx, (double)G->nkx); if (jx < 0) jx += G->nkx;
    jy = fmod(jy, (double)G->nky); if (jy < 0) jy += G->nky;
    jz = fmod(jz, (double)G->nkz); if (jz < 0) jz += G->nkz;
    jx0 = (int)jx; jy0 = (int)jy; jz0 = (int)jz;
    fx = jx - jx0; fy = jy - jy0; fz = jz - jz0;
    jx1 = (jx0 + 1) % G->nkx;
    jy1 = (jy0 + 1) % G->nky;
    jz1 = (jz0 + 1) % G->nkz;
    ax0 = jx0 + off; ax1 = jx1 + off;
    ay0 = jy0 + off; ay1 = jy1 + off;
    az0 = jz0 + off; az1 = jz1 + off;

#define GV(a,b,c) ((double)g[((a)*G->pny + (b))*G->pnz + (c)])
    c00 = GV(ax0,ay0,az0)*(1-fz) + GV(ax0,ay0,az1)*fz;
    c01 = GV(ax0,ay1,az0)*(1-fz) + GV(ax0,ay1,az1)*fz;
    c10 = GV(ax1,ay0,az0)*(1-fz) + GV(ax1,ay0,az1)*fz;
    c11 = GV(ax1,ay1,az0)*(1-fz) + GV(ax1,ay1,az1)*fz;
    c0  = c00*(1-fy) + c01*fy;
    c1  = c10*(1-fy) + c11*fy;
#undef GV
    return c0*(1-fx) + c1*fx;
}

/* Electric field E = -grad(phi) at x, by central differences on the grid. */
static void grid_field(const gcd_potgrid_t *G, const float *g, const rvec x, double E[3])
{
    double spx = G->box[0]/G->nkx;
    double spy = G->box[4]/G->nky;
    double spz = G->box[8]/G->nkz;
    rvec   xp, xm;
    int    k;

    for (k = 0; k < 3; k++) { xp[k] = x[k]; xm[k] = x[k]; }
    xp[0] += 0.5*spx; xm[0] -= 0.5*spx;
    E[0] = -(grid_interp(G, g, xp) - grid_interp(G, g, xm))/spx;
    xp[0] = xm[0] = x[0];
    xp[1] += 0.5*spy; xm[1] -= 0.5*spy;
    E[1] = -(grid_interp(G, g, xp) - grid_interp(G, g, xm))/spy;
    xp[1] = xm[1] = x[1];
    xp[2] += 0.5*spz; xm[2] -= 0.5*spz;
    E[2] = -(grid_interp(G, g, xp) - grid_interp(G, g, xm))/spz;
}

int main(int argc, char *argv[])
{
    const char *desc[] = {
        "Electrode-ion coupling: interpolate the GCD/CPM potential grid at ion",
        "centres and histogram the ion count versus the potential (PMF)."
    };

    static char *gridprefix = NULL;
    static char *ref = NULL;
    static char *oprefix = NULL;
    static int   nbin = 100;
    static real  low = -5.0;
    static real  up = 5.0;
    static int   b = 0, e = -1;
    static int   cen = 2, molmode = 0, atoms = 0, partial = 0;

    t_pargs pa[] = {
        { "-grid",    FALSE, etSTR,  {&gridprefix}, "Grid dump prefix (<p>.grid)" },
        { "-ref",     FALSE, etSTR,  {&ref},        "Ion index group" },
        { "-o",       FALSE, etSTR,  {&oprefix},    "Output prefix [couple]" },
        { "-nbin",    FALSE, etINT,  {&nbin},       "Potential histogram bins [100]" },
        { "-low",     FALSE, etREAL, {&low},        "Potential lower bound (V) [-5]" },
        { "-up",      FALSE, etREAL, {&up},         "Potential upper bound (V) [5]" },
        { "-b",       FALSE, etINT,  {&b},          "First frame [0]" },
        { "-e",       FALSE, etINT,  {&e},          "Last frame (-1 = all) [-1]" },
        { "-cen",     FALSE, etINT,  {&cen},        "Center: 0 number 1 charge 2 mass 3 geom [2]" },
        { "-molmode", FALSE, etINT,  {&molmode},    "Molecule granularity [0]" },
        { "-atoms",   FALSE, etINT,  {&atoms},      "Atoms per molecule for molmode 2" },
        { "-partial", FALSE, etINT,  {&partial},    "Partial molecule policy [0]" }
    };

    t_filenm fnm[] = {
        { efTRX, NULL, NULL, ffREAD },
        { efTPS, NULL, NULL, ffREAD },
        { efNDX, NULL, NULL, ffOPTRD }
    };
#define NFILE asize(fnm)

    t_topology   top;
    int          ePBC;
    matrix       box;
    char         title[256];
    rvec        *xdum;
    output_env_t oenv;
    t_trxframe   fr;
    t_trxstatus *status;
    int          flags = TRX_READ_X;

    t_blocka    *grps = NULL;
    char       **gnames = NULL;
    int          refgrp = -1, g, i, m, d;
    gcd_objects_t ob;
    gcd_potgrid_t   G;
    float       *grid = NULL;
    long        *hist = NULL;
    double      *psum = NULL;
    double      *efx = NULL, *efy = NULL, *efz = NULL;
    long         nsum = 0;
    long         nframe = 0;
    char         outfn[1100];
    FILE        *fo;

    if (gridprefix == NULL) gridprefix = strdup("gdump");
    if (ref == NULL)        ref = strdup("System");
    if (oprefix == NULL)    oprefix = strdup("couple");

    parse_common_args(&argc, argv, PCA_CAN_VIEW | PCA_BE_NICE,
                      NFILE, fnm, asize(pa), pa, asize(desc), desc, 0, NULL, &oenv);

    read_tps_conf(ftp2fn(efTPS, NFILE, fnm), title, &top, &ePBC, &xdum, NULL, box, TRUE);

    if (grid_open(&G, gridprefix) != 0)
    {
        return 1;
    }
    snew(grid, (long)G.pnx*G.pny*G.pnz);

    {
        const char *ndx = ftp2fn_null(efNDX, NFILE, fnm);
        if (ndx == NULL)
        {
            gmx_fatal(FARGS, "an index file (-n) is required");
        }
        grps = init_index(ndx, &gnames);
        for (g = 0; g < grps->nr; g++)
        {
            if (strcmp(gnames[g], ref) == 0) { refgrp = g; break; }
        }
        if (refgrp < 0)
        {
            gmx_fatal(FARGS, "reference group '%s' not found", ref);
        }
        {
            int      nsel = grps->index[refgrp+1] - grps->index[refgrp];
            atom_id *selatoms = &grps->a[grps->index[refgrp]];
            char     errbuf[256];
            if (gcd_objects_build(&ob, &top, nsel, selatoms,
                                  (gcd_molmode_t)molmode, atoms,
                                  (gcd_partial_t)partial,
                                  errbuf, sizeof(errbuf)) != 0)
            {
                gmx_fatal(FARGS, "object selection failed: %s", errbuf);
            }
            fprintf(stderr, "Selected %d ions (%d atoms)\n", ob.nmol, ob.natoms);
        }
    }

    snew(hist, nbin);
    snew(psum, G.nrec);
    snew(efx, G.nrec);
    snew(efy, G.nrec);
    snew(efz, G.nrec);
    for (i = 0; i < nbin; i++) hist[i] = 0;

    if (!read_first_frame(oenv, &status, ftp2fn(efTRX, NFILE, fnm), &fr, flags))
    {
        gmx_fatal(FARGS, "cannot read trajectory");
    }
    do
    {
        if (nframe < b) { nframe++; continue; }
        if (e >= 0 && nframe >= e) break;

        {
            int    rec = grid_find(&G, (long long)fr.step);
            double sum = 0.0, sex = 0.0, sey = 0.0, sez = 0.0;
            grid_read_record(&G, rec, grid);
            gcd_objects_frame(&ob, &fr, fr.box, (gcd_center_t)cen);
            for (m = 0; m < ob.nmol; m++)
            {
                rvec   xc;
                double phi, E[3];
                for (d = 0; d < 3; d++) xc[d] = ob.cen[m][d];
                phi = grid_interp(&G, grid, xc)*POT_UNIT;
                grid_field(&G, grid, xc, E);
                sum += phi;
                sex += E[0]; sey += E[1]; sez += E[2];
                if (phi >= low && phi < up)
                {
                    int bin = (int)((phi - low)*nbin/(up - low));
                    if (bin >= 0 && bin < nbin) hist[bin]++;
                }
            }
            psum[rec] = (ob.nmol > 0) ? sum/ob.nmol : 0.0;
            efx[rec] = (ob.nmol > 0) ? sex/ob.nmol*POT_UNIT : 0.0;
            efy[rec] = (ob.nmol > 0) ? sey/ob.nmol*POT_UNIT : 0.0;
            efz[rec] = (ob.nmol > 0) ? sez/ob.nmol*POT_UNIT : 0.0;
            nsum++;
        }
        nframe++;
    } while (read_next_frame(oenv, status, &fr));
    close_trj(status);

    /* write pmf */
    snprintf(outfn, sizeof(outfn), "%s.pmf.dat", oprefix);
    fo = fopen(outfn, "w");
    if (fo == NULL) gmx_fatal(FARGS, "cannot write %s", outfn);
    fprintf(fo, "# g_gcd_couple v1\n");
    fprintf(fo, "# ion density vs electrode potential\n");
    fprintf(fo, "# phi(V) count density\n");
    {
        double dbin = (up - low)/nbin;
        long   tot = 0;
        double norm;
        for (i = 0; i < nbin; i++) tot += hist[i];
        norm = (tot > 0) ? (double)tot*dbin : 1.0;
        for (i = 0; i < nbin; i++)
        {
            double phi = low + (i + 0.5)*dbin;
            fprintf(fo, "%.6g %ld %.10g\n", phi, hist[i], hist[i]/norm);
        }
    }
    fclose(fo);

    snprintf(outfn, sizeof(outfn), "%s.pot.dat", oprefix);
    fo = fopen(outfn, "w");
    if (fo == NULL) gmx_fatal(FARGS, "cannot write %s", outfn);
    fprintf(fo, "# step time(ps) mean_phi(V)\n");
    for (i = 0; i < G.nrec; i++)
    {
        if (psum[i] != 0.0)
        {
            fprintf(fo, "%lld %.6g %.10g\n", G.step[i], G.time[i], psum[i]);
        }
    }
    fclose(fo);

    snprintf(outfn, sizeof(outfn), "%s.efield.dat", oprefix);
    fo = fopen(outfn, "w");
    if (fo == NULL) gmx_fatal(FARGS, "cannot write %s", outfn);
    fprintf(fo, "# step time(ps) Ex Ey Ez (V/nm, mean over ions)\n");
    for (i = 0; i < G.nrec; i++)
    {
        fprintf(fo, "%lld %.6g %.10g %.10g %.10g\n",
                G.step[i], G.time[i], efx[i], efy[i], efz[i]);
    }
    fclose(fo);

    printf("g_gcd_couple: wrote %s.pmf.dat, %s.pot.dat and %s.efield.dat (%ld frames, %d ions)\n",
           oprefix, oprefix, oprefix, nsum, ob.nmol);

    gcd_objects_free(&ob);
    sfree(grid); sfree(hist); sfree(psum);
    sfree(efx); sfree(efy); sfree(efz);
    sfree(G.step); sfree(G.time);
    {
        int r;
        for (r = 0; r < G.nrank; r++)
        {
            if (G.rfp[r] != NULL)
            {
                fclose(G.rfp[r]);
            }
        }
    }
    sfree(G.rfp); sfree(G.rpnx); sfree(G.rpny); sfree(G.rpnz);
    sfree(G.rsx); sfree(G.rsy); sfree(G.rsz); sfree(G.rrecsize);
    thanx(stderr);
    return 0;
}
