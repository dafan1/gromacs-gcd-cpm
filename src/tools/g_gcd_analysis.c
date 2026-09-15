/*
 * g_gcd_analysis - general GCD/CPM post-analysis driver.
 *
 * This is the "universal" driver described in docs/gcd_cpm_postanalysis.md:
 * it selects whole molecules from an index group (topology driven, order
 * independent), restricts them to a boolean combination of geometric regions
 * and accumulates one or more observables onto user-declared N-dimensional
 * grids.
 *
 * First cut (P1/P2): observables density/charge/mass/count, Cartesian and
 * cylindrical/spherical coordinate transforms, region expressions, and
 * time-averaged or time-resolved output.
 *
 * Usage:
 *   g_gcd_analysis -f traj.trr -s topol.tpr -n index.ndx \
 *                  -ref Li -com mass -config analysis.cfg -o profile
 *
 * The config file (default gcd_analysis.cfg) declares regions and outputs:
 *
 *   region up   = slab(z, 3, 5)
 *   region down = slab(z, -5, -3)
 *   region both = up + down
 *
 *   out dens density both avg  z:200:0:8
 *   out totq charge  both avg
 *   out prof charge  both none z:200:0:8
 *
 * An "out" line is:  out <name> <observable> <region> <avg|none> [dim:nbin:low:up ...]
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

#ifdef _OPENMP
#include <omp.h>
#endif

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

#define GCD_MAXREGION 32
#define GCD_MAXSHELL  8

static const char *gcd_comp_xyz[3] = { "x", "y", "z" };

/* Fixed wall atoms for the walllj observable (positions from a .gro file). */
static int   g_nwall = 0;
static rvec *g_wallx = NULL;

static int gcd_read_wall(const char *fn, int *nwall, rvec **wallx)
{
    FILE *fp = fopen(fn, "r");
    char  line[256];
    int   n, i;

    if (fp == NULL)
    {
        return 1;
    }
    if (fgets(line, sizeof(line), fp) == NULL ||
        fgets(line, sizeof(line), fp) == NULL)
    {
        fclose(fp);
        return 1;
    }
    n = atoi(line);
    if (n <= 0)
    {
        fclose(fp);
        return 1;
    }
    snew(*wallx, n);
    for (i = 0; i < n; i++)
    {
        if (fgets(line, sizeof(line), fp) == NULL)
        {
            break;
        }
        (*wallx)[i][0] = atof(line + 20);
        (*wallx)[i][1] = atof(line + 28);
        (*wallx)[i][2] = atof(line + 36);
    }
    fclose(fp);
    *nwall = i;
    return 0;
}

typedef struct {
    char           name[GCD_NAMELEN];
    gcd_regnode_t *reg;
} gcd_regdef_t;

typedef struct {
    char   a[GCD_NAMELEN];
    char   b[GCD_NAMELEN];
    double v;
} gcd_cutdef_t;

typedef struct {
    char          name[GCD_NAMELEN];
    gcd_obs_t     obs;
    char          region[GCD_NAMELEN];
    gcd_reduce_t  reduce;
    int           ndim;
    int           ncomp;
    int           nshell;
    double        shell_lo[GCD_MAXSHELL];
    double        shell_hi[GCD_MAXSHELL];
    char          shell_label[GCD_MAXSHELL][GCD_NAMELEN];
    gcd_axis_t    axis[GCD_MAXDIM];
    gcd_grid_t    grid;
    double       *den;      /* per-cell reference count (cn/bond) */
    /* survival state (reduce=survival) */
    signed char  *sstate;   /* [nshell*nmol*s_alloc] */
    int          *sbin;     /* [nmol*s_alloc] spatial cell or -1 */
    int           s_alloc;  /* frames allocated */
    /* msd state (reduce=msd) */
    double       *mtraj;    /* [nmol*3*s_alloc] unwrapped centers */
    int          *mbin;     /* [nmol*s_alloc] spatial cell or -1 */
    /* cluster histogram (obs=cluster) */
    long         *clhist;
    int           clmax;
    /* structure factor (obs=sk) */
    int           knx, kny;
    double       *skacc;
    double        sk_L1, sk_L2; /* reference in-plane box lengths */
    /* topology bonds (obs=tbond) */
    long         *tblhist;
    int           tblnb;
    double        tbllo, tblhi;
    /* solvation species (obs=species) */
    char        (*sp_names)[128];
    long         *sp_counts;
    int           sp_n;
    FILE         *ofp;      /* output file for traj/distmat */
} gcd_outdef_t;

static int parse_obs(const char *s, gcd_obs_t *o)
{
    if (strcmp(s, "density") == 0) { *o = gcdOBS_DENSITY; return 0; }
    if (strcmp(s, "charge")  == 0) { *o = gcdOBS_CHARGE;  return 0; }
    if (strcmp(s, "mass")    == 0) { *o = gcdOBS_MASS;    return 0; }
    if (strcmp(s, "count")   == 0) { *o = gcdOBS_COUNT;   return 0; }
    if (strcmp(s, "dipole")  == 0) { *o = gcdOBS_DIPOLE;  return 0; }
    if (strcmp(s, "current") == 0) { *o = gcdOBS_CURRENT; return 0; }
    if (strcmp(s, "cn")      == 0) { *o = gcdOBS_CN;      return 0; }
    if (strcmp(s, "bond")    == 0) { *o = gcdOBS_BOND;    return 0; }
    if (strcmp(s, "pos")     == 0) { *o = gcdOBS_POS;     return 0; }
    if (strcmp(s, "rdf")     == 0) { *o = gcdOBS_RDF;     return 0; }
    if (strcmp(s, "orient")  == 0) { *o = gcdOBS_ORIENT;  return 0; }
    if (strcmp(s, "velocity") == 0) { *o = gcdOBS_VELOCITY; return 0; }
    if (strcmp(s, "energy")  == 0) { *o = gcdOBS_ENERGY;  return 0; }
    if (strcmp(s, "force")   == 0) { *o = gcdOBS_FORCE;   return 0; }
    if (strcmp(s, "cluster") == 0) { *o = gcdOBS_CLUSTER; return 0; }
    if (strcmp(s, "sk")      == 0) { *o = gcdOBS_SK;      return 0; }
    if (strcmp(s, "rdf2d")   == 0) { *o = gcdOBS_RDF2D;   return 0; }
    if (strcmp(s, "freevol") == 0) { *o = gcdOBS_FREEVOL; return 0; }
    if (strcmp(s, "tbond")   == 0) { *o = gcdOBS_TBOND;   return 0; }
    if (strcmp(s, "species") == 0) { *o = gcdOBS_SPECIES; return 0; }
    if (strcmp(s, "traj")    == 0) { *o = gcdOBS_TRAJ;    return 0; }
    if (strcmp(s, "distmat") == 0) { *o = gcdOBS_DISTMAT; return 0; }
    if (strcmp(s, "localang") == 0) { *o = gcdOBS_LOCALANG; return 0; }
    if (strcmp(s, "walllj")   == 0) { *o = gcdOBS_WALLLJ;  return 0; }
    return 1;
}

static int obs_ncomp(gcd_obs_t o)
{
    if (o == gcdOBS_DIPOLE || o == gcdOBS_CURRENT || o == gcdOBS_VELOCITY ||
        o == gcdOBS_FORCE)
    {
        return 3;
    }
    if (o == gcdOBS_ENERGY)
    {
        return 2;   /* LJ, Coulomb */
    }
    return 1;
}

static int parse_reduce(const char *s, gcd_reduce_t *r)
{
    if (strcmp(s, "avg")  == 0) { *r = gcdRED_AVG;  return 0; }
    if (strcmp(s, "none") == 0) { *r = gcdRED_NONE; return 0; }
    if (strcmp(s, "acf")  == 0) { *r = gcdRED_ACF;  return 0; }
    if (strcmp(s, "survival") == 0) { *r = gcdRED_SURVIVAL; return 0; }
    if (strcmp(s, "msd")  == 0) { *r = gcdRED_MSD;  return 0; }
    if (strcmp(s, "vacf") == 0) { *r = gcdRED_VACF; return 0; }
    if (strcmp(s, "ngp")  == 0) { *r = gcdRED_NGP;  return 0; }
    if (strcmp(s, "vanhove") == 0) { *r = gcdRED_VANHOVE; return 0; }
    return 1;
}

/* parse "name:nbin:low:up" */
static int parse_dimspec(const char *s, gcd_axis_t *ax)
{
    char buf[256];
    char *tok;
    int   k = 0;
    strncpy(buf, s, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    tok = strtok(buf, ":");
    while (tok != NULL && k < 4)
    {
        switch (k)
        {
            case 0:
                strncpy(ax->name, tok, GCD_NAMELEN - 1);
                ax->name[GCD_NAMELEN - 1] = '\0';
                break;
            case 1: ax->nbin = atoi(tok); break;
            case 2: ax->low  = atof(tok); break;
            case 3: ax->up   = atof(tok); break;
        }
        tok = strtok(NULL, ":");
        k++;
    }
    return (k == 4) ? 0 : 1;
}

/* parse "lo:hi[:label]" for a pair shell */
static int parse_shellspec(const char *s, double *lo, double *hi, char *label)
{
    char buf[128];
    char *t;
    int   k = 0;
    strncpy(buf, s, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    label[0] = '\0';
    t = strtok(buf, ":");
    while (t != NULL && k < 3)
    {
        if (k == 0)      { *lo = atof(t); }
        else if (k == 1) { *hi = atof(t); }
        else             { strncpy(label, t, GCD_NAMELEN - 1); label[GCD_NAMELEN - 1] = '\0'; }
        t = strtok(NULL, ":");
        k++;
    }
    return (k >= 2) ? 0 : 1;
}

static void wrap_into_box(rvec x, const matrix box)
{
    int k;
    for (k = 0; k < 3; k++)
    {
        double L = box[k][k];
        if (L <= 0.0)
        {
            continue;
        }
        while (x[k] < 0.0)  x[k] += L;
        while (x[k] >= L)   x[k] -= L;
    }
}

/* Compute the autocorrelation C(lag) = <A(t).A(t+lag)> from a per-frame grid
 * (keep_time) and store it in dst with a leading lag axis. */
static void gcd_acf_from_grid(const gcd_grid_t *src, gcd_grid_t *dst, double dt)
{
    int        ntime  = src->ntime;
    long       ncell  = src->ncell;
    int        ncomp  = src->ncomp;
    int        maxlag = ntime/2;
    gcd_axis_t ax[GCD_MAXDIM + 1];
    int        d, lag, t, k;
    long       c;

    if (maxlag < 1)
    {
        maxlag = 1;
    }
    memset(ax, 0, sizeof(ax));
    strncpy(ax[0].name, "lag", GCD_NAMELEN - 1);
    ax[0].nbin = maxlag;
    ax[0].low  = 0.0;
    ax[0].up   = maxlag*dt;
    for (d = 0; d < src->ndim; d++)
    {
        ax[d + 1] = src->axis[d];
    }
    gcd_grid_init(dst, src->ndim + 1, ax, 0, 1, 1);
    dst->nsample = src->nsample;

    for (lag = 0; lag < maxlag; lag++)
    {
        int navail = ntime - lag;
        for (c = 0; c < ncell; c++)
        {
            double sum = 0.0;
            for (t = 0; t < navail; t++)
            {
                long b1 = ((long)t*ncell + c)*ncomp;
                long b2 = ((long)(t + lag)*ncell + c)*ncomp;
                for (k = 0; k < ncomp; k++)
                {
                    sum += src->acc[b1 + k]*src->acc[b2 + k];
                }
            }
            dst->acc[(long)lag*ncell + c] = (navail > 0) ? sum/navail : 0.0;
        }
    }
}

/* Compute the pair survival probability S(lag) per spatial cell and shell from
 * the stored per-frame association state. */
static void gcd_survival_from_state(const gcd_outdef_t *o, gcd_grid_t *dst,
                                    int ntime, int nmol, double dt)
{
    int        maxlag = ntime/2;
    long       spcell = o->grid.ncell;
    int        nsh    = o->nshell;
    gcd_axis_t ax[GCD_MAXDIM + 1];
    int        d, lag, t, s, m;
    long       bin;
    double    *num = NULL, *den = NULL;

    if (maxlag < 1)
    {
        maxlag = 1;
    }
    memset(ax, 0, sizeof(ax));
    strncpy(ax[0].name, "lag", GCD_NAMELEN - 1);
    ax[0].nbin = maxlag;
    ax[0].low  = 0.0;
    ax[0].up   = maxlag*dt;
    for (d = 0; d < o->grid.ndim; d++)
    {
        ax[d + 1] = o->grid.axis[d];
    }
    gcd_grid_init(dst, o->grid.ndim + 1, ax, 0, 1, nsh);
    dst->nsample = ntime;

    snew(num, spcell*nsh);
    snew(den, spcell*nsh);

    for (lag = 0; lag < maxlag; lag++)
    {
        int navail = ntime - lag;
        for (bin = 0; bin < spcell*nsh; bin++)
        {
            num[bin] = 0.0;
            den[bin] = 0.0;
        }
        for (t = 0; t < navail; t++)
        {
            for (m = 0; m < nmol; m++)
            {
                int cell = o->sbin[t*nmol + m];
                if (cell < 0)
                {
                    continue;
                }
                for (s = 0; s < nsh; s++)
                {
                    if (o->sstate[(t*nsh + s)*nmol + m])
                    {
                        long idx = (long)cell*nsh + s;
                        den[idx] += 1.0;
                        if (o->sstate[((t + lag)*nsh + s)*nmol + m])
                        {
                            num[idx] += 1.0;
                        }
                    }
                }
            }
        }
        for (bin = 0; bin < spcell*nsh; bin++)
        {
            dst->acc[(long)lag*spcell*nsh + bin] =
                (den[bin] > 0.0) ? num[bin]/den[bin] : 0.0;
        }
    }
    sfree(num);
    sfree(den);
}

/* Compute the mean square displacement <|r(t+lag)-r(t)|^2> per spatial cell
 * from the stored unwrapped center trajectories. */
static void gcd_msd_from_traj(const gcd_outdef_t *o, gcd_grid_t *dst,
                              int ntime, int nmol, double dt)
{
    int        maxlag = ntime/2;
    long       spcell = o->grid.ncell;
    gcd_axis_t ax[GCD_MAXDIM + 1];
    int        d, lag, t, m, k;
    long       bin;
    double    *sum = NULL, *den = NULL;

    if (maxlag < 1)
    {
        maxlag = 1;
    }
    memset(ax, 0, sizeof(ax));
    strncpy(ax[0].name, "lag", GCD_NAMELEN - 1);
    ax[0].nbin = maxlag;
    ax[0].low  = 0.0;
    ax[0].up   = maxlag*dt;
    for (d = 0; d < o->grid.ndim; d++)
    {
        ax[d + 1] = o->grid.axis[d];
    }
    gcd_grid_init(dst, o->grid.ndim + 1, ax, 0, 1, 1);
    dst->nsample = ntime;

    snew(sum, spcell);
    snew(den, spcell);
    for (lag = 0; lag < maxlag; lag++)
    {
        int navail = ntime - lag;
        for (bin = 0; bin < spcell; bin++)
        {
            sum[bin] = 0.0;
            den[bin] = 0.0;
        }
        for (t = 0; t < navail; t++)
        {
            for (m = 0; m < nmol; m++)
            {
                int    cell = o->mbin[t*nmol + m];
                double d2 = 0.0;
                if (cell < 0)
                {
                    continue;
                }
                for (k = 0; k < 3; k++)
                {
                    double a = o->mtraj[((long)t*nmol + m)*3 + k];
                    double b = o->mtraj[((long)(t + lag)*nmol + m)*3 + k];
                    d2 += (b - a)*(b - a);
                }
                sum[cell] += d2;
                den[cell] += 1.0;
            }
        }
        for (bin = 0; bin < spcell; bin++)
        {
            dst->acc[(long)lag*spcell + bin] =
                (den[bin] > 0.0) ? sum[bin]/den[bin] : 0.0;
        }
    }
    sfree(sum);
    sfree(den);
}

/* Per-molecule velocity autocorrelation <v(t).v(t+lag)> per spatial cell,
 * from the stored velocity-centre trajectories. */
static void gcd_vacf_from_traj(const gcd_outdef_t *o, gcd_grid_t *dst,
                               int ntime, int nmol, double dt)
{
    int        maxlag = ntime/2;
    long       spcell = o->grid.ncell;
    gcd_axis_t ax[GCD_MAXDIM + 1];
    int        d, lag, t, m, k;
    long       bin;
    double    *sum = NULL, *den = NULL;

    if (maxlag < 1)
    {
        maxlag = 1;
    }
    memset(ax, 0, sizeof(ax));
    strncpy(ax[0].name, "lag", GCD_NAMELEN - 1);
    ax[0].nbin = maxlag;
    ax[0].low  = 0.0;
    ax[0].up   = maxlag*dt;
    for (d = 0; d < o->grid.ndim; d++)
    {
        ax[d + 1] = o->grid.axis[d];
    }
    gcd_grid_init(dst, o->grid.ndim + 1, ax, 0, 1, 1);
    dst->nsample = ntime;

    snew(sum, spcell);
    snew(den, spcell);
    for (lag = 0; lag < maxlag; lag++)
    {
        int navail = ntime - lag;
        for (bin = 0; bin < spcell; bin++)
        {
            sum[bin] = 0.0;
            den[bin] = 0.0;
        }
        for (t = 0; t < navail; t++)
        {
            for (m = 0; m < nmol; m++)
            {
                int    cell = o->mbin[t*nmol + m];
                double c = 0.0;
                if (cell < 0)
                {
                    continue;
                }
                for (k = 0; k < 3; k++)
                {
                    double a = o->mtraj[((long)t*nmol + m)*3 + k];
                    double b = o->mtraj[((long)(t + lag)*nmol + m)*3 + k];
                    c += a*b;
                }
                sum[cell] += c;
                den[cell] += 1.0;
            }
        }
        for (bin = 0; bin < spcell; bin++)
        {
            dst->acc[(long)lag*spcell + bin] =
                (den[bin] > 0.0) ? sum[bin]/den[bin] : 0.0;
        }
    }
    sfree(sum);
    sfree(den);
}

static int uf_find(int *p, int x)
{
    while (p[x] != x)
    {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

static void uf_union(int *p, int a, int b)
{
    a = uf_find(p, a);
    b = uf_find(p, b);
    if (a != b)
    {
        p[a] = b;
    }
}

/* Build a t_pbc honoring the -periodic flags.  Non-periodic axes are disabled
 * by scaling their box vector (valid for orthorhombic boxes; a warning is
 * emitted for triclinic boxes, where this is not exact). */
static void gcd_set_pbc(t_pbc *pbc, int ePBC, const matrix box)
{
    matrix b;
    int    k, j;

    for (k = 0; k < 3; k++)
    {
        for (j = 0; j < 3; j++)
        {
            b[k][j] = box[k][j];
        }
    }
    if (b[YY][XX] != 0.0 || b[ZZ][XX] != 0.0 || b[ZZ][YY] != 0.0)
    {
        static int warned = 0;
        if (!warned && !(gcd_pbc[0] && gcd_pbc[1] && gcd_pbc[2]))
        {
            fprintf(stderr,
                    "gcd_analysis: triclinic box with a non-periodic axis; "
                    "the minimum image may be approximate.\n");
            warned = 1;
        }
    }
    else
    {
        for (k = 0; k < 3; k++)
        {
            if (!gcd_pbc[k])
            {
                b[k][k] *= 1000.0;
            }
        }
    }
    set_pbc(pbc, ePBC, b);
}

static double cen_dist2(const t_pbc *pbc, const rvec a, const rvec b)
{
    rvec dx;
    pbc_dx(pbc, a, b, dx);
    return dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2];
}

/* Volume element of one grid cell in the requested coordinate system.  The
 * declared axes contribute their bin width times the Jacobian factor at the
 * cell center (r for cylindrical, r^2 and sin(theta) for spherical); axes that
 * are not declared are integrated over their full domain.  Reduces to the
 * plain box volume for Cartesian coordinates. */
static double gcd_cell_dv(const gcd_grid_t *g, long cell, gcd_coord_t c,
                          const matrix box)
{
    int    idx[GCD_MAXDIM];
    long   rem = cell;
    double dv  = 1.0;
    int    has_r = 0, has_phi = 0, has_th = 0, has_z = 0;
    int    d;

    for (d = g->ndim - 1; d >= 0; d--)
    {
        idx[d] = (int)(rem % g->axis[d].nbin);
        rem   /= g->axis[d].nbin;
    }
    for (d = 0; d < g->ndim; d++)
    {
        double lo  = g->axis[d].low;
        double hi  = g->axis[d].up;
        double db  = (hi - lo)/g->axis[d].nbin;
        double mid = lo + (idx[d] + 0.5)*db;
        char   c0  = g->axis[d].name[0];

        dv *= db;
        if (c0 == 'r') has_r   = 1;
        if (c0 == 'p') has_phi = 1;
        if (c0 == 't') has_th  = 1;
        if (c0 == 'z') has_z   = 1;

        if (c == gcdCOORD_CYL && c0 == 'r')
        {
            dv *= mid;
        }
        if (c == gcdCOORD_SPH && c0 == 'r')
        {
            dv *= mid*mid;
        }
        if (c == gcdCOORD_SPH && c0 == 't')
        {
            dv *= fabs(sin(mid));
        }
    }
    if (c == gcdCOORD_CYL)
    {
        if (!has_phi) dv *= 2.0*M_PI;
        if (!has_z)   dv *= box[2][2];
        if (!has_r)
        {
            double rmax = 0.5*sqrt(box[0][0]*box[0][0] + box[1][1]*box[1][1]);
            dv *= 0.5*rmax*rmax;
        }
    }
    else if (c == gcdCOORD_SPH)
    {
        if (!has_th)  dv *= 2.0;
        if (!has_phi) dv *= 2.0*M_PI;
        if (!has_r)
        {
            double rmax = 0.5*sqrt(box[0][0]*box[0][0] + box[1][1]*box[1][1]
                                   + box[2][2]*box[2][2]);
            dv *= rmax*rmax*rmax/3.0;
        }
    }
    return dv;
}

/* Non-Gaussian parameters <r^2>, <r^4> and alpha2 = 3<r^4>/(5<r^2>^2)-1
 * per spatial cell, from the stored unwrapped centre trajectories. */
static void gcd_ngp_from_traj(const gcd_outdef_t *o, gcd_grid_t *dst,
                              int ntime, int nmol, double dt)
{
    int        maxlag = ntime/2;
    long       spcell = o->grid.ncell;
    gcd_axis_t ax[GCD_MAXDIM + 1];
    int        d, lag, t, m, k;
    long       bin;
    double    *s2 = NULL, *s4 = NULL, *den = NULL;

    if (maxlag < 1)
    {
        maxlag = 1;
    }
    memset(ax, 0, sizeof(ax));
    strncpy(ax[0].name, "lag", GCD_NAMELEN - 1);
    ax[0].nbin = maxlag;
    ax[0].low  = 0.0;
    ax[0].up   = maxlag*dt;
    for (d = 0; d < o->grid.ndim; d++)
    {
        ax[d + 1] = o->grid.axis[d];
    }
    gcd_grid_init(dst, o->grid.ndim + 1, ax, 0, 1, 3);
    dst->nsample = ntime;

    snew(s2, spcell);
    snew(s4, spcell);
    snew(den, spcell);
    for (lag = 0; lag < maxlag; lag++)
    {
        int navail = ntime - lag;
        for (bin = 0; bin < spcell; bin++)
        {
            s2[bin] = 0.0;
            s4[bin] = 0.0;
            den[bin] = 0.0;
        }
        for (t = 0; t < navail; t++)
        {
            for (m = 0; m < nmol; m++)
            {
                int    cell = o->mbin[t*nmol + m];
                double r2 = 0.0;
                if (cell < 0)
                {
                    continue;
                }
                for (k = 0; k < 3; k++)
                {
                    double a = o->mtraj[((long)t*nmol + m)*3 + k];
                    double b = o->mtraj[((long)(t + lag)*nmol + m)*3 + k];
                    double dv = b - a;
                    r2 += dv*dv;
                }
                s2[cell] += r2;
                s4[cell] += r2*r2;
                den[cell] += 1.0;
            }
        }
        for (bin = 0; bin < spcell; bin++)
        {
            double r2m = (den[bin] > 0.0) ? s2[bin]/den[bin] : 0.0;
            double r4m = (den[bin] > 0.0) ? s4[bin]/den[bin] : 0.0;
            double a2  = (r2m > 0.0) ? 3.0*r4m/(5.0*r2m*r2m) - 1.0 : 0.0;
            dst->acc[((long)lag*spcell + bin)*3 + 0] = r2m;
            dst->acc[((long)lag*spcell + bin)*3 + 1] = r4m;
            dst->acc[((long)lag*spcell + bin)*3 + 2] = a2;
        }
    }
    sfree(s2);
    sfree(s4);
    sfree(den);
}

/* Set the explicit lag-axis values of a lag-based grid from the frame times,
 * so the output is correct even when the trajectory spacing is non-uniform. */
static void gcd_set_lagvals(gcd_grid_t *g, const double *ftimes, int ntime, double dt)
{
    int ml = g->axis[0].nbin;
    int L;
    snew(g->lagvals, ml);
    for (L = 0; L < ml; L++)
    {
        g->lagvals[L] = (ftimes != NULL && L < ntime) ? ftimes[L] - ftimes[0]
                                                      : (double)L*dt;
    }
    g->nlagvals = ml;
}

/* Van Hove self-correlation G_s(r, lag): histogram of the displacement
 * magnitude at a fixed lag, per spatial cell, normalised by the number of
 * samples and the bin width.  The radial axis is the first output axis. */
static void gcd_vanhove_from_traj(const gcd_outdef_t *o, gcd_grid_t *dst,
                                  int ntime, int nmol, int lag, double dt)
{
    long   sp_n = 1;
    int    d, t, m, k;
    long   rb, spc;
    double rlo = o->axis[0].low;
    double rhi = o->axis[0].up;
    int    nr  = o->axis[0].nbin;
    double dr  = (rhi - rlo)/nr;
    double *den = NULL;

    if (lag < 1)
    {
        lag = ntime/2;
    }
    if (lag < 1)  lag = 1;
    if (lag >= ntime) lag = ntime - 1;
    for (d = 1; d < o->ndim; d++)
    {
        sp_n *= o->axis[d].nbin;
    }

    gcd_grid_init(dst, o->ndim, o->axis, 0, 1, 1);
    dst->nsample = ntime;

    snew(den, sp_n);
    for (t = 0; t + lag < ntime; t++)
    {
        for (m = 0; m < nmol; m++)
        {
            long   spcell = o->mbin[t*nmol + m];
            double r2 = 0.0, r;
            if (spcell < 0)
            {
                continue;
            }
            for (k = 0; k < 3; k++)
            {
                double a = o->mtraj[((long)t*nmol + m)*3 + k];
                double b = o->mtraj[((long)(t + lag)*nmol + m)*3 + k];
                double dv = b - a;
                r2 += dv*dv;
            }
            r = sqrt(r2);
            den[spcell] += 1.0;
            if (r < rlo || r >= rhi)
            {
                continue;
            }
            rb = (long)((r - rlo)/dr);
            if (rb >= 0 && rb < nr)
            {
                dst->acc[rb*sp_n + spcell] += 1.0;
            }
        }
    }
    for (rb = 0; rb < nr; rb++)
    {
        for (spc = 0; spc < sp_n; spc++)
        {
            if (den[spc] > 0.0 && dr > 0.0)
            {
                dst->acc[rb*sp_n + spc] /= (den[spc]*dr);
            }
        }
    }
    sfree(den);
}

int main(int argc, char *argv[])
{
    const char *desc[] = {
        "General GCD/CPM post-analysis: topology-driven molecule selection,",
        "boolean region expressions and N-dimensional observable binning.",
        "See docs/gcd_cpm_postanalysis.md for the design."
    };

    static char  *ref      = NULL;
    static char  *sel      = NULL;
    static char  *config   = NULL;
    static char  *oprefix  = NULL;
    static int    com      = 2;
    static real   rmin     = 0.0;
    static real   rmax     = 1.2;
    static real   epsilon  = 1.0;
    static real   kmax     = 3.0;
    static int    kdim     = 2;
    static real   probe_r  = 0.0;
    static real   probe_dx = 0.1;
    static real   atom_r   = 0.15;
    static int    pD = -1, pH = -1, pA = -1;
    static real   bondangle = 0.0;
    static real   tbl_lo = 0.0, tbl_hi = 1.0;
    static int    tbl_nb = 100;
    static char  *selgroups = NULL;
    static char  *selcutoffs = NULL;
    static char  *periodic = NULL;
    static int    nt       = 0;
    static int    dipole_ref = 0;
    static rvec   dipole_origin = {0.0, 0.0, 0.0};
    static int    current_mode = 0;
    static int    vlag     = -1;
    static char  *wall_file = NULL;
    static real   wall_sigma = 0.3;
    static real   wall_eps   = 0.5;
    static int    coords   = 0;
    static int    molmode  = 0;
    static int    atoms    = 0;
    static int    partial  = 0;
    static int    wrap     = 1;
    static int    b        = 0;
    static int    e        = -1;
    static rvec   center   = {0.0, 0.0, 0.0};
    static rvec   axis     = {0.0, 0.0, 1.0};
    static char  *cylcenter = NULL;
    static int    pA1      = -1;
    static int    pA2      = -1;
    static int    pA3      = -1;
    static int    orient_mode = 0;
    static rvec   orient_vec  = {0.0, 0.0, 1.0};

    t_pargs pa[] = {
        { "-ref",     FALSE, etSTR,  {&ref},
          "Reference index group name (whole molecules are selected)" },
        { "-sel",     FALSE, etSTR,  {&sel},
          "Selection index group for cn/bond observables" },
        { "-rmin",    FALSE, etREAL, {&rmin},
          "Inner pair cutoff for cn/bond (nm) [0]" },
        { "-rmax",    FALSE, etREAL, {&rmax},
          "Outer pair cutoff for cn/bond/energy (nm) [1.2]" },
        { "-D",       FALSE, etREAL, {&epsilon},
          "Dielectric constant for the energy Coulomb term [1]" },
        { "-kmax",    FALSE, etREAL, {&kmax},
          "Maximum in-plane |k| for the structure factor (1/nm) [3]" },
        { "-kdim",    FALSE, etINT,  {&kdim},
          "Normal direction for the in-plane structure factor (0/1/2) [2]" },
        { "-probe",   FALSE, etREAL, {&probe_r},
          "Probe radius for free-volume sampling (nm) [0]" },
        { "-dx",      FALSE, etREAL, {&probe_dx},
          "Free-volume probe lattice spacing (nm) [0.1]" },
        { "-ratom",   FALSE, etREAL, {&atom_r},
          "Obstacle atom radius for free volume (nm) [0.15]" },
        { "-pD",      FALSE, etINT,  {&pD},
          "Donor atom index (in molecule) for the bond angle criterion" },
        { "-pH",      FALSE, etINT,  {&pH},
          "Hydrogen atom index for the bond angle criterion" },
        { "-pA",      FALSE, etINT,  {&pA},
          "Acceptor atom index (in selection molecule) for the bond angle" },
        { "-bondangle", FALSE, etREAL, {&bondangle},
          "Minimum D-H...A angle (deg) for the bond criterion; 0 disables it" },
        { "-tbllo",   FALSE, etREAL, {&tbl_lo},
          "Topology bond length histogram lower bound (nm) [0]" },
        { "-tblhi",   FALSE, etREAL, {&tbl_hi},
          "Topology bond length histogram upper bound (nm) [1]" },
        { "-tblnb",   FALSE, etINT,  {&tbl_nb},
          "Topology bond length histogram bins [100]" },
        { "-selgroups", FALSE, etSTR, {&selgroups},
          "Comma-separated selection groups for the species observable" },
        { "-cutoff",  FALSE, etSTR,  {&selcutoffs},
          "Comma-separated cutoffs (nm) for -selgroups" },
        { "-periodic", FALSE, etSTR, {&periodic},
          "Periodic axes, e.g. 1,1,0 or x,y (unlisted axes are non-periodic)" },
        { "-config",  FALSE, etSTR,  {&config},
          "Config file with region/out declarations [gcd_analysis.cfg]" },
        { "-cen",     FALSE, etINT,  {&com},
          "Molecule center: 0 number, 1 charge, 2 mass, 3 geometry" },
        { "-coords",  FALSE, etINT,  {&coords},
          "Coordinate system: 0 cart, 1 cylindrical, 2 spherical" },
        { "-molmode", FALSE, etINT,  {&molmode},
          "Molecule granularity: 0 topology, 1 residue, 2 atoms, 3 atom" },
        { "-atoms",   FALSE, etINT,  {&atoms},
          "Atoms per molecule for -molmode 2" },
        { "-partial", FALSE, etINT,  {&partial},
          "Partial molecule policy: 0 error, 1 ignore, 2 fragment" },
        { "-center",  FALSE, etRVEC, {center},
          "Center for cylindrical/spherical coordinates" },
        { "-axis",    FALSE, etRVEC, {axis},
          "Axis for cylindrical coordinates / polar direction" },
        { "-cylcenter", FALSE, etSTR, {&cylcenter},
          "Index group whose per-frame center replaces -center (moving frame)" },
        { "-wrap",    FALSE, etINT,  {&wrap},
          "Wrap centers into the box before region/binning (1/0)" },
        { "-pA1",     FALSE, etINT,  {&pA1},
          "First atom index (in molecule) defining the orientation" },
        { "-pA2",     FALSE, etINT,  {&pA2},
          "Second atom index defining the orientation" },
        { "-pA3",     FALSE, etINT,  {&pA3},
          "Third atom index defining the orientation" },
        { "-orient",  FALSE, etINT,  {&orient_mode},
          "Orientation vector: 0 bisector (r2-r1)+(r3-r1), 1 normal (r2-r1)x(r3-r1)" },
        { "-vec",     FALSE, etRVEC, {orient_vec},
          "Reference direction for the orientation angle [0 0 1]" },
        { "-b",       FALSE, etINT,  {&b},
          "First frame index to accumulate [0]" },
        { "-e",       FALSE, etINT,  {&e},
          "Last frame index (exclusive, -1 = all) [-1]" },
        { "-o",       FALSE, etSTR,  {&oprefix},
          "Output prefix [analysis]" },
        { "-nt",      FALSE, etINT,  {&nt},
          "Number of OpenMP threads (0 = system default) [0]" },
        { "-dipole-ref", FALSE, etINT, {&dipole_ref},
          "Dipole reference: 0 com, 1 origin, 2 -dipole-origin [0]" },
        { "-dipole-origin", FALSE, etRVEC, {dipole_origin},
          "Reference point for -dipole-ref 2 [0 0 0]" },
        { "-current-mode", FALSE, etINT, {&current_mode},
          "Current: 0 atomwise sum q*v, 1 molecular Q_mol*v_com [0]" },
        { "-vlag", FALSE, etINT, {&vlag},
          "Lag (frames) for reduce=vanhove [-1 = ntime/2]" },
        { "-wall", FALSE, etSTR, {&wall_file},
          "Wall-atom .gro file for the walllj observable" },
        { "-wallsigma", FALSE, etREAL, {&wall_sigma},
          "Wall-atom LJ sigma (nm) [0.3]" },
        { "-walleps", FALSE, etREAL, {&wall_eps},
          "Wall-atom LJ epsilon (kJ/mol) [0.5]" }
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
    const char  *trx_file, *tps_file, *ndx_file;
    t_trxframe   fr;
    t_trxstatus *status;
    int          flags = TRX_READ_X;

    t_blocka    *grps = NULL;
    char       **gnames = NULL;
    int          refgrp = -1;
    atom_id     *cengrp_atoms = NULL;
    real        *cengrp_w = NULL;
    int          ncengrp = 0;
    int          i, g;

    gcd_objects_t ob;
    gcd_objects_t obsel;
    gcd_objects_t sgroups[GCD_MAXSEL];
    int           nsgroup = 0;
    double        sgroup_cut[GCD_MAXSEL];
    char          sgroup_names[GCD_MAXSEL][GCD_NAMELEN];
    int           have_sel = 0;
    int           need_pairs = 0;
    t_pbc         pbc;
    rvec          cen_use;
    int          *paircounts = NULL;
    int          *shellcount = NULL;
    int           shellcount_alloc = 0;
    int          *uf_parent = NULL, *uf_size = NULL;
    int           uf_alloc = 0;
    double       *ftimes = NULL;
    int           ftimes_alloc = 0;
    gcd_cutdef_t  cuts[64];
    int           ncut = 0;
    double       *cutmatrix = NULL;
    int           cut_nspb = 0;
    double       *mol_charge = NULL;
    double       *mol_mass = NULL;

    gcd_regdef_t regions[GCD_MAXREGION];
    int          nregion = 0;
    const char  *rnames[GCD_MAXREGION];
    gcd_regnode_t *rregs[GCD_MAXREGION];
    gcd_outdef_t outs[GCD_MAXOUT];
    int          nout = 0;
    FILE        *fcfg;
    char         line[1024];

    int          iframe = 0, acc_index = 0;
    char         outfn[1024];

    if (ref == NULL)    ref = strdup("System");
    if (config == NULL) config = strdup("gcd_analysis.cfg");
    if (oprefix == NULL) oprefix = strdup("analysis");

    parse_common_args(&argc, argv, PCA_CAN_VIEW | PCA_BE_NICE,
                      NFILE, fnm, asize(pa), pa, asize(desc), desc,
                      0, NULL, &oenv);

    trx_file = ftp2fn(efTRX, NFILE, fnm);
    tps_file = ftp2fn(efTPS, NFILE, fnm);
    ndx_file = ftp2fn_null(efNDX, NFILE, fnm);

#ifdef _OPENMP
    if (nt > 0)
    {
        omp_set_num_threads(nt);
    }
    fprintf(stderr, "OpenMP threads: %d\n", omp_get_max_threads());
#endif

    read_tps_conf(tps_file, title, &top, &ePBC, &xdum, NULL, box, TRUE);
    memset(&obsel, 0, sizeof(obsel));

    /* per-axis periodicity for the minimum-image helpers */
    if (periodic != NULL)
    {
        if (strchr(periodic, ',') != NULL)
        {
            sscanf(periodic, "%d,%d,%d", &gcd_pbc[0], &gcd_pbc[1], &gcd_pbc[2]);
        }
        else
        {
            gcd_pbc[0] = gcd_pbc[1] = gcd_pbc[2] = 0;
            if (strchr(periodic, 'x') != NULL || strchr(periodic, 'X') != NULL) gcd_pbc[0] = 1;
            if (strchr(periodic, 'y') != NULL || strchr(periodic, 'Y') != NULL) gcd_pbc[1] = 1;
            if (strchr(periodic, 'z') != NULL || strchr(periodic, 'Z') != NULL) gcd_pbc[2] = 1;
        }
        fprintf(stderr, "Periodic axes: %d,%d,%d\n", gcd_pbc[0], gcd_pbc[1], gcd_pbc[2]);
    }

    if (ndx_file == NULL)
    {
        gmx_fatal(FARGS, "an index file (-n) is required");
    }
    grps = init_index(ndx_file, &gnames);
    for (g = 0; g < grps->nr; g++)
    {
        if (strcmp(gnames[g], ref) == 0)
        {
            refgrp = g;
            break;
        }
    }
    if (refgrp < 0)
    {
        gmx_fatal(FARGS, "reference group '%s' not found in %s", ref, ndx_file);
    }

    {
        int      nsel = grps->index[refgrp + 1] - grps->index[refgrp];
        atom_id *selatoms = &grps->a[grps->index[refgrp]];
        char     errbuf[256];
        if (gcd_objects_build(&ob, &top, nsel, selatoms,
                              (gcd_molmode_t)molmode, atoms,
                              (gcd_partial_t)partial,
                              errbuf, sizeof(errbuf)) != 0)
        {
            gmx_fatal(FARGS, "object selection failed: %s", errbuf);
        }
        fprintf(stderr, "Selected %d molecules (%d atoms, %d species)\n",
                ob.nmol, ob.natoms, ob.nspecies);
    }

    if (sel != NULL)
    {
        int selgrp = -1;
        for (g = 0; g < grps->nr; g++)
        {
            if (strcmp(gnames[g], sel) == 0)
            {
                selgrp = g;
                break;
            }
        }
        if (selgrp < 0)
        {
            gmx_fatal(FARGS, "selection group '%s' not found in %s", sel, ndx_file);
        }
        {
            int      nsel = grps->index[selgrp + 1] - grps->index[selgrp];
            atom_id *selatoms = &grps->a[grps->index[selgrp]];
            char     errbuf[256];
            if (gcd_objects_build(&obsel, &top, nsel, selatoms,
                                  (gcd_molmode_t)molmode, atoms,
                                  (gcd_partial_t)partial,
                                  errbuf, sizeof(errbuf)) != 0)
            {
                gmx_fatal(FARGS, "selection object build failed: %s", errbuf);
            }
            have_sel = 1;
            fprintf(stderr, "Selected %d selection molecules (%d atoms)\n",
                    obsel.nmol, obsel.natoms);
        }
    }

    if (cylcenter != NULL)
    {
        int cg = -1;
        for (g = 0; g < grps->nr; g++)
        {
            if (strcmp(gnames[g], cylcenter) == 0)
            {
                cg = g;
                break;
            }
        }
        if (cg < 0)
        {
            gmx_fatal(FARGS, "cylcenter group '%s' not found in %s",
                      cylcenter, ndx_file);
        }
        ncengrp      = grps->index[cg + 1] - grps->index[cg];
        cengrp_atoms = &grps->a[grps->index[cg]];
        if (com == gcdCEN_CHARGE || com == gcdCEN_MASS)
        {
            int j;
            snew(cengrp_w, ncengrp);
            for (j = 0; j < ncengrp; j++)
            {
                int ga = cengrp_atoms[j];
                cengrp_w[j] = (com == gcdCEN_CHARGE) ? top.atoms.atom[ga].q
                                                     : top.atoms.atom[ga].m;
            }
        }
        fprintf(stderr, "Following center: group '%s' (%d atoms)\n",
                cylcenter, ncengrp);
    }

    snew(mol_charge, ob.nmol);
    snew(mol_mass, ob.nmol);
    for (i = 0; i < ob.nmol; i++)
    {
        int a;
        mol_charge[i] = 0.0;
        mol_mass[i]   = 0.0;
        for (a = ob.mol_start[i]; a < ob.mol_start[i + 1]; a++)
        {
            mol_charge[i] += ob.charge[a];
            mol_mass[i]   += ob.mass[a];
        }
    }

    /* ---------------- read config: regions and outputs ---------------- */
    memset(outs, 0, sizeof(outs));
    memset(regions, 0, sizeof(regions));
    fcfg = fopen(config, "r");
    if (fcfg == NULL)
    {
        gmx_fatal(FARGS, "cannot open config file '%s'", config);
    }
    while (fgets(line, sizeof(line), fcfg) != NULL)
    {
        char *p = line;
        while (*p != '\0' && isspace((unsigned char)*p)) p++;
        if (*p == '#' || *p == '\0' || *p == '\n')
        {
            continue;
        }
        if (strncmp(p, "region", 6) == 0 && isspace((unsigned char)p[6]))
        {
            char name[GCD_NAMELEN];
            char *eq, *expr;
            int   n;
            if (sscanf(p, "region %31s", name) != 1)
            {
                gmx_fatal(FARGS, "bad region line: %s", line);
            }
            eq = strchr(p, '=');
            if (eq == NULL)
            {
                gmx_fatal(FARGS, "region line without '=': %s", line);
            }
            expr = eq + 1;
            while (*expr != '\0' && isspace((unsigned char)*expr)) expr++;
            /* strip trailing whitespace/newline */
            n = strlen(expr);
            while (n > 0 && isspace((unsigned char)expr[n - 1])) expr[--n] = '\0';
            if (nregion >= GCD_MAXREGION)
            {
                gmx_fatal(FARGS, "too many regions (max %d)", GCD_MAXREGION);
            }
            strncpy(regions[nregion].name, name, GCD_NAMELEN - 1);
            regions[nregion].name[GCD_NAMELEN - 1] = '\0';
            {
                char errbuf[256];
                int  r;
                for (r = 0; r < nregion; r++)
                {
                    rnames[r] = regions[r].name;
                    rregs[r]  = regions[r].reg;
                }
                regions[nregion].reg = gcd_region_parse_ex(expr, rnames, rregs,
                                                           nregion,
                                                           errbuf, sizeof(errbuf));
                if (regions[nregion].reg == NULL)
                {
                    gmx_fatal(FARGS, "region '%s': %s", name, errbuf);
                }
            }
            nregion++;
        }
        else if (strncmp(p, "out", 3) == 0 && isspace((unsigned char)p[3]))
        {
            char name[GCD_NAMELEN], obs[GCD_NAMELEN];
            char reg[GCD_NAMELEN], red[GCD_NAMELEN];
            char *tok, *save = NULL;
            int   nd = 0;
            if (nout >= GCD_MAXOUT)
            {
                gmx_fatal(FARGS, "too many outputs (max %d)", GCD_MAXOUT);
            }
            tok = strtok_r(p, " \t\r\n", &save);   /* "out" */
            tok = strtok_r(NULL, " \t\r\n", &save);
            if (tok == NULL) gmx_fatal(FARGS, "bad out line: %s", line);
            strncpy(name, tok, GCD_NAMELEN - 1); name[GCD_NAMELEN - 1] = '\0';
            tok = strtok_r(NULL, " \t\r\n", &save);
            if (tok == NULL) gmx_fatal(FARGS, "out '%s' missing observable", name);
            strncpy(obs, tok, GCD_NAMELEN - 1); obs[GCD_NAMELEN - 1] = '\0';
            tok = strtok_r(NULL, " \t\r\n", &save);
            if (tok == NULL) gmx_fatal(FARGS, "out '%s' missing region", name);
            strncpy(reg, tok, GCD_NAMELEN - 1); reg[GCD_NAMELEN - 1] = '\0';
            tok = strtok_r(NULL, " \t\r\n", &save);
            if (tok == NULL) gmx_fatal(FARGS, "out '%s' missing reduce", name);
            strncpy(red, tok, GCD_NAMELEN - 1); red[GCD_NAMELEN - 1] = '\0';

            strncpy(outs[nout].name, name, GCD_NAMELEN - 1);
            outs[nout].name[GCD_NAMELEN - 1] = '\0';
            if (parse_obs(obs, &outs[nout].obs) != 0)
            {
                gmx_fatal(FARGS, "unknown observable '%s'", obs);
            }
            outs[nout].ncomp = obs_ncomp(outs[nout].obs);
            strncpy(outs[nout].region, reg, GCD_NAMELEN - 1);
            outs[nout].region[GCD_NAMELEN - 1] = '\0';
            if (parse_reduce(red, &outs[nout].reduce) != 0)
            {
                gmx_fatal(FARGS, "unknown reduce '%s'", red);
            }
            while ((tok = strtok_r(NULL, " \t\r\n", &save)) != NULL)
            {
                if (strncmp(tok, "shell=", 6) == 0)
                {
                    double lo, hi;
                    char   lab[GCD_NAMELEN];
                    int    s = outs[nout].nshell;
                    if (s >= GCD_MAXSHELL)
                    {
                        gmx_fatal(FARGS, "too many shells in out '%s'", name);
                    }
                    if (parse_shellspec(tok + 6, &lo, &hi, lab) != 0)
                    {
                        gmx_fatal(FARGS, "bad shell spec '%s' in out '%s'", tok, name);
                    }
                    outs[nout].shell_lo[s] = lo;
                    outs[nout].shell_hi[s] = hi;
                    if (lab[0] != '\0')
                    {
                        strncpy(outs[nout].shell_label[s], lab, GCD_NAMELEN - 1);
                    }
                    else
                    {
                        snprintf(outs[nout].shell_label[s], GCD_NAMELEN, "s%d", s);
                    }
                    outs[nout].shell_label[s][GCD_NAMELEN - 1] = '\0';
                    outs[nout].nshell++;
                }
                else if (nd < GCD_MAXDIM)
                {
                    if (parse_dimspec(tok, &outs[nout].axis[nd]) != 0)
                    {
                        gmx_fatal(FARGS, "bad dim spec '%s' in out '%s'", tok, name);
                    }
                    nd++;
                }
                else
                {
                    gmx_fatal(FARGS, "unexpected token '%s' in out '%s'", tok, name);
                }
            }
            outs[nout].ndim = nd;
            nout++;
        }
        else if (strncmp(p, "cutoff", 6) == 0 && isspace((unsigned char)p[6]))
        {
            char   sa[GCD_NAMELEN], sb[GCD_NAMELEN];
            double v;
            if (ncut >= 64)
            {
                gmx_fatal(FARGS, "too many cutoff lines (max 64)");
            }
            if (sscanf(p, "cutoff %31s %31s %lf", sa, sb, &v) != 3)
            {
                gmx_fatal(FARGS, "bad cutoff line: %s", line);
            }
            strncpy(cuts[ncut].a, sa, GCD_NAMELEN - 1);
            cuts[ncut].a[GCD_NAMELEN - 1] = '\0';
            strncpy(cuts[ncut].b, sb, GCD_NAMELEN - 1);
            cuts[ncut].b[GCD_NAMELEN - 1] = '\0';
            cuts[ncut].v = v;
            ncut++;
        }
        /* unknown lines are ignored */
    }
    fclose(fcfg);

    /* per-species-pair cutoffs (parsed from the config above) */
    if (ncut > 0)
    {
        int ci, k;
        if (!have_sel)
        {
            gmx_fatal(FARGS, "cutoff lines require a selection group (-sel)");
        }
        snew(cutmatrix, ob.nspecies * obsel.nspecies);
        cut_nspb = obsel.nspecies;
        for (ci = 0; ci < ncut; ci++)
        {
            int ia = -1, ib = -1;
            for (k = 0; k < ob.nspecies; k++)
            {
                if (strcmp(ob.species_name[k], cuts[ci].a) == 0) { ia = k; break; }
            }
            for (k = 0; k < obsel.nspecies; k++)
            {
                if (strcmp(obsel.species_name[k], cuts[ci].b) == 0) { ib = k; break; }
            }
            if (ia < 0 || ib < 0)
            {
                gmx_fatal(FARGS, "cutoff species '%s-%s' not found in the groups",
                          cuts[ci].a, cuts[ci].b);
            }
            cutmatrix[ia*cut_nspb + ib] = cuts[ci].v;
            if (sel != NULL && strcmp(ref, sel) == 0)
            {
                cutmatrix[ib*cut_nspb + ia] = cuts[ci].v;
            }
        }
    }

    /* additional selection groups for the species observable */
    {
        int need_species = 0;
        for (i = 0; i < nout; i++)
        {
            if (outs[i].obs == gcdOBS_SPECIES)
            {
                need_species = 1;
            }
        }
        if (need_species)
        {
            char *names = NULL, *cuts = NULL;
            char *tok, *save;
            snew(names, strlen(selgroups) + 1);
            snew(cuts,  strlen(selcutoffs) + 1);
            strcpy(names, selgroups);
            strcpy(cuts,  selcutoffs);
            tok = strtok_r(names, ",", &save);
            while (tok != NULL && nsgroup < GCD_MAXSEL)
            {
                int gidx = -1, gg;
                for (gg = 0; gg < grps->nr; gg++)
                {
                    if (strcmp(gnames[gg], tok) == 0) { gidx = gg; break; }
                }
                if (gidx < 0)
                {
                    gmx_fatal(FARGS, "species group '%s' not found", tok);
                }
                {
                    int      nsel = grps->index[gidx+1] - grps->index[gidx];
                    atom_id *sa   = &grps->a[grps->index[gidx]];
                    char     errbuf[256];
                    strncpy(sgroup_names[nsgroup], tok, GCD_NAMELEN - 1);
                    sgroup_names[nsgroup][GCD_NAMELEN - 1] = '\0';
                    if (gcd_objects_build(&sgroups[nsgroup], &top, nsel, sa,
                                          (gcd_molmode_t)molmode, atoms,
                                          (gcd_partial_t)partial,
                                          errbuf, sizeof(errbuf)) != 0)
                    {
                        gmx_fatal(FARGS, "species group build failed: %s", errbuf);
                    }
                }
                nsgroup++;
                tok = strtok_r(NULL, ",", &save);
            }
            {
                char *csave;
                tok = strtok_r(cuts, ",", &csave);
                for (i = 0; i < nsgroup; i++)
                {
                    sgroup_cut[i] = (tok != NULL) ? atof(tok) : rmax;
                    tok = strtok_r(NULL, ",", &csave);
                }
            }
            sfree(names);
            sfree(cuts);
            fprintf(stderr, "Species: %d selection groups\n", nsgroup);
        }
    }

    if (nout == 0)
    {
        gmx_fatal(FARGS, "no 'out' declarations in %s", config);
    }

    /* currents need velocities in the trajectory */
    for (i = 0; i < nout; i++)
    {
        if (outs[i].obs == gcdOBS_CURRENT || outs[i].obs == gcdOBS_VELOCITY)
        {
            flags |= TRX_READ_V;
        }
        if (outs[i].obs == gcdOBS_FORCE)
        {
            flags |= TRX_READ_F;
        }
        if (outs[i].obs == gcdOBS_CN || outs[i].obs == gcdOBS_BOND)
        {
            need_pairs = 1;
            if (outs[i].reduce != gcdRED_AVG &&
                outs[i].reduce != gcdRED_SURVIVAL)
            {
                gmx_fatal(FARGS,
                          "cn/bond support reduce=avg or survival (out '%s')",
                          outs[i].name);
            }
            if (!have_sel)
            {
                gmx_fatal(FARGS, "out '%s' needs a selection group (-sel)",
                          outs[i].name);
            }
            if (outs[i].nshell == 0)
            {
                outs[i].shell_lo[0] = rmin;
                outs[i].shell_hi[0] = rmax;
                snprintf(outs[i].shell_label[0], GCD_NAMELEN, "all");
                outs[i].nshell = 1;
            }
            outs[i].ncomp = outs[i].nshell;
        }
        if (outs[i].reduce == gcdRED_SURVIVAL && outs[i].obs != gcdOBS_BOND)
        {
            gmx_fatal(FARGS, "reduce=survival currently supports bond only (out '%s')",
                      outs[i].name);
        }
        if (outs[i].reduce == gcdRED_MSD && outs[i].obs != gcdOBS_POS)
        {
            gmx_fatal(FARGS, "reduce=msd requires observable 'pos' (out '%s')",
                      outs[i].name);
        }
        if (outs[i].reduce == gcdRED_VACF && outs[i].obs != gcdOBS_VELOCITY)
        {
            gmx_fatal(FARGS, "reduce=vacf requires observable 'velocity' (out '%s')",
                      outs[i].name);
        }
        if (outs[i].reduce == gcdRED_NGP)
        {
            if (outs[i].obs != gcdOBS_POS)
            {
                gmx_fatal(FARGS, "reduce=ngp requires observable 'pos' (out '%s')",
                          outs[i].name);
            }
            outs[i].ncomp = 3;   /* r2, r4, alpha2 */
        }
        if (outs[i].reduce == gcdRED_VANHOVE)
        {
            if (outs[i].obs != gcdOBS_POS)
            {
                gmx_fatal(FARGS, "reduce=vanhove requires observable 'pos' (out '%s')",
                          outs[i].name);
            }
            if (outs[i].ndim < 1 || outs[i].axis[0].name[0] != 'r')
            {
                gmx_fatal(FARGS,
                          "reduce=vanhove needs the radial axis first, e.g. r:100:0:1 (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_ENERGY)
        {
            need_pairs = 1;
            if (!have_sel)
            {
                gmx_fatal(FARGS, "energy needs a selection group (-sel)");
            }
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "energy supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            outs[i].ncomp = 2;
        }
        if (outs[i].obs == gcdOBS_CLUSTER)
        {
            if (have_sel)
            {
                need_pairs = 1;
            }
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "cluster supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_SK)
        {
            need_pairs = 1;
            if (!have_sel)
            {
                gmx_fatal(FARGS, "sk needs a selection group (-sel)");
            }
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "sk supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_RDF2D)
        {
            need_pairs = 1;
            if (!have_sel)
            {
                gmx_fatal(FARGS, "rdf2d needs a selection group (-sel)");
            }
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "rdf2d supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            if (outs[i].ndim < 2 || outs[i].axis[0].name[0] != 'r' ||
                outs[i].axis[1].name[0] != 'h')
            {
                gmx_fatal(FARGS,
                          "rdf2d needs dims 'r' and 'h' first, e.g. r:100:0:1.5 h:100:0:1.5 (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_FREEVOL)
        {
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "freevol supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_TBOND)
        {
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "tbond supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_SPECIES)
        {
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "species supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            if (selgroups == NULL || selcutoffs == NULL)
            {
                gmx_fatal(FARGS, "species needs -selgroups and -cutoff (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_WALLLJ)
        {
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "walllj supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            if (wall_file == NULL)
            {
                gmx_fatal(FARGS, "walllj needs -wall <file.gro>");
            }
        }
        if (outs[i].obs == gcdOBS_RDF)
        {
            need_pairs = 1;
            if (!have_sel)
            {
                gmx_fatal(FARGS, "rdf needs a selection group (-sel)");
            }
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "rdf supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            if (outs[i].ndim < 1 || outs[i].axis[0].name[0] != 'r')
            {
                gmx_fatal(FARGS,
                          "rdf needs the radial axis first, e.g. r:100:0:1.5 (out '%s')",
                          outs[i].name);
            }
        }
        if (outs[i].obs == gcdOBS_ORIENT)
        {
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "orient supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            if (outs[i].ndim < 1 || outs[i].axis[0].name[0] != 'a')
            {
                gmx_fatal(FARGS,
                          "orient needs the angle axis first, e.g. ang:36:0:180 (out '%s')",
                          outs[i].name);
            }
            if (pA1 < 0 || pA2 < 0 || pA3 < 0)
            {
                gmx_fatal(FARGS, "orient needs -pA1 -pA2 -pA3");
            }
        }
        if (outs[i].obs == gcdOBS_LOCALANG)
        {
            need_pairs = 1;
            if (!have_sel)
            {
                gmx_fatal(FARGS, "localang needs a selection group (-sel)");
            }
            if (outs[i].reduce != gcdRED_AVG)
            {
                gmx_fatal(FARGS, "localang supports reduce=avg only (out '%s')",
                          outs[i].name);
            }
            if (outs[i].ndim < 1 || outs[i].axis[0].name[0] != 'a')
            {
                gmx_fatal(FARGS,
                          "localang needs the angle axis first, e.g. ang:36:0:180 (out '%s')",
                          outs[i].name);
            }
            if (pA1 < 0 || pA2 < 0 || pA3 < 0)
            {
                gmx_fatal(FARGS, "localang needs -pA1 -pA2 -pA3");
            }
        }
    }
    if (need_pairs)
    {
        snew(paircounts, ob.nmol);
    }

    /* fixed wall atoms for the walllj observable */
    {
        int need_wall = 0;
        for (i = 0; i < nout; i++)
        {
            if (outs[i].obs == gcdOBS_WALLLJ)
            {
                need_wall = 1;
            }
        }
        if (need_wall)
        {
            if (gcd_read_wall(wall_file, &g_nwall, &g_wallx) != 0)
            {
                gmx_fatal(FARGS, "cannot read wall file '%s'", wall_file);
            }
            fprintf(stderr, "Wall: %d atoms from %s\n", g_nwall, wall_file);
        }
    }

    /* ---------------- init grids (time axis grows dynamically) -------- */
    for (i = 0; i < nout; i++)
    {
        int keep_time = (outs[i].reduce == gcdRED_NONE ||
                         outs[i].reduce == gcdRED_ACF);
        if (gcd_grid_init(&outs[i].grid, outs[i].ndim, outs[i].axis,
                          keep_time, 1, outs[i].ncomp) != 0)
        {
            gmx_fatal(FARGS, "grid init failed for out '%s'", outs[i].name);
        }
        if (outs[i].obs == gcdOBS_CN || outs[i].obs == gcdOBS_BOND)
        {
            snew(outs[i].den, outs[i].grid.ncell);
        }
        else if (outs[i].obs == gcdOBS_RDF)
        {
            long sp = 1;
            int  d;
            for (d = 1; d < outs[i].ndim; d++)
            {
                sp *= outs[i].axis[d].nbin;
            }
            snew(outs[i].den, sp);
        }
        else if (outs[i].obs == gcdOBS_ORIENT)
        {
            long sp = 1;
            int  d;
            for (d = 1; d < outs[i].ndim; d++)
            {
                sp *= outs[i].axis[d].nbin;
            }
            snew(outs[i].den, sp);
        }
        else if (outs[i].obs == gcdOBS_LOCALANG)
        {
            long sp = 1;
            int  d;
            for (d = 1; d < outs[i].ndim; d++)
            {
                sp *= outs[i].axis[d].nbin;
            }
            snew(outs[i].den, sp);
        }
        else if (outs[i].obs == gcdOBS_ENERGY)
        {
            snew(outs[i].den, outs[i].grid.ncell);
        }
        else if (outs[i].obs == gcdOBS_CLUSTER)
        {
            int N = ob.nmol + ((sel != NULL && strcmp(ref, sel) != 0) ? obsel.nmol : 0);
            outs[i].clmax = N;
            snew(outs[i].clhist, N + 1);
        }
        else if (outs[i].obs == gcdOBS_SK)
        {
            /* The mode grid is allocated lazily from the first frame's box
             * (the trajectory box may differ from the tpr box). */
            outs[i].knx = 0;
            outs[i].kny = 0;
            outs[i].skacc = NULL;
            outs[i].sk_L1 = 0.0;
            outs[i].sk_L2 = 0.0;
        }
        else if (outs[i].obs == gcdOBS_RDF2D)
        {
            long sp = 1;
            int  d;
            for (d = 2; d < outs[i].ndim; d++)
            {
                sp *= outs[i].axis[d].nbin;
            }
            snew(outs[i].den, sp);
        }
        else if (outs[i].obs == gcdOBS_FREEVOL)
        {
            snew(outs[i].den, outs[i].grid.ncell);
        }
        else if (outs[i].obs == gcdOBS_WALLLJ)
        {
            snew(outs[i].den, outs[i].grid.ncell);
        }
        else if (outs[i].obs == gcdOBS_TBOND)
        {
            outs[i].tblnb = tbl_nb;
            outs[i].tbllo = tbl_lo;
            outs[i].tblhi = tbl_hi;
            snew(outs[i].tblhist, tbl_nb);
        }
        else if (outs[i].obs == gcdOBS_SPECIES)
        {
            snew(outs[i].sp_names, 256);
            snew(outs[i].sp_counts, 256);
            outs[i].sp_n = 0;
        }
        else if (outs[i].obs == gcdOBS_TRAJ)
        {
            char tfn[1200];
            snprintf(tfn, sizeof(tfn), "%s.traj.dat", oprefix);
            outs[i].ofp = fopen(tfn, "w");
            if (outs[i].ofp == NULL)
            {
                gmx_fatal(FARGS, "cannot write %s", tfn);
            }
            fprintf(outs[i].ofp, "# step mol x y z\n");
        }
        else if (outs[i].obs == gcdOBS_DISTMAT)
        {
            char tfn[1200];
            snprintf(tfn, sizeof(tfn), "%s.distmat.dat", oprefix);
            outs[i].ofp = fopen(tfn, "w");
            if (outs[i].ofp == NULL)
            {
                gmx_fatal(FARGS, "cannot write %s", tfn);
            }
            fprintf(outs[i].ofp, "# step i j distance(nm)\n");
        }
    }

    /* ---------------- main loop ---------------- */
    if (!read_first_frame(oenv, &status, trx_file, &fr, flags))
    {
        gmx_fatal(FARGS, "cannot read first frame of %s", trx_file);
    }
    do
    {
        int m;

        if (iframe < b)
        {
            iframe++;
            continue;
        }
        if (e >= 0 && iframe >= e)
        {
            break;
        }

        gcd_set_pbc(&pbc, ePBC, fr.box);
        {
            int kk;
            for (kk = 0; kk < 3; kk++)
            {
                cen_use[kk] = center[kk];
            }
            if (ncengrp > 0)
            {
                gcd_group_center(fr.x, cengrp_atoms, ncengrp, cengrp_w, &pbc,
                                 cen_use);
            }
        }
        gcd_objects_frame(&ob, &fr, fr.box, (gcd_center_t)com);
        if (need_pairs)
        {
            gcd_objects_frame(&obsel, &fr, fr.box, (gcd_center_t)com);
        }

        for (i = 0; i < nout; i++)
        {
            gcd_outdef_t *o = &outs[i];
            gcd_regnode_t *reg = NULL;
            int            r;
            for (r = 0; r < nregion; r++)
            {
                if (strcmp(regions[r].name, o->region) == 0)
                {
                    reg = regions[r].reg;
                    break;
                }
            }
            if (reg == NULL && strcmp(o->region, "all") != 0 &&
                strcmp(o->region, "none") != 0)
            {
                gmx_fatal(FARGS, "out '%s' refers to unknown region '%s'",
                          o->name, o->region);
            }

            if (o->obs == gcdOBS_CN || o->obs == gcdOBS_BOND)
            {
                int  s;
                int  samegrp = (sel != NULL && strcmp(ref, sel) == 0);
                long need = (long)o->nshell*ob.nmol;
                if (need > shellcount_alloc)
                {
                    if (shellcount != NULL)
                    {
                        sfree(shellcount);
                    }
                    snew(shellcount, need);
                    shellcount_alloc = (int)need;
                }
                if (pD >= 0 && pH >= 0 && pA >= 0 && bondangle > 0.0)
                {
                    /* geometric association with a D-H...A angle criterion:
                     * the H...A distance must fall in the shell and the angle
                     * D-H...A must be at least -bondangle degrees. */
                    int    m2, s2, jj, kk;
                    double cmin = cos(bondangle*M_PI/180.0);
                    for (m2 = 0; m2 < ob.nmol; m2++)
                    {
                        int aD = ob.mol_start[m2] + pD;
                        int aH = ob.mol_start[m2] + pH;
                        for (s2 = 0; s2 < o->nshell; s2++)
                        {
                            double lo = o->shell_lo[s2], hi = o->shell_hi[s2];
                            int    cnt = 0;
                            if (aH < ob.mol_start[m2+1])
                            {
                                for (jj = 0; jj < obsel.nmol; jj++)
                                {
                                    int    aA = obsel.mol_start[jj] + pA;
                                    double u[3], w[3], nu = 0.0, nw = 0.0, dot = 0.0;
                                    double r2 = 0.0, r, c;
                                    if (aA >= obsel.mol_start[jj+1]) continue;
                                    if (samegrp && jj == m2) continue;
                                    {
                                        rvec dhA;
                                        pbc_dx(&pbc, ob.x[aH], obsel.x[aA], dhA);
                                        for (kk = 0; kk < 3; kk++)
                                        {
                                            r2 += dhA[kk]*dhA[kk];
                                        }
                                        r = sqrt(r2);
                                        if (r < lo || r >= hi) continue;
                                        for (kk = 0; kk < 3; kk++)
                                        {
                                            u[kk] = ob.x[aD][kk] - ob.x[aH][kk];
                                            w[kk] = -dhA[kk];
                                        }
                                    }
                                    for (kk = 0; kk < 3; kk++)
                                    {
                                        dot += u[kk]*w[kk];
                                        nu  += u[kk]*u[kk];
                                        nw  += w[kk]*w[kk];
                                    }
                                    if (nu > 0.0 && nw > 0.0)
                                    {
                                        c = dot/sqrt(nu*nw);
                                        if (c >  1.0) c =  1.0;
                                        if (c < -1.0) c = -1.0;
                                        if (c >= cmin) cnt++;
                                    }
                                }
                            }
                            shellcount[(long)s2*ob.nmol + m2] = cnt;
                        }
                    }
                }
                else
                {
                    for (s = 0; s < o->nshell; s++)
                    {
                        if (cutmatrix != NULL)
                        {
                            gcd_pair_counts_cut(&ob, &obsel, &pbc,
                                                o->shell_lo[s], o->shell_hi[s],
                                                cutmatrix, cut_nspb,
                                                samegrp, paircounts);
                        }
                        else
                        {
                            gcd_pair_counts(&ob, &obsel, &pbc,
                                            o->shell_lo[s], o->shell_hi[s],
                                            samegrp, paircounts);
                        }
                        memcpy(&shellcount[(long)s*ob.nmol], paircounts,
                               ob.nmol*sizeof(int));
                    }
                }
            }

            if (o->reduce == gcdRED_SURVIVAL)
            {
                int s;
                if (acc_index + 1 > o->s_alloc)
                {
                    int na = (o->s_alloc > 0) ? o->s_alloc : 64;
                    while (na < acc_index + 1)
                    {
                        na *= 2;
                    }
                    /* time-major layout: growing only appends, so realloc
                     * preserves the frames stored so far */
                    srenew(o->sstate, (long)na*o->nshell*ob.nmol);
                    srenew(o->sbin,   (long)na*ob.nmol);
                    o->s_alloc = na;
                }
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    double coord[GCD_MAXDIM];
                    long   cell = -1;
                    int    d, k;
                    for (k = 0; k < 3; k++)
                    {
                        xc[k] = ob.cen[m][k];
                    }
                    if (wrap)
                    {
                        wrap_into_box(xc, fr.box);
                    }
                    if (gcd_region_inside(reg, xc))
                    {
                        if (o->ndim > 0)
                        {
                            double c3[3];
                            gcd_coord_transform((gcd_coord_t)coords, xc,
                                                cen_use, axis, c3);
                            for (d = 0; d < o->ndim; d++)
                            {
                                int comp = gcd_axis_component((gcd_coord_t)coords,
                                                              o->axis[d].name);
                                coord[d] = c3[comp];
                            }
                            cell = gcd_grid_cell(&o->grid, coord);
                        }
                        else
                        {
                            cell = 0;
                        }
                    }
                    o->sbin[acc_index*ob.nmol + m] = (int)cell;
                    for (s = 0; s < o->nshell; s++)
                    {
                        o->sstate[(acc_index*o->nshell + s)*ob.nmol + m] =
                            (shellcount[(long)s*ob.nmol + m] > 0) ? 1 : 0;
                    }
                }
                continue;
            }

            if (o->reduce == gcdRED_MSD || o->reduce == gcdRED_NGP ||
                o->reduce == gcdRED_VANHOVE)
            {
                if (acc_index + 1 > o->s_alloc)
                {
                    int na = (o->s_alloc > 0) ? o->s_alloc : 64;
                    while (na < acc_index + 1)
                    {
                        na *= 2;
                    }
                    srenew(o->mtraj, (long)na*ob.nmol*3);
                    srenew(o->mbin,  (long)na*ob.nmol);
                    o->s_alloc = na;
                }
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    double coord[GCD_MAXDIM];
                    long   cell = -1;
                    int    d, k;
                    for (k = 0; k < 3; k++)
                    {
                        xc[k] = ob.cen[m][k];
                    }
                    if (wrap)
                    {
                        wrap_into_box(xc, fr.box);
                    }
                    if (gcd_region_inside(reg, xc))
                    {
                        if (o->ndim > 0)
                        {
                            double c3[3];
                            gcd_coord_transform((gcd_coord_t)coords, xc,
                                                cen_use, axis, c3);
                            for (d = 0; d < o->ndim; d++)
                            {
                                int comp = gcd_axis_component((gcd_coord_t)coords,
                                                              o->axis[d].name);
                                coord[d] = c3[comp];
                            }
                            cell = gcd_grid_cell(&o->grid, coord);
                        }
                        else
                        {
                            cell = 0;
                        }
                    }
                    o->mbin[acc_index*ob.nmol + m] = (int)cell;
                    {
                        /* Unwrap across frames: minimum image of
                         * (xcur - xprev) using the full (possibly triclinic)
                         * box.  Non-periodic axes are scaled x1000 in pbc,
                         * so they are never wrapped. */
                        rvec xcur, xprev, dx;
                        for (k = 0; k < 3; k++)
                        {
                            xcur[k]  = ob.cen[m][k];
                            xprev[k] = (acc_index > 0)
                                ? o->mtraj[((long)(acc_index - 1)*ob.nmol + m)*3 + k]
                                : xcur[k];
                        }
                        if (acc_index > 0)
                        {
                            pbc_dx(&pbc, xcur, xprev, dx);
                            for (k = 0; k < 3; k++)
                            {
                                xcur[k] = xprev[k] + dx[k];
                            }
                        }
                        for (k = 0; k < 3; k++)
                        {
                            o->mtraj[((long)acc_index*ob.nmol + m)*3 + k] = xcur[k];
                        }
                    }
                }
                continue;
            }

            if (o->reduce == gcdRED_VACF)
            {
                if (acc_index + 1 > o->s_alloc)
                {
                    int na = (o->s_alloc > 0) ? o->s_alloc : 64;
                    while (na < acc_index + 1)
                    {
                        na *= 2;
                    }
                    srenew(o->mtraj, (long)na*ob.nmol*3);
                    srenew(o->mbin,  (long)na*ob.nmol);
                    o->s_alloc = na;
                }
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    double coord[GCD_MAXDIM];
                    double vc[3] = {0.0, 0.0, 0.0}, wsum = 0.0;
                    long   cell = -1;
                    int    d, k, aa;
                    for (k = 0; k < 3; k++)
                    {
                        xc[k] = ob.cen[m][k];
                    }
                    if (wrap)
                    {
                        wrap_into_box(xc, fr.box);
                    }
                    if (gcd_region_inside(reg, xc))
                    {
                        if (o->ndim > 0)
                        {
                            double c3[3];
                            gcd_coord_transform((gcd_coord_t)coords, xc,
                                                cen_use, axis, c3);
                            for (d = 0; d < o->ndim; d++)
                            {
                                int comp = gcd_axis_component((gcd_coord_t)coords,
                                                              o->axis[d].name);
                                coord[d] = c3[comp];
                            }
                            cell = gcd_grid_cell(&o->grid, coord);
                        }
                        else
                        {
                            cell = 0;
                        }
                    }
                    o->mbin[acc_index*ob.nmol + m] = (int)cell;
                    for (aa = ob.mol_start[m]; aa < ob.mol_start[m+1]; aa++)
                    {
                        int    g = ob.atom[aa];
                        double w = (com == 1) ? ob.charge[aa]
                                 : (com == 2) ? ob.mass[aa] : 1.0;
                        for (k = 0; k < 3; k++)
                        {
                            vc[k] += w*fr.v[g][k];
                        }
                        wsum += w;
                    }
                    if (wsum != 0.0)
                    {
                        for (k = 0; k < 3; k++)
                        {
                            vc[k] /= wsum;
                        }
                    }
                    for (k = 0; k < 3; k++)
                    {
                        o->mtraj[((long)acc_index*ob.nmol + m)*3 + k] = vc[k];
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_RDF)
            {
                long   sp_n = 1;
                int    d, j, k;
                double rlo = o->axis[0].low;
                double rhi = o->axis[0].up;
                int    nr  = o->axis[0].nbin;
                double dr  = (rhi - rlo)/nr;
                for (d = 1; d < o->ndim; d++)
                {
                    sp_n *= o->axis[d].nbin;
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(d, j, k)
#endif
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    long   spcell = 0;
                    int    ok = 1;
                    for (k = 0; k < 3; k++)
                    {
                        xc[k] = ob.cen[m][k];
                    }
                    if (wrap)
                    {
                        wrap_into_box(xc, fr.box);
                    }
                    if (!gcd_region_inside(reg, xc))
                    {
                        continue;
                    }
                    if (o->ndim > 1)
                    {
                        double c3[3];
                        gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                        for (d = 1; d < o->ndim; d++)
                        {
                            int comp = gcd_axis_component((gcd_coord_t)coords,
                                                          o->axis[d].name);
                            double w = (o->axis[d].up - o->axis[d].low)
                                       / o->axis[d].nbin;
                            int idx = (int)((c3[comp] - o->axis[d].low)/w);
                            if (idx < 0 || idx >= o->axis[d].nbin)
                            {
                                ok = 0;
                                break;
                            }
                            spcell = spcell*o->axis[d].nbin + idx;
                        }
                        if (!ok)
                        {
                            continue;
                        }
                    }
#ifdef _OPENMP
#pragma omp atomic
#endif
                    o->den[spcell] += 1.0;
                    for (j = 0; j < obsel.nmol; j++)
                    {
                        double dd;
                        rvec   ddx;
                        if (sel != NULL && strcmp(ref, sel) == 0 && j == m)
                        {
                            continue;   /* exclude the self pair */
                        }
                        pbc_dx(&pbc, ob.cen[m], obsel.cen[j], ddx);
                        dd = sqrt(ddx[0]*ddx[0] + ddx[1]*ddx[1] + ddx[2]*ddx[2]);
                        if (dd >= rlo && dd < rhi)
                        {
                            int rb = (int)((dd - rlo)/dr);
                            if (rb >= 0 && rb < nr)
                            {
                                gcd_grid_accum_atomic(&o->grid,
                                                      (long)rb*sp_n + spcell,
                                               acc_index, 0, 1.0);
                            }
                        }
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_ORIENT)
            {
                long   sp_n = 1;
                int    d, k;
                int    na  = o->axis[0].nbin;
                double alo = o->axis[0].low;
                double ahi = o->axis[0].up;
                double da  = (ahi - alo)/na;
                double ref[3] = { orient_vec[0], orient_vec[1], orient_vec[2] };
                double rn = sqrt(ref[0]*ref[0] + ref[1]*ref[1] + ref[2]*ref[2]);
                for (d = 1; d < o->ndim; d++)
                {
                    sp_n *= o->axis[d].nbin;
                }
                if (rn > 0.0)
                {
                    ref[0] /= rn; ref[1] /= rn; ref[2] /= rn;
                }
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    long   spcell = 0;
                    int    ok = 1;
                    double v[3], vn, ang;
                    int    a1 = ob.mol_start[m] + pA1;
                    int    a2 = ob.mol_start[m] + pA2;
                    int    a3 = ob.mol_start[m] + pA3;
                    if (a3 >= ob.mol_start[m + 1])
                    {
                        continue;   /* molecule has too few atoms */
                    }
                    for (k = 0; k < 3; k++)
                    {
                        xc[k] = ob.cen[m][k];
                    }
                    if (wrap)
                    {
                        wrap_into_box(xc, fr.box);
                    }
                    if (!gcd_region_inside(reg, xc))
                    {
                        continue;
                    }
                    if (o->ndim > 1)
                    {
                        double c3[3];
                        gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                        for (d = 1; d < o->ndim; d++)
                        {
                            int comp = gcd_axis_component((gcd_coord_t)coords,
                                                          o->axis[d].name);
                            double w = (o->axis[d].up - o->axis[d].low)
                                       / o->axis[d].nbin;
                            int idx = (int)((c3[comp] - o->axis[d].low)/w);
                            if (idx < 0 || idx >= o->axis[d].nbin)
                            {
                                ok = 0;
                                break;
                            }
                            spcell = spcell*o->axis[d].nbin + idx;
                        }
                        if (!ok)
                        {
                            continue;
                        }
                    }
                    o->den[spcell] += 1.0;
                    if (orient_mode == 0)
                    {
                        for (k = 0; k < 3; k++)
                        {
                            v[k] = (ob.x[a2][k] - ob.x[a1][k])
                                 + (ob.x[a3][k] - ob.x[a1][k]);
                        }
                    }
                    else
                    {
                        double u[3], w[3];
                        for (k = 0; k < 3; k++)
                        {
                            u[k] = ob.x[a2][k] - ob.x[a1][k];
                            w[k] = ob.x[a3][k] - ob.x[a1][k];
                        }
                        v[0] = u[1]*w[2] - u[2]*w[1];
                        v[1] = u[2]*w[0] - u[0]*w[2];
                        v[2] = u[0]*w[1] - u[1]*w[0];
                    }
                    vn = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                    if (vn < 1e-12)
                    {
                        continue;
                    }
                    {
                        double c = (v[0]*ref[0] + v[1]*ref[1] + v[2]*ref[2])/vn;
                        int    ab;
                        if (c >  1.0) c =  1.0;
                        if (c < -1.0) c = -1.0;
                        ang = acos(c)*180.0/M_PI;
                        ab = (int)((ang - alo)/da);
                        if (ab >= 0 && ab < na)
                        {
                            gcd_grid_accum(&o->grid,
                                           (long)ab*sp_n + spcell,
                                           acc_index, 0, 1.0);
                        }
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_ENERGY)
            {
                int ntype = top.idef.atnr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    double coord[GCD_MAXDIM];
                    double elj = 0.0, ecoul = 0.0;
                    long   cell = 0;
                    int    d, k, j, aa, bb;

                    for (k = 0; k < 3; k++)
                    {
                        xc[k] = ob.cen[m][k];
                    }
                    if (wrap)
                    {
                        wrap_into_box(xc, fr.box);
                    }
                    if (!gcd_region_inside(reg, xc))
                    {
                        continue;
                    }
                    if (o->ndim > 0)
                    {
                        double c3[3];
                        gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                        for (d = 0; d < o->ndim; d++)
                        {
                            int comp = gcd_axis_component((gcd_coord_t)coords,
                                                          o->axis[d].name);
                            coord[d] = c3[comp];
                        }
                        cell = gcd_grid_cell(&o->grid, coord);
                        if (cell < 0)
                        {
                            continue;
                        }
                    }

                    for (j = 0; j < obsel.nmol; j++)
                    {
                        double rc;
                        rvec   dcen;
                        pbc_dx(&pbc, ob.cen[m], obsel.cen[j], dcen);
                        rc = sqrt(dcen[0]*dcen[0] + dcen[1]*dcen[1] + dcen[2]*dcen[2]);
                        if (rc < rmin || rc >= rmax)
                        {
                            continue;
                        }
                        for (aa = ob.mol_start[m]; aa < ob.mol_start[m+1]; aa++)
                        {
                            int ta = top.atoms.atom[ob.atom[aa]].type;
                            for (bb = obsel.mol_start[j]; bb < obsel.mol_start[j+1]; bb++)
                            {
                                int    tb = top.atoms.atom[obsel.atom[bb]].type;
                                double r2, r6, c6, c12, rr;
                                rvec   dat;
                                pbc_dx(&pbc, ob.x[aa], obsel.x[bb], dat);
                                r2 = dat[0]*dat[0] + dat[1]*dat[1] + dat[2]*dat[2];
                                if (r2 < 1e-12)
                                {
                                    continue;
                                }
                                c6  = top.idef.iparams[ta*ntype + tb].lj.c6;
                                c12 = top.idef.iparams[ta*ntype + tb].lj.c12;
                                r6  = r2*r2*r2;
                                rr  = sqrt(r2);
                                elj   += c12/(r6*r6) - c6/r6;
                                ecoul += 138.935485/epsilon
                                         * ob.charge[aa]*obsel.charge[bb]/rr;
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp atomic
#endif
                    o->den[cell] += 1.0;
                    gcd_grid_accum_atomic(&o->grid, cell, acc_index, 0, elj);
                    gcd_grid_accum_atomic(&o->grid, cell, acc_index, 1, ecoul);
                }
                continue;
            }

        if (o->obs == gcdOBS_CLUSTER)
            {
                int use_sel = (sel != NULL && strcmp(ref, sel) != 0);
                int N = ob.nmol + (use_sel ? obsel.nmol : 0);
                int i2, j2, q;
                double r2cut = rmax*rmax;

                if (N > uf_alloc)
                {
                    if (uf_parent != NULL) sfree(uf_parent);
                    if (uf_size != NULL)   sfree(uf_size);
                    snew(uf_parent, N);
                    snew(uf_size, N);
                    uf_alloc = N;
                }
                for (q = 0; q < N; q++)
                {
                    uf_parent[q] = q;
                    uf_size[q]   = 0;
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(j2)
#endif
                for (i2 = 0; i2 < ob.nmol; i2++)
                {
                    for (j2 = i2 + 1; j2 < ob.nmol; j2++)
                    {
                        if (cen_dist2(&pbc, ob.cen[i2], ob.cen[j2]) < r2cut)
                        {
#ifdef _OPENMP
#pragma omp critical(gcduf)
#endif
                            uf_union(uf_parent, i2, j2);
                        }
                    }
                }
                if (use_sel)
                {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(j2)
#endif
                    for (i2 = 0; i2 < ob.nmol; i2++)
                    {
                        for (j2 = 0; j2 < obsel.nmol; j2++)
                        {
                            if (cen_dist2(&pbc, ob.cen[i2], obsel.cen[j2]) < r2cut)
                            {
#ifdef _OPENMP
#pragma omp critical(gcduf)
#endif
                                uf_union(uf_parent, i2, ob.nmol + j2);
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(j2)
#endif
                    for (i2 = 0; i2 < obsel.nmol; i2++)
                    {
                        for (j2 = i2 + 1; j2 < obsel.nmol; j2++)
                        {
                            if (cen_dist2(&pbc, obsel.cen[i2], obsel.cen[j2]) < r2cut)
                            {
#ifdef _OPENMP
#pragma omp critical(gcduf)
#endif
                                uf_union(uf_parent, ob.nmol + i2, ob.nmol + j2);
                            }
                        }
                    }
                }
                for (q = 0; q < N; q++)
                {
                    uf_size[uf_find(uf_parent, q)]++;
                }
                for (q = 0; q < N; q++)
                {
                    if (uf_size[q] > 0 && o->clhist != NULL &&
                        uf_size[q] <= o->clmax)
                    {
                        o->clhist[uf_size[q]]++;
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_SK)
            {
                int    a1 = (kdim + 1) % 3;
                int    a2 = (kdim + 2) % 3;
                double L1 = fr.box[a1][a1];
                double L2 = fr.box[a2][a2];
                int    nm1, nm2;
                int    n1, n2, mm;
                if (o->skacc == NULL)
                {
                    /* First frame: fix the reference box and the mode range,
                     * so the labels and the accumulated k values agree. */
                    o->sk_L1 = L1;
                    o->sk_L2 = L2;
                    nm1 = (int)floor(kmax*L1/(2.0*M_PI));
                    nm2 = (int)floor(kmax*L2/(2.0*M_PI));
                    if (nm1 < 1) nm1 = 1;
                    if (nm2 < 1) nm2 = 1;
                    o->knx = 2*nm1 + 1;
                    o->kny = 2*nm2 + 1;
                    snew(o->skacc, o->knx*o->kny);
                }
                else
                {
                    nm1 = (o->knx - 1)/2;
                    nm2 = (o->kny - 1)/2;
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(n2, mm)
#endif
                for (n1 = -nm1; n1 <= nm1; n1++)
                {
                    double k1 = 2.0*M_PI*n1/L1;
                    for (n2 = -nm2; n2 <= nm2; n2++)
                    {
                        double k2 = 2.0*M_PI*n2/L2;
                        double rea = 0.0, ima = 0.0, reb = 0.0, imb = 0.0;
                        for (mm = 0; mm < ob.nmol; mm++)
                        {
                            rvec   xc;
                            double ph;
                            int    k;
                            for (k = 0; k < 3; k++) xc[k] = ob.cen[mm][k];
                            if (wrap) wrap_into_box(xc, fr.box);
                            if (!gcd_region_inside(reg, xc)) continue;
                            ph = k1*xc[a1] + k2*xc[a2];
                            rea += cos(ph);
                            ima += sin(ph);
                        }
                        for (mm = 0; mm < obsel.nmol; mm++)
                        {
                            rvec   xc;
                            double ph;
                            int    k;
                            for (k = 0; k < 3; k++) xc[k] = obsel.cen[mm][k];
                            if (wrap) wrap_into_box(xc, fr.box);
                            if (!gcd_region_inside(reg, xc)) continue;
                            ph = k1*xc[a1] + k2*xc[a2];
                            reb += cos(ph);
                            imb += sin(ph);
                        }
                        o->skacc[(n1 + nm1)*o->kny + (n2 + nm2)] += rea*reb + ima*imb;
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_RDF2D)
            {
                int    a1 = (kdim + 1) % 3;
                int    a2 = (kdim + 2) % 3;
                int    nr = o->axis[0].nbin, nh = o->axis[1].nbin;
                double rlo = o->axis[0].low, rhi = o->axis[0].up;
                double hlo = o->axis[1].low, hhi = o->axis[1].up;
                double dr = (rhi - rlo)/nr, dh = (hhi - hlo)/nh;
                long   sp_n = 1;
                int    d, j, k;
                for (d = 2; d < o->ndim; d++)
                {
                    sp_n *= o->axis[d].nbin;
                }
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec xc;
                    long spcell = 0;
                    int  ok = 1;
                    for (k = 0; k < 3; k++) xc[k] = ob.cen[m][k];
                    if (wrap) wrap_into_box(xc, fr.box);
                    if (!gcd_region_inside(reg, xc)) continue;
                    if (o->ndim > 2)
                    {
                        double c3[3];
                        gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                        for (d = 2; d < o->ndim; d++)
                        {
                            int comp = gcd_axis_component((gcd_coord_t)coords, o->axis[d].name);
                            double w = (o->axis[d].up - o->axis[d].low)/o->axis[d].nbin;
                            int idx = (int)((c3[comp] - o->axis[d].low)/w);
                            if (idx < 0 || idx >= o->axis[d].nbin) { ok = 0; break; }
                            spcell = spcell*o->axis[d].nbin + idx;
                        }
                        if (!ok) continue;
                    }
                    o->den[spcell] += 1.0;
                    for (j = 0; j < obsel.nmol; j++)
                    {
                        double dx[3], R, H;
                        pbc_dx(&pbc, ob.cen[m], obsel.cen[j], dx);
                        R = sqrt(dx[a1]*dx[a1] + dx[a2]*dx[a2]);
                        H = fabs(dx[kdim]);
                        if (R < rlo || R >= rhi || H < hlo || H >= hhi) continue;
                        {
                            int rb = (int)((R - rlo)/dr);
                            int hb = (int)((H - hlo)/dh);
                            if (rb >= 0 && rb < nr && hb >= 0 && hb < nh)
                            {
                                gcd_grid_accum(&o->grid,
                                               ((long)rb*nh + hb)*sp_n + spcell,
                                               acc_index, 0, 1.0);
                            }
                        }
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_FREEVOL)
            {
                /* Probe lattice spanning the (possibly triclinic) box:
                 * fractional positions are mapped through the full box
                 * vectors, which reduces to the orthogonal grid for an
                 * orthorhombic box. */
                rvec   b0, b1, b2;
                double Lx, Ly, Lz;
                int    nx, ny, nz;
                int    ix, iy, iz, aa, k;
                double rr  = atom_r + probe_r;
                double rr2 = rr*rr;
                for (k = 0; k < 3; k++)
                {
                    b0[k] = fr.box[0][k];
                    b1[k] = fr.box[1][k];
                    b2[k] = fr.box[2][k];
                }
                Lx = sqrt(b0[0]*b0[0] + b0[1]*b0[1] + b0[2]*b0[2]);
                Ly = sqrt(b1[0]*b1[0] + b1[1]*b1[1] + b1[2]*b1[2]);
                Lz = sqrt(b2[0]*b2[0] + b2[1]*b2[1] + b2[2]*b2[2]);
                nx = (int)(Lx/probe_dx);
                ny = (int)(Ly/probe_dx);
                nz = (int)(Lz/probe_dx);
                if (nx < 1) nx = 1;
                if (ny < 1) ny = 1;
                if (nz < 1) nz = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(iy, iz, aa, k)
#endif
                for (ix = 0; ix < nx; ix++)
                {
                    double fx = (ix + 0.5)/nx;
                    for (iy = 0; iy < ny; iy++)
                    {
                        double fy = (iy + 0.5)/ny;
                        for (iz = 0; iz < nz; iz++)
                        {
                            rvec   p;
                            double fz = (iz + 0.5)/nz;
                            int    isfree = 1;
                            long   cell = 0;
                            double coord[GCD_MAXDIM];
                            int    d;
                            for (k = 0; k < 3; k++)
                            {
                                p[k] = fx*b0[k] + fy*b1[k] + fz*b2[k];
                            }
                            if (!gcd_region_inside(reg, p))
                            {
                                continue;
                            }
                            for (aa = 0; aa < ob.natoms; aa++)
                            {
                                rvec   dp;
                                double d2;
                                pbc_dx(&pbc, p, ob.x[aa], dp);
                                d2 = dp[0]*dp[0] + dp[1]*dp[1] + dp[2]*dp[2];
                                if (d2 < rr2)
                                {
                                    isfree = 0;
                                    break;
                                }
                            }
                            if (o->ndim > 0)
                            {
                                double c3[3];
                                gcd_coord_transform((gcd_coord_t)coords, p, cen_use, axis, c3);
                                for (d = 0; d < o->ndim; d++)
                                {
                                    int comp = gcd_axis_component((gcd_coord_t)coords,
                                                                  o->axis[d].name);
                                    coord[d] = c3[comp];
                                }
                                cell = gcd_grid_cell(&o->grid, coord);
                                if (cell < 0)
                                {
                                    continue;
                                }
                            }
#ifdef _OPENMP
#pragma omp atomic
#endif
                            o->den[cell] += 1.0;
                            if (isfree)
                            {
                                gcd_grid_accum_atomic(&o->grid, cell, acc_index, 0, 1.0);
                            }
                        }
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_TBOND)
            {
                int    nb = o->tblnb;
                double lo = o->tbllo, hi = o->tblhi;
                double db = (hi - lo)/nb;
                int    fts[3] = { F_BONDS, F_CONSTR, F_CONSTRNC };
                int    fi;
                for (fi = 0; fi < 3; fi++)
                {
                    t_ilist *bl = &top.idef.il[fts[fi]];
                    int      bb = 0;
                    while (bb < bl->nr)
                    {
                        int n = bl->iatoms[bb];
                        if (n >= 2)
                        {
                            int    a1 = bl->iatoms[bb + 1];
                            int    a2 = bl->iatoms[bb + 2];
                            double r;
                            rvec   dbt;
                            pbc_dx(&pbc, fr.x[a1], fr.x[a2], dbt);
                            r = sqrt(dbt[0]*dbt[0] + dbt[1]*dbt[1] + dbt[2]*dbt[2]);
                            {
                                int ib = (int)((r - lo)/db);
                                if (ib >= 0 && ib < nb)
                                {
                                    o->tblhist[ib]++;
                                }
                            }
                        }
                        bb += n + 1;
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_SPECIES)
            {
                int k2;
                for (k2 = 0; k2 < nsgroup; k2++)
                {
                    gcd_objects_frame(&sgroups[k2], &fr, fr.box, (gcd_center_t)com);
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(k2)
#endif
                for (m = 0; m < ob.nmol; m++)
                {
                    char label[256];
                    int  pos = 0;
                    rvec xc;
                    int  kk;
                    for (kk = 0; kk < 3; kk++) xc[kk] = ob.cen[m][kk];
                    if (wrap) wrap_into_box(xc, fr.box);
                    if (!gcd_region_inside(reg, xc)) continue;
                    pos += snprintf(label + pos, sizeof(label) - pos, "%s", ref);
                    for (k2 = 0; k2 < nsgroup; k2++)
                    {
                        int    cnt = 0, j2;
                        double c2 = sgroup_cut[k2]*sgroup_cut[k2];
                        for (j2 = 0; j2 < sgroups[k2].nmol; j2++)
                        {
                            double d2;
                            rvec   dsp;
                            pbc_dx(&pbc, ob.cen[m], sgroups[k2].cen[j2], dsp);
                            d2 = dsp[0]*dsp[0] + dsp[1]*dsp[1] + dsp[2]*dsp[2];
                            if (d2 < c2) cnt++;
                        }
                        pos += snprintf(label + pos, sizeof(label) - pos,
                                        "(%s)%d", sgroup_names[k2], cnt);
                    }
                    {
                        int si, found = -1;
#ifdef _OPENMP
#pragma omp critical(gcdsp)
#endif
                        {
                        for (si = 0; si < o->sp_n; si++)
                        {
                            if (strcmp(o->sp_names[si], label) == 0)
                            {
                                found = si;
                                break;
                            }
                        }
                        if (found < 0 && o->sp_n < 256)
                        {
                            strncpy(o->sp_names[o->sp_n], label, 127);
                            o->sp_names[o->sp_n][127] = '\0';
                            found = o->sp_n;
                            o->sp_n++;
                        }
                        if (found >= 0) o->sp_counts[found]++;
                        }
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_TRAJ)
            {
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec xc;
                    int  k;
                    for (k = 0; k < 3; k++) xc[k] = ob.cen[m][k];
                    if (wrap) wrap_into_box(xc, fr.box);
                    if (!gcd_region_inside(reg, xc)) continue;
                    fprintf(o->ofp, "%lld %d %.6g %.6g %.6g\n",
                            (long long)fr.step, m, xc[0], xc[1], xc[2]);
                }
                continue;
            }

            if (o->obs == gcdOBS_DISTMAT)
            {
                int j;
                for (m = 0; m < ob.nmol; m++)
                {
                    for (j = m + 1; j < ob.nmol; j++)
                    {
                        double d2 = cen_dist2(&pbc, ob.cen[m], ob.cen[j]);
                        fprintf(o->ofp, "%lld %d %d %.6g\n",
                                (long long)fr.step, m, j, sqrt(d2));
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_LOCALANG)
            {
                long   sp_n = 1;
                int    d, k, j;
                int    na  = o->axis[0].nbin;
                double alo = o->axis[0].low;
                double ahi = o->axis[0].up;
                double da  = (ahi - alo)/na;
                for (d = 1; d < o->ndim; d++)
                {
                    sp_n *= o->axis[d].nbin;
                }
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    long   spcell = 0;
                    int    ok = 1;
                    double v[3], vn;
                    int    a1 = ob.mol_start[m] + pA1;
                    int    a2 = ob.mol_start[m] + pA2;
                    int    a3 = ob.mol_start[m] + pA3;
                    if (a3 >= ob.mol_start[m + 1]) continue;
                    for (k = 0; k < 3; k++) xc[k] = ob.cen[m][k];
                    if (wrap) wrap_into_box(xc, fr.box);
                    if (!gcd_region_inside(reg, xc)) continue;
                    if (o->ndim > 1)
                    {
                        double c3[3];
                        gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                        for (d = 1; d < o->ndim; d++)
                        {
                            int comp = gcd_axis_component((gcd_coord_t)coords, o->axis[d].name);
                            double w = (o->axis[d].up - o->axis[d].low)/o->axis[d].nbin;
                            int idx = (int)((c3[comp] - o->axis[d].low)/w);
                            if (idx < 0 || idx >= o->axis[d].nbin) { ok = 0; break; }
                            spcell = spcell*o->axis[d].nbin + idx;
                        }
                        if (!ok) continue;
                    }
                    o->den[spcell] += 1.0;
                    if (orient_mode == 0)
                    {
                        for (k = 0; k < 3; k++)
                        {
                            v[k] = (ob.x[a2][k] - ob.x[a1][k])
                                 + (ob.x[a3][k] - ob.x[a1][k]);
                        }
                    }
                    else
                    {
                        double u[3], w[3];
                        for (k = 0; k < 3; k++)
                        {
                            u[k] = ob.x[a2][k] - ob.x[a1][k];
                            w[k] = ob.x[a3][k] - ob.x[a1][k];
                        }
                        v[0] = u[1]*w[2] - u[2]*w[1];
                        v[1] = u[2]*w[0] - u[0]*w[2];
                        v[2] = u[0]*w[1] - u[1]*w[0];
                    }
                    vn = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
                    if (vn < 1e-12) continue;
                    for (j = 0; j < obsel.nmol; j++)
                    {
                        double w[3], r2 = 0.0, rw, c, ang;
                        pbc_dx(&pbc, obsel.cen[j], ob.cen[m], w);
                        r2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2];
                        rw = sqrt(r2);
                        if (rw < rmin || rw >= rmax) continue;
                        c = (v[0]*w[0] + v[1]*w[1] + v[2]*w[2])/(vn*rw);
                        if (c >  1.0) c =  1.0;
                        if (c < -1.0) c = -1.0;
                        ang = acos(c)*180.0/M_PI;
                        {
                            int ab = (int)((ang - alo)/da);
                            if (ab >= 0 && ab < na)
                            {
                                gcd_grid_accum(&o->grid,
                                               (long)ab*sp_n + spcell,
                                               acc_index, 0, 1.0);
                            }
                        }
                    }
                }
                continue;
            }

            if (o->obs == gcdOBS_WALLLJ)
            {
                int ntype = top.idef.atnr;
                for (m = 0; m < ob.nmol; m++)
                {
                    rvec   xc;
                    double coord[GCD_MAXDIM];
                    long   cell = 0;
                    double e = 0.0;
                    int    d, k, aa, w;
                    for (k = 0; k < 3; k++) xc[k] = ob.cen[m][k];
                    if (wrap) wrap_into_box(xc, fr.box);
                    if (!gcd_region_inside(reg, xc)) continue;
                    if (o->ndim > 0)
                    {
                        double c3[3];
                        gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                        for (d = 0; d < o->ndim; d++)
                        {
                            int comp = gcd_axis_component((gcd_coord_t)coords,
                                                          o->axis[d].name);
                            coord[d] = c3[comp];
                        }
                        cell = gcd_grid_cell(&o->grid, coord);
                        if (cell < 0) continue;
                    }
                    for (aa = ob.mol_start[m]; aa < ob.mol_start[m+1]; aa++)
                    {
                        int    ta   = top.atoms.atom[ob.atom[aa]].type;
                        double c6a  = top.idef.iparams[ta*ntype+ta].lj.c6;
                        double c12a = top.idef.iparams[ta*ntype+ta].lj.c12;
                        double sig_a, eps_a, sig, eps;
                        if (c6a <= 0.0 || c12a <= 0.0) continue;
                        sig_a = pow(c12a/c6a, 1.0/6.0);
                        eps_a = c6a*c6a/(4.0*c12a);
                        sig = 0.5*(sig_a + wall_sigma);
                        eps = sqrt(eps_a*wall_eps);
                        for (w = 0; w < g_nwall; w++)
                        {
                            rvec   dw;
                            double r2, inv6;
                            pbc_dx(&pbc, ob.x[aa], g_wallx[w], dw);
                            r2 = dw[0]*dw[0] + dw[1]*dw[1] + dw[2]*dw[2];
                            if (r2 < 1e-12) continue;
                            inv6 = sig*sig/r2;
                            inv6 = inv6*inv6*inv6;
                            e += 4.0*eps*(inv6*inv6 - inv6);
                        }
                    }
                    o->den[cell] += 1.0;
                    gcd_grid_accum(&o->grid, cell, acc_index, 0, e);
                }
                continue;
            }

            for (m = 0; m < ob.nmol; m++)
            {
                rvec   xc;
                double coord[GCD_MAXDIM];
                double val;
                long   cell;
                int    d, k;

                for (k = 0; k < 3; k++)
                {
                    xc[k] = ob.cen[m][k];
                }
                if (wrap)
                {
                    wrap_into_box(xc, fr.box);
                }
                if (!gcd_region_inside(reg, xc))
                {
                    continue;
                }

                if (o->ndim > 0)
                {
                    double c3[3];
                    gcd_coord_transform((gcd_coord_t)coords, xc, cen_use, axis, c3);
                    for (d = 0; d < o->ndim; d++)
                    {
                        int comp = gcd_axis_component((gcd_coord_t)coords,
                                                      o->axis[d].name);
                        if (comp < 0)
                        {
                            gmx_fatal(FARGS, "axis '%s' not valid for coords %d",
                                      o->axis[d].name, coords);
                        }
                        coord[d] = c3[comp];
                    }
                    cell = gcd_grid_cell(&o->grid, coord);
                    if (cell < 0)
                    {
                        continue;
                    }
                }
                else
                {
                    cell = 0;
                }

                if (o->obs == gcdOBS_CN || o->obs == gcdOBS_BOND)
                {
                    int s;
                    o->den[cell] += 1.0;
                    for (s = 0; s < o->nshell; s++)
                    {
                        int c = shellcount[(long)s*ob.nmol + m];
                        val = (o->obs == gcdOBS_CN) ? (double)c
                                                    : (c > 0 ? 1.0 : 0.0);
                        gcd_grid_accum(&o->grid, cell, acc_index, s, val);
                    }
                }
                else if (o->obs == gcdOBS_CURRENT && current_mode == 1)
                {
                    /* molecular current: Q_mol * v_com (mass-weighted) */
                    double vc[3] = {0.0, 0.0, 0.0}, msum = 0.0, qmol = 0.0;
                    int    aa, kk;
                    for (aa = ob.mol_start[m]; aa < ob.mol_start[m+1]; aa++)
                    {
                        int    g  = ob.atom[aa];
                        double ma = ob.mass[aa];
                        for (kk = 0; kk < 3; kk++)
                        {
                            vc[kk] += ma*fr.v[g][kk];
                        }
                        msum += ma;
                        qmol += ob.charge[aa];
                    }
                    if (msum != 0.0)
                    {
                        for (kk = 0; kk < 3; kk++)
                        {
                            vc[kk] /= msum;
                        }
                    }
                    for (kk = 0; kk < 3; kk++)
                    {
                        gcd_grid_accum(&o->grid, cell, acc_index, kk, qmol*vc[kk]);
                    }
                }
                else if (o->obs == gcdOBS_DIPOLE || o->obs == gcdOBS_CURRENT ||
                         o->obs == gcdOBS_VELOCITY || o->obs == gcdOBS_FORCE)
                {
                    double vec[3] = {0.0, 0.0, 0.0};
                    double wsum = 0.0;
                    int    aa, kk;
                    for (aa = ob.mol_start[m]; aa < ob.mol_start[m+1]; aa++)
                    {
                        int    g = ob.atom[aa];
                        double w;
                        if (o->obs == gcdOBS_VELOCITY || o->obs == gcdOBS_FORCE)
                        {
                            w = (com == 1) ? ob.charge[aa]
                              : (com == 2) ? ob.mass[aa] : 1.0;
                        }
                        else
                        {
                            w = ob.charge[aa];
                        }
                        for (kk = 0; kk < 3; kk++)
                        {
                            if (o->obs == gcdOBS_DIPOLE)
                            {
                                double ref = 0.0;
                                if (dipole_ref == 0)
                                {
                                    ref = ob.cen[m][kk];
                                }
                                else if (dipole_ref == 2)
                                {
                                    ref = dipole_origin[kk];
                                }
                                vec[kk] += w*(ob.x[aa][kk] - ref);
                            }
                            else if (o->obs == gcdOBS_FORCE)
                            {
                                vec[kk] += w*fr.f[g][kk];
                            }
                            else
                            {
                                vec[kk] += w*fr.v[g][kk];
                            }
                        }
                        wsum += w;
                    }
                    if ((o->obs == gcdOBS_VELOCITY || o->obs == gcdOBS_FORCE) &&
                        wsum != 0.0)
                    {
                        for (kk = 0; kk < 3; kk++)
                        {
                            vec[kk] /= wsum;
                        }
                    }
                    for (kk = 0; kk < 3; kk++)
                    {
                        gcd_grid_accum(&o->grid, cell, acc_index, kk, vec[kk]);
                    }
                }
                else
                {
                    switch (o->obs)
                    {
                        case gcdOBS_CHARGE: val = mol_charge[m]; break;
                        case gcdOBS_MASS:   val = mol_mass[m];   break;
                        default:            val = 1.0;           break;
                    }
                    gcd_grid_accum(&o->grid, cell, acc_index, 0, val);
                }
            }
        }

        acc_index++;
        iframe++;
        if (acc_index > ftimes_alloc)
        {
            int old = ftimes_alloc;
            int na  = (old > 0) ? old : 64;
            while (na < acc_index)
            {
                na *= 2;
            }
            srenew(ftimes, na);
            ftimes_alloc = na;
        }
        ftimes[acc_index - 1] = fr.time;
        for (i = 0; i < nout; i++)
        {
            gcd_grid_nextframe(&outs[i].grid);
        }
    } while (read_next_frame(oenv, status, &fr));
    close_trj(status);

    /* ---------------- write outputs ---------------- */
    for (i = 0; i < nout; i++)
    {
        gcd_outdef_t *o = &outs[i];
        double        scale = 1.0;
        const char   *label = "count";
        const char   *clab[GCD_MAXSHELL] = {NULL};
        char          note[128];

        sprintf(note, "coords=%d cen=%d ref=%s", coords, com, ref);
        snprintf(outfn, sizeof(outfn), "%s.%s.dat", oprefix, o->name);

        if (o->reduce == gcdRED_ACF)
        {
            gcd_grid_t dst;
            double     dt = (o->grid.ntime > 1 && ftimes != NULL)
                            ? ftimes[1] - ftimes[0] : 1.0;
            gcd_acf_from_grid(&o->grid, &dst, dt);
            gcd_set_lagvals(&dst, ftimes, acc_index, dt);
            if (gcd_grid_write(&dst, outfn, "ACF", NULL, 1.0, note) != 0)
            {
                gmx_fatal(FARGS, "cannot write %s", outfn);
            }
            fprintf(stderr, "wrote %s\n", outfn);
            gcd_grid_free(&dst);
            continue;
        }

        if (o->reduce == gcdRED_SURVIVAL)
        {
            gcd_grid_t dst;
            double     dt = (acc_index > 1 && ftimes != NULL)
                            ? ftimes[1] - ftimes[0] : 1.0;
            int        c;
            for (c = 0; c < o->nshell; c++)
            {
                clab[c] = o->shell_label[c];
            }
            gcd_survival_from_state(o, &dst, acc_index, ob.nmol, dt);
            gcd_set_lagvals(&dst, ftimes, acc_index, dt);
            if (gcd_grid_write(&dst, outfn, "survival probability",
                               clab, 1.0, note) != 0)
            {
                gmx_fatal(FARGS, "cannot write %s", outfn);
            }
            fprintf(stderr, "wrote %s\n", outfn);
            gcd_grid_free(&dst);
            continue;
        }

        if (o->reduce == gcdRED_MSD)
        {
            gcd_grid_t dst;
            double     dt = (acc_index > 1 && ftimes != NULL)
                            ? ftimes[1] - ftimes[0] : 1.0;
            gcd_msd_from_traj(o, &dst, acc_index, ob.nmol, dt);
            gcd_set_lagvals(&dst, ftimes, acc_index, dt);
            if (gcd_grid_write(&dst, outfn, "MSD (nm^2)", NULL, 1.0, note) != 0)
            {
                gmx_fatal(FARGS, "cannot write %s", outfn);
            }
            fprintf(stderr, "wrote %s\n", outfn);
            gcd_grid_free(&dst);
            continue;
        }

        if (o->reduce == gcdRED_VACF)
        {
            gcd_grid_t dst;
            double     dt = (acc_index > 1 && ftimes != NULL)
                            ? ftimes[1] - ftimes[0] : 1.0;
            gcd_vacf_from_traj(o, &dst, acc_index, ob.nmol, dt);
            gcd_set_lagvals(&dst, ftimes, acc_index, dt);
            if (gcd_grid_write(&dst, outfn, "VACF (nm^2/ps^2)", NULL, 1.0, note) != 0)
            {
                gmx_fatal(FARGS, "cannot write %s", outfn);
            }
            fprintf(stderr, "wrote %s\n", outfn);
            gcd_grid_free(&dst);
            continue;
        }

        if (o->reduce == gcdRED_NGP)
        {
            gcd_grid_t  dst;
            double      dt = (acc_index > 1 && ftimes != NULL)
                             ? ftimes[1] - ftimes[0] : 1.0;
            const char *clab2[3] = {"r2", "r4", "alpha2"};
            gcd_ngp_from_traj(o, &dst, acc_index, ob.nmol, dt);
            gcd_set_lagvals(&dst, ftimes, acc_index, dt);
            if (gcd_grid_write(&dst, outfn, "non-Gaussian", clab2, 1.0, note) != 0)
            {
                gmx_fatal(FARGS, "cannot write %s", outfn);
            }
            fprintf(stderr, "wrote %s\n", outfn);
            gcd_grid_free(&dst);
            continue;
        }

        if (o->reduce == gcdRED_VANHOVE)
        {
            gcd_grid_t dst;
            double     dt = (acc_index > 1 && ftimes != NULL)
                            ? ftimes[1] - ftimes[0] : 1.0;
            int        L  = (vlag > 0) ? vlag : acc_index/2;
            gcd_vanhove_from_traj(o, &dst, acc_index, ob.nmol, L, dt);
            if (gcd_grid_write(&dst, outfn, "van Hove G_s(r)", NULL, 1.0, note) != 0)
            {
                gmx_fatal(FARGS, "cannot write %s", outfn);
            }
            fprintf(stderr, "wrote %s\n", outfn);
            gcd_grid_free(&dst);
            continue;
        }

        if (o->obs == gcdOBS_CLUSTER)
        {
            char   cfn[1200];
            FILE  *fc;
            int    s;
            double nfr = (o->grid.nsample > 0) ? (double)o->grid.nsample : 1.0;
            snprintf(cfn, sizeof(cfn), "%s.clusters.dat", oprefix);
            fc = fopen(cfn, "w");
            if (fc == NULL)
            {
                gmx_fatal(FARGS, "cannot write %s", cfn);
            }
            fprintf(fc, "# g_gcd_analysis cluster size distribution\n");
            fprintf(fc, "# nframes %ld  N %d  cutoff %.4g\n",
                    o->grid.nsample, o->clmax, (double)rmax);
            fprintf(fc, "# size mean_count\n");
            for (s = 1; s <= o->clmax; s++)
            {
                fprintf(fc, "%d %.10g\n", s, o->clhist[s]/nfr);
            }
            fclose(fc);
            fprintf(stderr, "wrote %s\n", cfn);
            continue;
        }

        if (o->obs == gcdOBS_SK)
        {
            double L1 = o->sk_L1;
            double L2 = o->sk_L2;
            int    nm1 = (o->knx - 1)/2;
            int    nm2 = (o->kny - 1)/2;
            int    n1, n2;
            double nfr = (o->grid.nsample > 0) ? (double)o->grid.nsample : 1.0;
            char   kfn[1200];
            FILE  *fk;

            if (o->skacc == NULL)
            {
                fprintf(stderr, "gcd_analysis: no frames for sk '%s'; skipped\n",
                        o->name);
                continue;
            }

            snprintf(kfn, sizeof(kfn), "%s.sk2d.dat", oprefix);
            fk = fopen(kfn, "w");
            if (fk == NULL)
            {
                gmx_fatal(FARGS, "cannot write %s", kfn);
            }
            fprintf(fk, "# in-plane partial structure factor S(k)\n");
            fprintf(fk, "# kx(1/nm) ky(1/nm) S(k)\n");
            for (n1 = -nm1; n1 <= nm1; n1++)
            {
                double k1 = 2.0*M_PI*n1/L1;
                for (n2 = -nm2; n2 <= nm2; n2++)
                {
                    double k2 = 2.0*M_PI*n2/L2;
                    fprintf(fk, "%.6g %.6g %.10g\n", k1, k2,
                            o->skacc[(n1 + nm1)*o->kny + (n2 + nm2)]/nfr);
                }
            }
            fclose(fk);

            {
                int     nb = 100, b;
                double *ssum = NULL, *scnt = NULL;
                snew(ssum, nb);
                snew(scnt, nb);
                for (n1 = -nm1; n1 <= nm1; n1++)
                {
                    double k1 = 2.0*M_PI*n1/L1;
                    for (n2 = -nm2; n2 <= nm2; n2++)
                    {
                        double k2 = 2.0*M_PI*n2/L2;
                        double kk = sqrt(k1*k1 + k2*k2);
                        b = (int)(kk/kmax*nb);
                        if (b >= 0 && b < nb)
                        {
                            ssum[b] += o->skacc[(n1 + nm1)*o->kny + (n2 + nm2)]/nfr;
                            scnt[b] += 1.0;
                        }
                    }
                }
                snprintf(kfn, sizeof(kfn), "%s.sk.dat", oprefix);
                fk = fopen(kfn, "w");
                fprintf(fk, "# k(1/nm) S(k)\n");
                for (b = 0; b < nb; b++)
                {
                    double kk = (b + 0.5)*kmax/nb;
                    fprintf(fk, "%.6g %.10g\n", kk,
                            (scnt[b] > 0.0) ? ssum[b]/scnt[b] : 0.0);
                }
                fclose(fk);
                sfree(ssum);
                sfree(scnt);
            }
            fprintf(stderr, "wrote %s.sk2d.dat and %s.sk.dat\n", oprefix, oprefix);
            continue;
        }

        if (o->obs == gcdOBS_TBOND)
        {
            char   tfn[1200];
            FILE  *ft;
            int    b;
            double db  = (o->tblhi - o->tbllo)/o->tblnb;
            double nfr = (o->grid.nsample > 0) ? (double)o->grid.nsample : 1.0;
            long   tot = 0;
            double mean = 0.0;
            for (b = 0; b < o->tblnb; b++)
            {
                tot += o->tblhist[b];
                mean += (o->tbllo + (b + 0.5)*db)*o->tblhist[b];
            }
            if (tot > 0)
            {
                mean /= (double)tot;
            }
            snprintf(tfn, sizeof(tfn), "%s.tbonds.dat", oprefix);
            ft = fopen(tfn, "w");
            if (ft == NULL)
            {
                gmx_fatal(FARGS, "cannot write %s", tfn);
            }
            fprintf(ft, "# topology bond length distribution (F_BONDS)\n");
            fprintf(ft, "# nbonds_mean %.6g  mean_length(nm) %.6g\n",
                    (double)tot/nfr, mean);
            fprintf(ft, "# length(nm) count\n");
            for (b = 0; b < o->tblnb; b++)
            {
                fprintf(ft, "%.6g %.10g\n", o->tbllo + (b + 0.5)*db,
                        o->tblhist[b]/nfr);
            }
            fclose(ft);
            fprintf(stderr, "wrote %s\n", tfn);
            continue;
        }

        if (o->obs == gcdOBS_SPECIES)
        {
            char   sfn[1200];
            FILE  *fs;
            double nfr = (o->grid.nsample > 0) ? (double)o->grid.nsample : 1.0;
            snprintf(sfn, sizeof(sfn), "%s.species.dat", oprefix);
            fs = fopen(sfn, "w");
            if (fs == NULL)
            {
                gmx_fatal(FARGS, "cannot write %s", sfn);
            }
            fprintf(fs, "# solvation species (reference group %s)\n", ref);
            fprintf(fs, "# nframes %ld  nsgroup %d\n", o->grid.nsample, nsgroup);
            fprintf(fs, "# species mean_count\n");
            {
                /* Sort by name: with OpenMP the discovery order (and hence
                 * the index order) is nondeterministic. */
                int idx[256], i, j;
                int n = (o->sp_n < 256) ? o->sp_n : 256;
                for (i = 0; i < n; i++) idx[i] = i;
                for (i = 1; i < n; i++)
                {
                    int key = idx[i];
                    j = i - 1;
                    while (j >= 0 &&
                           strcmp(o->sp_names[idx[j]], o->sp_names[key]) > 0)
                    {
                        idx[j + 1] = idx[j];
                        j--;
                    }
                    idx[j + 1] = key;
                }
                for (i = 0; i < n; i++)
                {
                    fprintf(fs, "%s %.10g\n", o->sp_names[idx[i]],
                            o->sp_counts[idx[i]]/nfr);
                }
            }
            fclose(fs);
            fprintf(stderr, "wrote %s\n", sfn);
            continue;
        }

        switch (o->obs)
        {
            case gcdOBS_CHARGE:  label = "charge (e)";          break;
            case gcdOBS_MASS:    label = "mass (amu)";          break;
            case gcdOBS_DENSITY: label = "density (1/nm^3)";    break;
            case gcdOBS_DIPOLE:  label = "dipole (e*nm)";       break;
            case gcdOBS_CURRENT: label = "current (e*nm/ps)";   break;
            case gcdOBS_VELOCITY:label = "velocity (nm/ps)";    break;
            case gcdOBS_FORCE:   label = "force (kJ/mol/nm)";   break;
            case gcdOBS_CN:      label = "coordination number"; break;
            case gcdOBS_BOND:    label = "bond fraction";       break;
            default:             label = "count";               break;
        }
        if (o->ncomp == 3)
        {
            clab[0] = gcd_comp_xyz[0];
            clab[1] = gcd_comp_xyz[1];
            clab[2] = gcd_comp_xyz[2];
        }

        if (o->obs == gcdOBS_RDF)
        {
            long   sp_n = 1;
            int    d, rb;
            double Vbox = 1.0, rho_sel;
            double rlo = o->axis[0].low;
            double rhi = o->axis[0].up;
            int    nr  = o->axis[0].nbin;
            double dr  = (rhi - rlo)/nr;
            for (d = 1; d < o->ndim; d++)
            {
                sp_n *= o->axis[d].nbin;
            }
            for (d = 0; d < 3; d++)
            {
                Vbox *= box[d][d];
            }
            rho_sel = (Vbox > 0.0) ? obsel.nmol/Vbox : 1.0;
            for (rb = 0; rb < nr; rb++)
            {
                double r1 = rlo + rb*dr;
                double r2 = r1 + dr;
                double Vs = 4.0*M_PI/3.0*(r2*r2*r2 - r1*r1*r1);
                long   spc;
                for (spc = 0; spc < sp_n; spc++)
                {
                    long   idx = ((long)rb*sp_n + spc)*o->grid.ncomp;
                    double dn  = o->den[spc];
                    o->grid.acc[idx] = (dn > 0.0 && Vs > 0.0 && rho_sel > 0.0)
                                       ? o->grid.acc[idx]/(dn*rho_sel*Vs) : 0.0;
                }
            }
            label = "g(r)";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_RDF2D)
        {
            long   sp_n = 1;
            int    d, rb, hb;
            double Vbox = 1.0, rho_sel;
            double rlo = o->axis[0].low;
            int    nr  = o->axis[0].nbin;
            int    nh  = o->axis[1].nbin;
            double dr  = (o->axis[0].up - rlo)/nr;
            double dh  = (o->axis[1].up - o->axis[1].low)/nh;
            for (d = 2; d < o->ndim; d++)
            {
                sp_n *= o->axis[d].nbin;
            }
            for (d = 0; d < 3; d++)
            {
                Vbox *= box[d][d];
            }
            rho_sel = (Vbox > 0.0) ? obsel.nmol/Vbox : 1.0;
            for (rb = 0; rb < nr; rb++)
            {
                double R  = rlo + (rb + 0.5)*dr;
                double Vs = 2.0*M_PI*R*dr*dh;
                for (hb = 0; hb < nh; hb++)
                {
                    long spc;
                    for (spc = 0; spc < sp_n; spc++)
                    {
                        long   idx = (((long)rb*nh + hb)*sp_n + spc)*o->grid.ncomp;
                        double dn  = o->den[spc];
                        o->grid.acc[idx] = (dn > 0.0 && Vs > 0.0 && rho_sel > 0.0)
                                           ? o->grid.acc[idx]/(dn*rho_sel*Vs) : 0.0;
                    }
                }
            }
            label = "g(R,H)";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_FREEVOL)
        {
            long cell;
            for (cell = 0; cell < o->grid.ncell; cell++)
            {
                if (o->den[cell] > 0.0)
                {
                    o->grid.acc[cell*o->grid.ncomp] /= o->den[cell];
                }
            }
            label = "free volume fraction";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_WALLLJ)
        {
            long cell;
            for (cell = 0; cell < o->grid.ncell; cell++)
            {
                if (o->den[cell] > 0.0)
                {
                    o->grid.acc[cell*o->grid.ncomp] /= o->den[cell];
                }
            }
            label = "wall LJ energy (kJ/mol)";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_ORIENT)
        {
            long sp_n = 1;
            int  d, ab;
            long spc;
            int  na = o->axis[0].nbin;
            for (d = 1; d < o->ndim; d++)
            {
                sp_n *= o->axis[d].nbin;
            }
            for (ab = 0; ab < na; ab++)
            {
                for (spc = 0; spc < sp_n; spc++)
                {
                    long   idx = ((long)ab*sp_n + spc)*o->grid.ncomp;
                    double dn  = o->den[spc];
                    o->grid.acc[idx] = (dn > 0.0) ? o->grid.acc[idx]/dn : 0.0;
                }
            }
            label = "P(angle)";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_LOCALANG)
        {
            long sp_n = 1;
            int  d, ab;
            long spc;
            int  na = o->axis[0].nbin;
            for (d = 1; d < o->ndim; d++)
            {
                sp_n *= o->axis[d].nbin;
            }
            for (ab = 0; ab < na; ab++)
            {
                for (spc = 0; spc < sp_n; spc++)
                {
                    long   idx = ((long)ab*sp_n + spc)*o->grid.ncomp;
                    double dn  = o->den[spc];
                    o->grid.acc[idx] = (dn > 0.0) ? o->grid.acc[idx]/dn : 0.0;
                }
            }
            label = "P(local angle)";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_CN || o->obs == gcdOBS_BOND)
        {
            long cell;
            int  c;
            for (cell = 0; cell < o->grid.ncell; cell++)
            {
                if (o->den[cell] > 0.0)
                {
                    for (c = 0; c < o->grid.ncomp; c++)
                    {
                        o->grid.acc[cell*o->grid.ncomp + c] /= o->den[cell];
                    }
                }
            }
            for (c = 0; c < o->ncomp; c++)
            {
                clab[c] = o->shell_label[c];
            }
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_ENERGY)
        {
            long cell;
            int  c;
            for (cell = 0; cell < o->grid.ncell; cell++)
            {
                if (o->den[cell] > 0.0)
                {
                    for (c = 0; c < o->grid.ncomp; c++)
                    {
                        o->grid.acc[cell*o->grid.ncomp + c] /= o->den[cell];
                    }
                }
            }
            clab[0] = "LJ";
            clab[1] = "Coul";
            label = "energy (kJ/mol)";
            scale = 1.0;
        }
        else if (o->obs == gcdOBS_DENSITY && coords == gcdCOORD_CART)
        {
            double dV = 1.0;
            int    d, k;
            for (d = 0; d < o->ndim; d++)
            {
                dV *= (o->axis[d].up - o->axis[d].low)/o->axis[d].nbin;
            }
            for (k = 0; k < 3; k++)
            {
                int used = 0;
                for (d = 0; d < o->ndim; d++)
                {
                    int comp = gcd_axis_component(gcdCOORD_CART, o->axis[d].name);
                    if (comp == k) used = 1;
                }
                if (!used)
                {
                    dV *= box[k][k];
                }
            }
            scale = 1.0/(dV*(double)o->grid.nsample);
        }
        else if (o->obs == gcdOBS_CHARGE || o->obs == gcdOBS_MASS ||
                 o->obs == gcdOBS_DIPOLE || o->obs == gcdOBS_CURRENT ||
                 o->obs == gcdOBS_VELOCITY || o->obs == gcdOBS_FORCE)
        {
            scale = 1.0/(double)(o->grid.nsample > 0 ? o->grid.nsample : 1);
        }
        else if (o->obs == gcdOBS_DENSITY)
        {
            /* Non-Cartesian density: the cell volume depends on the position
             * (Jacobian), so divide each cell by its own volume element and
             * then apply the plain frame average. */
            long cell;
            int  it;
            for (cell = 0; cell < o->grid.ncell; cell++)
            {
                double dv = gcd_cell_dv(&o->grid, cell, (gcd_coord_t)coords, box);
                if (dv <= 0.0)
                {
                    continue;
                }
                if (o->grid.keep_time)
                {
                    for (it = 0; it < o->grid.ntime; it++)
                    {
                        long b = ((long)it*o->grid.ncell + cell)*o->grid.ncomp;
                        o->grid.acc[b] /= dv;
                    }
                }
                else
                {
                    o->grid.acc[(long)cell*o->grid.ncomp] /= dv;
                }
            }
            scale = 1.0/(double)(o->grid.nsample > 0 ? o->grid.nsample : 1);
        }

        sprintf(note, "coords=%d cen=%d ref=%s", coords, com, ref);
        snprintf(outfn, sizeof(outfn), "%s.%s.dat", oprefix, o->name);
        if (gcd_grid_write(&o->grid, outfn, label, clab, scale, note) != 0)
        {
            gmx_fatal(FARGS, "cannot write %s", outfn);
        }
        fprintf(stderr, "wrote %s\n", outfn);
    }

    /* cleanup */
    for (i = 0; i < nout; i++)
    {
        gcd_grid_free(&outs[i].grid);
        if (outs[i].den != NULL)
        {
            sfree(outs[i].den);
        }
        if (outs[i].sstate != NULL)
        {
            sfree(outs[i].sstate);
        }
        if (outs[i].sbin != NULL)
        {
            sfree(outs[i].sbin);
        }
        if (outs[i].mtraj != NULL)
        {
            sfree(outs[i].mtraj);
        }
        if (outs[i].mbin != NULL)
        {
            sfree(outs[i].mbin);
        }
        if (outs[i].clhist != NULL)
        {
            sfree(outs[i].clhist);
        }
        if (outs[i].skacc != NULL)
        {
            sfree(outs[i].skacc);
        }
        if (outs[i].tblhist != NULL)
        {
            sfree(outs[i].tblhist);
        }
        if (outs[i].sp_names != NULL)
        {
            sfree(outs[i].sp_names);
        }
        if (outs[i].sp_counts != NULL)
        {
            sfree(outs[i].sp_counts);
        }
        if (outs[i].ofp != NULL)
        {
            fclose(outs[i].ofp);
        }
    }
    for (i = 0; i < nregion; i++)
    {
        gcd_region_free(regions[i].reg);
    }
    gcd_objects_free(&ob);
    if (have_sel)
    {
        gcd_objects_free(&obsel);
    }
    for (i = 0; i < nsgroup; i++)
    {
        gcd_objects_free(&sgroups[i]);
    }
    if (cengrp_w != NULL)
    {
        sfree(cengrp_w);
    }
    sfree(paircounts);
    if (shellcount != NULL)
    {
        sfree(shellcount);
    }
    if (uf_parent != NULL)
    {
        sfree(uf_parent);
    }
    if (uf_size != NULL)
    {
        sfree(uf_size);
    }
    if (ftimes != NULL)
    {
        sfree(ftimes);
    }
    if (cutmatrix != NULL)
    {
        sfree(cutmatrix);
    }
    sfree(mol_charge);
    sfree(mol_mass);
    if (g_wallx != NULL)
    {
        sfree(g_wallx);
    }

    thanx(stderr);
    return 0;
}
