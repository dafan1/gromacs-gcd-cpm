/*
 * gcd_analysis.h - shared kernel for the GCD/CPM general post-analysis tools.
 *
 * This is the "single source of truth" for object selection, PBC handling,
 * molecule centers, spatial region expressions, coordinate transforms and
 * N-dimensional binning.  Both the offline driver (g_gcd_analysis) and the
 * future on-the-fly module (gcd_analysis_onfly) are meant to use it.
 *
 * Design notes (see docs/gcd_cpm_postanalysis.md):
 *   - Zero hardcoded species/atom names/atom numbers/molecule counts.
 *   - Objects are whole molecules derived from the topology; the index group
 *     only selects which atoms are considered.  Index order does not matter.
 *   - Region is a boolean expression over geometric primitives (+ & -).
 *   - Output dimensionality is exactly the set of declared bin axes.
 *
 * Units are the GROMACS internal ones: nm, ps, amu, e, kJ/mol.
 */

#ifndef GCD_ANALYSIS_H
#define GCD_ANALYSIS_H

#include "typedefs.h"
#include "vec.h"
#include "pbc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GCD_MAXDIM   3
#define GCD_NAMELEN  32
#define GCD_MAXOUT   64
#define GCD_MAXSEL   32

/* ------------------------------------------------------------------ */
/* Enumerations                                                       */
/* ------------------------------------------------------------------ */

typedef enum {
    gcdCOORD_CART = 0,   /* (x, y, z)                      */
    gcdCOORD_CYL,        /* (r, phi, z)                    */
    gcdCOORD_SPH         /* (r, theta, phi)                */
} gcd_coord_t;

typedef enum {
    gcdCEN_NUMBER = 0,   /* uniform weights                */
    gcdCEN_CHARGE,       /* charge weighted                */
    gcdCEN_MASS,         /* mass weighted                  */
    gcdCEN_GEOM          /* geometry (uniform) center      */
} gcd_center_t;

typedef enum {
    gcdMOL_TOPOLOGY = 0, /* whole molecules from topology  */
    gcdMOL_RESIDUE,      /* consecutive same resind        */
    gcdMOL_ATOMS,        /* user-given atoms per molecule  */
    gcdMOL_ATOM          /* every atom is its own object   */
} gcd_molmode_t;

typedef enum {
    gcdPART_ERROR = 0,   /* a partially selected molecule is fatal */
    gcdPART_IGNORE,      /* drop partially selected molecules      */
    gcdPART_FRAGMENT     /* keep the selected atoms as an object   */
} gcd_partial_t;

typedef enum {
    gcdOBS_DENSITY = 0,  /* number density                 */
    gcdOBS_CHARGE,       /* charge density                 */
    gcdOBS_MASS,         /* mass density                   */
    gcdOBS_COUNT,        /* raw count (no volume norm)     */
    gcdOBS_DIPOLE,       /* molecular dipole q*(r-rcom), vector */
    gcdOBS_CURRENT,      /* charge-weighted velocity q*v, vector */
    gcdOBS_CN,           /* coordination number to -sel, scalar */
    gcdOBS_BOND,         /* association fraction to -sel, scalar */
    gcdOBS_POS,          /* molecule position (used by reduce=msd) */
    gcdOBS_RDF,          /* radial distribution to -sel */
    gcdOBS_ORIENT,       /* molecular orientation angle distribution */
    gcdOBS_VELOCITY,     /* weighted velocity centre (VACF with acf) */
    gcdOBS_ENERGY,       /* LJ + Coulomb interaction energy to -sel */
    gcdOBS_FORCE,        /* weighted force centre */
    gcdOBS_CLUSTER,      /* connected-component cluster size distribution */
    gcdOBS_SK,           /* in-plane partial structure factor S(k) */
    gcdOBS_RDF2D,        /* 2D pair distribution g(R,H) */
    gcdOBS_FREEVOL,      /* free-volume fraction from probe sampling */
    gcdOBS_TBOND,        /* topology bond length distribution (F_BONDS) */
    gcdOBS_SPECIES,      /* solvation species (coordination combination) */
    gcdOBS_TRAJ,         /* per-molecule centre trajectory output */
    gcdOBS_DISTMAT,      /* per-frame centre-centre distance matrix */
    gcdOBS_LOCALANG,     /* local-frame neighbour angle to the molecular axis */
    gcdOBS_WALLLJ        /* LJ interaction with a fixed wall */
} gcd_obs_t;

typedef enum {
    gcdRED_AVG = 0,      /* average over frames            */
    gcdRED_NONE,         /* keep the frame (time) axis     */
    gcdRED_ACF,          /* autocorrelation vs lag         */
    gcdRED_SURVIVAL,     /* pair survival probability vs lag */
    gcdRED_MSD,          /* mean square displacement vs lag */
    gcdRED_VACF,         /* per-molecule velocity autocorrelation vs lag */
    gcdRED_NGP,          /* non-Gaussian parameter vs lag (needs obs=pos) */
    gcdRED_VANHOVE       /* van Hove self-correlation at a fixed lag */
} gcd_reduce_t;

/* ------------------------------------------------------------------ */
/* Binning grid                                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    char   name[GCD_NAMELEN];  /* "x","y","z","r","phi","theta" */
    int    nbin;
    double low, up;
} gcd_axis_t;

typedef struct {
    int        ndim;
    gcd_axis_t axis[GCD_MAXDIM];
    int        keep_time;      /* 1: keep time axis, 0: frame average */
    int        ntime;          /* number of time samples (frames)     */
    int        ntime_alloc;
    int        ncomp;          /* components per cell (1 scalar, 3 vec)*/
    long       ncell;          /* product of nbin                     */
    double    *acc;            /* [ncell*ncomp] or [ncell*ntime*ncomp]*/
    long       nsample;        /* frames accumulated                  */
    double    *lagvals;        /* optional explicit values for axis 0 */
    int        nlagvals;
} gcd_grid_t;

/* ------------------------------------------------------------------ */
/* Region expression (boolean combination of primitives)              */
/* ------------------------------------------------------------------ */

typedef enum {
    gcdREG_SLAB = 0, gcdREG_BOX, gcdREG_SPHERE, gcdREG_CYL, gcdREG_HALF,
    gcdREG_UNION, gcdREG_INTER, gcdREG_DIFF
} gcd_regop_t;

typedef struct gcd_regnode {
    gcd_regop_t op;
    int    axis;        /* 0/1/2 for slab/half/cyl axis          */
    double lo, hi;      /* slab lo/hi                            */
    double blo[3], bhi[3]; /* box lower/upper per dimension      */
    double c[3];        /* center for sphere/cyl                 */
    double r, r2;       /* sphere radius, cyl inner/outer radii  */
    int    dir;         /* halfspace direction (+1: x.axis >= lo)*/
    struct gcd_regnode *a, *b;
} gcd_regnode_t;

/* ------------------------------------------------------------------ */
/* Object set (molecules + atoms)                                     */
/* ------------------------------------------------------------------ */

typedef struct {
    int      natoms;             /* atoms in the selected set        */
    int      nmol;               /* number of objects (molecules)    */
    atom_id *atom;               /* [natoms] global ids, mol-grouped */
    int     *mol_start;          /* [nmol+1] offsets into atom[]     */
    int     *mol_species;        /* [nmol]                           */
    int      nspecies;
    char   (*species_name)[GCD_NAMELEN];
    int     *atom_mol;           /* [natoms] -> local molecule index */
    int     *atom_inmol;         /* [natoms] -> index within molecule*/
    real    *mass;               /* [natoms]                         */
    real    *charge;             /* [natoms]                         */
    rvec    *x;                  /* [natoms] unwrapped per frame     */
    rvec    *cen;                /* [nmol] centers of current frame  */
} gcd_objects_t;

/* ------------------------------------------------------------------ */
/* API                                                                */
/* ------------------------------------------------------------------ */

/* Build the object set from the topology and a selected atom group.
 * Returns 0 on success, non-zero on error (message in errbuf). */
int  gcd_objects_build(gcd_objects_t *ob, t_topology *top,
                       int ngrp, const atom_id grp[],
                       gcd_molmode_t mode, int atoms_per_mol,
                       gcd_partial_t partial,
                       char *errbuf, int errlen);
void gcd_objects_free(gcd_objects_t *ob);

/* Unwrap the current frame into ob->x (per molecule, anchored at its first
 * atom) and refresh ob->cen according to the center type. */
void gcd_objects_frame(gcd_objects_t *ob, t_trxframe *fr,
                       const matrix box, gcd_center_t cen);

/* Weighted center of an arbitrary atom group, made whole by anchoring at its
 * first atom (minimum image).  w may be NULL for uniform weights. */
void gcd_group_center(const rvec x[], const atom_id atoms[], int n,
                      const real w[], const t_pbc *pbc, rvec out);

/* Region expression parser.  Returns NULL on error.
 * gcd_region_parse_ex additionally resolves identifiers against previously
 * defined named regions (names[0..nreg-1] -> regs[0..nreg-1]), so that
 * "both = up + down" works. */
gcd_regnode_t *gcd_region_parse(const char *expr, char *errbuf, int errlen);
gcd_regnode_t *gcd_region_parse_ex(const char *expr,
                                   const char *const names[],
                                   gcd_regnode_t *const regs[],
                                   int nreg,
                                   char *errbuf, int errlen);
void           gcd_region_free(gcd_regnode_t *n);
gmx_bool       gcd_region_inside(const gcd_regnode_t *n, const rvec x);

/* Transform a position into the requested coordinate system.
 * center/axis are used by CYL/SPH (axis is normalized internally). */
void gcd_coord_transform(gcd_coord_t c, const rvec x,
                         const double center[3], const double axis[3],
                         double out[3]);

/* Per-axis periodicity used by the minimum-image helpers: 1 = periodic,
 * 0 = non-periodic (e.g. the confined direction of a slit/channel). */
extern int gcd_pbc[3];

/* Count, for every molecule of set a, how many molecules of set b have their
 * center within [rmin, rmax) (minimum image).  counts must have a->nmol
 * entries.  exclude_same drops the self pair when a == b. */
void gcd_pair_counts(const gcd_objects_t *a, const gcd_objects_t *b,
                     const t_pbc *pbc, double rmin, double rmax,
                     gmx_bool exclude_same, int counts[]);

/* As gcd_pair_counts, but cut[spa*nspb + spb] gives an extra per-species-pair
 * upper cutoff (0 means no extra cutoff).  Species ids are mol_species. */
void gcd_pair_counts_cut(const gcd_objects_t *a, const gcd_objects_t *b,
                         const t_pbc *pbc, double rmin, double rmax,
                         const double *cut, int nspb,
                         gmx_bool exclude_same, int counts[]);

/* Grid handling. */
int  gcd_grid_init(gcd_grid_t *g, int ndim, const gcd_axis_t *axis,
                   int keep_time, int ntime_alloc, int ncomp);
void gcd_grid_free(gcd_grid_t *g);
/* Returns the flat cell index, or -1 if the coordinate is outside. */
long gcd_grid_cell(const gcd_grid_t *g, const double coord[GCD_MAXDIM]);
void gcd_grid_accum(gcd_grid_t *g, long cell, int itime, int comp, double val);
/* Thread-safe accumulation (OpenMP atomic) for frame-averaged grids. */
void gcd_grid_accum_atomic(gcd_grid_t *g, long cell, int itime, int comp, double val);
void gcd_grid_nextframe(gcd_grid_t *g);

/* Write a grid to a self-describing text file (+ companion .meta).
 * value_label is e.g. "density (1/nm^3)".  comp_labels has g->ncomp entries
 * (may be NULL for scalar).  scale is applied to every accumulated value. */
int  gcd_grid_write(const gcd_grid_t *g, const char *fn,
                    const char *value_label,
                    const char *const comp_labels[],
                    double scale, const char *coord_note);

/* Convenience: index of an axis name in a coord system, or -1. */
int gcd_axis_component(gcd_coord_t c, const char *name);

#ifdef __cplusplus
}
#endif

#endif /* GCD_ANALYSIS_H */
