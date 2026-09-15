/*
 * gcd_analysis.c - implementation of the shared GCD/CPM analysis kernel.
 *
 * See include/gcd_analysis.h and docs/gcd_cpm_postanalysis.md.
 *
 * This first implementation covers P1 of the plan:
 *   - topology-driven object (molecule) selection, index-order independent
 *   - PBC unwrapping and molecule centers
 *   - boolean region expressions over geometric primitives
 *   - Cartesian / cylindrical / spherical coordinate transforms
 *   - N-dimensional binning with dynamic allocation
 *   - self-describing output + companion .meta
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
#include "gcd_analysis.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Per-axis periodicity (1 = minimum image); set by the driver. */
int gcd_pbc[3] = { 1, 1, 1 };

/* ================================================================== */
/* Small helpers                                                      */
/* ================================================================== */

static void gcd_err(char *buf, int len, const char *msg)
{
    if (buf != NULL && len > 0)
    {
        strncpy(buf, msg, len - 1);
        buf[len - 1] = '\0';
    }
}

static double gcd_dot(const double a[3], const double b[3])
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static void gcd_cross(const double a[3], const double b[3], double out[3])
{
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}

static double gcd_norm(const double a[3])
{
    return sqrt(gcd_dot(a, a));
}

static void gcd_normalize(double a[3])
{
    double n = gcd_norm(a);
    if (n > 1e-12)
    {
        a[0] /= n; a[1] /= n; a[2] /= n;
    }
}

/* ================================================================== */
/* Object set                                                         */
/* ================================================================== */

void gcd_objects_free(gcd_objects_t *ob)
{
    if (ob == NULL)
    {
        return;
    }
    if (ob->atom != NULL)         sfree(ob->atom);
    if (ob->mol_start != NULL)    sfree(ob->mol_start);
    if (ob->mol_species != NULL)  sfree(ob->mol_species);
    if (ob->species_name != NULL) sfree(ob->species_name);
    if (ob->atom_mol != NULL)     sfree(ob->atom_mol);
    if (ob->atom_inmol != NULL)   sfree(ob->atom_inmol);
    if (ob->mass != NULL)         sfree(ob->mass);
    if (ob->charge != NULL)       sfree(ob->charge);
    if (ob->x != NULL)            sfree(ob->x);
    if (ob->cen != NULL)          sfree(ob->cen);
    memset(ob, 0, sizeof(*ob));
}

/* Local species table used while the object set is being built. */
#define GCD_MAXSPECIES 256
typedef struct {
    int  n;
    char name[GCD_MAXSPECIES][GCD_NAMELEN];
} gcd_sptable_t;

static int gcd_sp_add(gcd_sptable_t *t, const char *name)
{
    int i;
    for (i = 0; i < t->n; i++)
    {
        if (strncmp(t->name[i], name, GCD_NAMELEN - 1) == 0)
        {
            return i;
        }
    }
    if (t->n >= GCD_MAXSPECIES)
    {
        return 0;
    }
    strncpy(t->name[t->n], name, GCD_NAMELEN - 1);
    t->name[t->n][GCD_NAMELEN - 1] = '\0';
    return t->n++;
}

/* Allocate the atom arrays for a given molecule list.  mol_atoms is a flat
 * list of global atom ids grouped by molecule; mol_start has nmol+1 entries. */
static void gcd_objects_alloc(gcd_objects_t *ob, t_topology *top,
                              int nmol, const int *mol_start,
                              const int *mol_atoms, const int *mol_species,
                              const gcd_sptable_t *spt)
{
    int i, a;

    ob->natoms  = mol_start[nmol];
    ob->nmol    = nmol;
    ob->nspecies = spt->n;

    snew(ob->atom,        ob->natoms > 0 ? ob->natoms : 1);
    snew(ob->mol_start,   nmol + 1);
    snew(ob->mol_species, nmol > 0 ? nmol : 1);
    snew(ob->species_name, (spt->n > 0 ? spt->n : 1));
    snew(ob->atom_mol,    ob->natoms > 0 ? ob->natoms : 1);
    snew(ob->atom_inmol,  ob->natoms > 0 ? ob->natoms : 1);
    snew(ob->mass,        ob->natoms > 0 ? ob->natoms : 1);
    snew(ob->charge,      ob->natoms > 0 ? ob->natoms : 1);
    snew(ob->x,           ob->natoms > 0 ? ob->natoms : 1);
    snew(ob->cen,         nmol > 0 ? nmol : 1);

    for (i = 0; i <= nmol; i++)
    {
        ob->mol_start[i] = mol_start[i];
    }
    for (i = 0; i < ob->natoms; i++)
    {
        ob->atom[i] = mol_atoms[i];
    }
    for (i = 0; i < nmol; i++)
    {
        ob->mol_species[i] = mol_species[i];
    }
    for (i = 0; i < spt->n; i++)
    {
        strncpy(ob->species_name[i], spt->name[i], GCD_NAMELEN - 1);
        ob->species_name[i][GCD_NAMELEN - 1] = '\0';
    }

    /* atom -> molecule / index-within-molecule, mass, charge */
    for (i = 0; i < nmol; i++)
    {
        for (a = mol_start[i]; a < mol_start[i+1]; a++)
        {
            int g = mol_atoms[a];
            ob->atom_mol[a]   = i;
            ob->atom_inmol[a] = a - mol_start[i];
            ob->mass[a]   = top->atoms.atom[g].m;
            ob->charge[a] = top->atoms.atom[g].q;
        }
    }
}

int gcd_objects_build(gcd_objects_t *ob, t_topology *top,
                      int ngrp, const atom_id grp[],
                      gcd_molmode_t mode, int atoms_per_mol,
                      gcd_partial_t partial,
                      char *errbuf, int errlen)
{
    int        nat = top->atoms.nr;
    char      *sel = NULL;
    int       *mol_start = NULL;
    int       *mol_atoms = NULL;
    int       *mol_species = NULL;
    int        nmol = 0, na = 0;
    int        i, a, m;
    gcd_sptable_t spt;

    memset(ob, 0, sizeof(*ob));
    spt.n = 0;

    if (nat <= 0)
    {
        gcd_err(errbuf, errlen, "topology has no atoms");
        return 1;
    }

    snew(sel, nat);
    for (i = 0; i < nat; i++)
    {
        sel[i] = 0;
    }
    for (i = 0; i < ngrp; i++)
    {
        int g = grp[i];
        if (g >= 0 && g < nat)
        {
            sel[g] = 1;
        }
    }

    /* Upper bounds for the temporary arrays. */
    snew(mol_start, nat + 2);
    snew(mol_atoms, nat);
    snew(mol_species, nat);
    mol_start[0] = 0;

    if (mode == gcdMOL_TOPOLOGY)
    {
        /* Molecules come from the topology; a molecule is kept only if all
         * its atoms are selected (or handled per the partial policy). */
        for (m = 0; m < top->mols.nr; m++)
        {
            int a0 = top->mols.index[m];
            int a1 = top->mols.index[m + 1];
            int nsel = 0;
            for (a = a0; a < a1; a++)
            {
                if (sel[a])
                {
                    nsel++;
                }
            }
            if (nsel == 0)
            {
                continue;
            }
            if (nsel != (a1 - a0) && partial == gcdPART_ERROR)
            {
                gcd_err(errbuf, errlen,
                        "index group splits a molecule (topology mode); "
                        "use -partial ignore|fragment");
                sfree(sel); sfree(mol_start); sfree(mol_atoms); sfree(mol_species);
                return 1;
            }
            if (nsel != (a1 - a0) && partial == gcdPART_IGNORE)
            {
                continue;
            }
            {
                const char *rn = top->atoms.resinfo[top->atoms.atom[a0].resind].name[0];
                mol_species[nmol] = gcd_sp_add(&spt, rn);
                for (a = a0; a < a1; a++)
                {
                    if (sel[a])
                    {
                        mol_atoms[na++] = a;
                    }
                }
                nmol++;
                mol_start[nmol] = na;
            }
        }
    }
    else if (mode == gcdMOL_RESIDUE)
    {
        /* Consecutive selected atoms sharing a residue index form a molecule. */
        a = 0;
        while (a < nat)
        {
            if (!sel[a])
            {
                a++;
                continue;
            }
            {
                int r0 = top->atoms.atom[a].resind;
                const char *rn = top->atoms.resinfo[r0].name[0];
                mol_species[nmol] = gcd_sp_add(&spt, rn);
                while (a < nat && sel[a] &&
                       top->atoms.atom[a].resind == r0)
                {
                    mol_atoms[na++] = a;
                    a++;
                }
                nmol++;
                mol_start[nmol] = na;
            }
        }
    }
    else if (mode == gcdMOL_ATOMS)
    {
        if (atoms_per_mol <= 0)
        {
            gcd_err(errbuf, errlen, "-atoms must be > 0 for molmode=atoms");
            sfree(sel); sfree(mol_start); sfree(mol_atoms); sfree(mol_species);
            return 1;
        }
        for (a = 0; a < nat; a++)
        {
            if (!sel[a])
            {
                continue;
            }
            if ((na % atoms_per_mol) == 0)
            {
                mol_species[nmol] = gcd_sp_add(&spt, "object");
                mol_start[nmol] = na;
                nmol++;
            }
            mol_atoms[na++] = a;
        }
        mol_start[nmol] = na;
    }
    else /* gcdMOL_ATOM */
    {
        for (a = 0; a < nat; a++)
        {
            if (!sel[a])
            {
                continue;
            }
            mol_species[nmol] = gcd_sp_add(&spt, "atom");
            mol_atoms[na++] = a;
            nmol++;
            mol_start[nmol] = na;
        }
    }

    sfree(sel);

    if (nmol == 0)
    {
        gcd_err(errbuf, errlen, "no molecules selected");
        sfree(mol_start); sfree(mol_atoms); sfree(mol_species);
        return 1;
    }

    gcd_objects_alloc(ob, top, nmol, mol_start, mol_atoms, mol_species, &spt);

    sfree(mol_start);
    sfree(mol_atoms);
    sfree(mol_species);
    return 0;
}

void gcd_objects_frame(gcd_objects_t *ob, t_trxframe *fr,
                       const matrix box, gcd_center_t cen)
{
    int    m, a, k;
    double half[3];

    for (k = 0; k < 3; k++)
    {
        half[k] = 0.5*box[k][k];
    }

    for (m = 0; m < ob->nmol; m++)
    {
        int a0 = ob->mol_start[m];
        int a1 = ob->mol_start[m + 1];
        rvec anchor;
        double wsum = 0.0;
        double c[3] = {0.0, 0.0, 0.0};

        /* anchor = first atom of the molecule (unwrapped reference) */
        for (k = 0; k < 3; k++)
        {
            anchor[k] = fr->x[ob->atom[a0]][k];
        }

        for (a = a0; a < a1; a++)
        {
            int g = ob->atom[a];
            double w;

            for (k = 0; k < 3; k++)
            {
                double v = fr->x[g][k];
                while (v - anchor[k] >  half[k]) v -= box[k][k];
                while (v - anchor[k] < -half[k]) v += box[k][k];
                ob->x[a][k] = v;
            }

            switch (cen)
            {
                case gcdCEN_CHARGE: w = ob->charge[a]; break;
                case gcdCEN_MASS:   w = ob->mass[a];   break;
                default:            w = 1.0;           break;
            }
            wsum += w;
            for (k = 0; k < 3; k++)
            {
                c[k] += w*ob->x[a][k];
            }
        }

        if (wsum == 0.0)
        {
            wsum = 1.0;
        }
        for (k = 0; k < 3; k++)
        {
            ob->cen[m][k] = c[k]/wsum;
        }
    }
}

/* Weighted center of an arbitrary atom group.  The group is made whole by
 * anchoring at its first atom and taking the minimum image of every other
 * atom, so a group straddling a periodic boundary still gives a sensible
 * center.  w may be NULL (uniform weights). */
void gcd_group_center(const rvec x[], const atom_id atoms[], int n,
                      const real w[], const t_pbc *pbc, rvec out)
{
    rvec   anchor;
    double wsum = 0.0;
    double c[3] = {0.0, 0.0, 0.0};
    int    i, k;

    if (n <= 0)
    {
        out[0] = out[1] = out[2] = 0.0;
        return;
    }
    for (k = 0; k < 3; k++)
    {
        anchor[k] = x[atoms[0]][k];
    }
    for (i = 0; i < n; i++)
    {
        int    g  = atoms[i];
        double wi = (w != NULL) ? (double)w[i] : 1.0;
        rvec   xa, dx;
        for (k = 0; k < 3; k++)
        {
            xa[k] = anchor[k];
        }
        pbc_dx(pbc, x[g], xa, dx);
        wsum += wi;
        for (k = 0; k < 3; k++)
        {
            c[k] += wi*(anchor[k] + dx[k]);
        }
    }
    if (wsum == 0.0)
    {
        wsum = 1.0;
    }
    for (k = 0; k < 3; k++)
    {
        out[k] = c[k]/wsum;
    }
}

/* ================================================================== */
/* Region expression                                                  */
/* ================================================================== */
typedef struct {
    const char *p;
    char       *err;
    int         errlen;
    int         failed;
    const char *const  *names;   /* previously defined region names */
    gcd_regnode_t *const *regs;
    int                 nreg;
} gcd_lex_t;

static void gcd_lex_ws(gcd_lex_t *L)
{
    while (*L->p != '\0' && isspace((unsigned char)*L->p))
    {
        L->p++;
    }
}

static int gcd_lex_ident(gcd_lex_t *L, char *out, int outlen)
{
    int n = 0;
    gcd_lex_ws(L);
    while (*L->p != '\0' &&
           (isalnum((unsigned char)*L->p) || *L->p == '_'))
    {
        if (n < outlen - 1)
        {
            out[n++] = *L->p;
        }
        L->p++;
    }
    out[n] = '\0';
    return n;
}

static int gcd_lex_number(gcd_lex_t *L, double *out)
{
    char *end;
    gcd_lex_ws(L);
    *out = strtod(L->p, &end);
    if (end == L->p)
    {
        return 0;
    }
    L->p = end;
    return 1;
}

static int gcd_lex_axis(gcd_lex_t *L)
{
    char id[8];
    gcd_lex_ws(L);
    if (*L->p == 'x' || *L->p == 'X') { L->p++; return 0; }
    if (*L->p == 'y' || *L->p == 'Y') { L->p++; return 1; }
    if (*L->p == 'z' || *L->p == 'Z') { L->p++; return 2; }
    if (isdigit((unsigned char)*L->p))
    {
        double v;
        if (gcd_lex_number(L, &v))
        {
            return (int)v;
        }
    }
    (void)id;
    return -1;
}

static void gcd_lex_sep(gcd_lex_t *L)
{
    gcd_lex_ws(L);
    if (*L->p == ',')
    {
        L->p++;
    }
    gcd_lex_ws(L);
}

static gcd_regnode_t *gcd_node(gcd_regop_t op)
{
    gcd_regnode_t *n;
    snew(n, 1);
    n->op = op;
    return n;
}

static gcd_regnode_t *gcd_region_copy(const gcd_regnode_t *n)
{
    gcd_regnode_t *c;
    int            k;
    if (n == NULL)
    {
        return NULL;
    }
    c = gcd_node(n->op);
    c->axis = n->axis;
    c->lo   = n->lo;
    c->hi   = n->hi;
    for (k = 0; k < 3; k++)
    {
        c->blo[k] = n->blo[k];
        c->bhi[k] = n->bhi[k];
        c->c[k]   = n->c[k];
    }
    c->r   = n->r;
    c->r2  = n->r2;
    c->dir = n->dir;
    c->a   = gcd_region_copy(n->a);
    c->b   = gcd_region_copy(n->b);
    return c;
}

static gcd_regnode_t *gcd_parse_expr(gcd_lex_t *L);

static gcd_regnode_t *gcd_parse_prim(gcd_lex_t *L)
{
    char            id[32];
    gcd_regnode_t  *n = NULL;
    int             ax;
    double          v;

    if (gcd_lex_ident(L, id, sizeof(id)) == 0)
    {
        gcd_err(L->err, L->errlen, "expected a region primitive");
        L->failed = 1;
        return NULL;
    }

    gcd_lex_ws(L);
    if (*L->p != '(')
    {
        int r;
        for (r = 0; r < L->nreg; r++)
        {
            if (strcmp(L->names[r], id) == 0)
            {
                return gcd_region_copy(L->regs[r]);
            }
        }
        gcd_err(L->err, L->errlen, "unknown region or primitive");
        L->failed = 1;
        return NULL;
    }
    L->p++;

    if (strcmp(id, "slab") == 0)
    {
        n = gcd_node(gcdREG_SLAB);
        ax = gcd_lex_axis(L);
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->lo)) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->hi)) { L->failed = 1; }
        n->axis = ax;
    }
    else if (strcmp(id, "box") == 0)
    {
        int k;
        n = gcd_node(gcdREG_BOX);
        /* box(xlo,xhi,ylo,yhi,zlo,zhi) */
        for (k = 0; k < 3; k++)
        {
            gcd_lex_sep(L);
            if (!gcd_lex_number(L, &n->blo[k])) { L->failed = 1; }
            gcd_lex_sep(L);
            if (!gcd_lex_number(L, &n->bhi[k])) { L->failed = 1; }
        }
    }
    else if (strcmp(id, "sphere") == 0)
    {
        n = gcd_node(gcdREG_SPHERE);
        if (!gcd_lex_number(L, &n->c[0])) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->c[1])) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->c[2])) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->r)) { L->failed = 1; }
    }
    else if (strcmp(id, "cyl") == 0)
    {
        /* cyl(axis, c_u, c_w, r) or cyl(axis, c_u, c_w, r, r2)
         * c_u/c_w are the two coordinates perpendicular to the axis. */
        int u, w;
        n = gcd_node(gcdREG_CYL);
        n->axis = gcd_lex_axis(L);
        u = (n->axis + 1) % 3;
        w = (n->axis + 2) % 3;
        n->c[n->axis] = 0.0;
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->c[u])) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->c[w])) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->r)) { L->failed = 1; }
        gcd_lex_sep(L);
        if (*L->p != ')')
        {
            if (!gcd_lex_number(L, &n->r2)) { L->failed = 1; }
        }
        else
        {
            n->r2 = 0.0;
        }
    }
    else if (strcmp(id, "halfspace") == 0)
    {
        n = gcd_node(gcdREG_HALF);
        n->axis = gcd_lex_axis(L);
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &n->lo)) { L->failed = 1; }
        gcd_lex_sep(L);
        if (!gcd_lex_number(L, &v)) { L->failed = 1; }
        n->dir = (v < 0.0) ? -1 : 1;
    }
    else
    {
        gcd_err(L->err, L->errlen, "unknown region primitive");
        L->failed = 1;
    }

    gcd_lex_ws(L);
    if (*L->p == ')')
    {
        L->p++;
    }
    else
    {
        gcd_err(L->err, L->errlen, "expected ')' in region expression");
        L->failed = 1;
    }

    if (L->failed && (L->err == NULL || L->err[0] == '\0'))
    {
        gcd_err(L->err, L->errlen, "bad argument in region primitive");
    }

    if (L->failed && n != NULL)
    {
        gcd_region_free(n);
        n = NULL;
    }
    return n;
}

static gcd_regnode_t *gcd_parse_factor(gcd_lex_t *L)
{
    gcd_regnode_t *n;
    gcd_lex_ws(L);
    if (*L->p == '(')
    {
        L->p++;
        n = gcd_parse_expr(L);
        gcd_lex_ws(L);
        if (*L->p == ')')
        {
            L->p++;
        }
        else
        {
            gcd_err(L->err, L->errlen, "expected ')'");
            L->failed = 1;
        }
        return n;
    }
    return gcd_parse_prim(L);
}

static gcd_regnode_t *gcd_parse_term(gcd_lex_t *L)
{
    gcd_regnode_t *left = gcd_parse_factor(L);
    gcd_lex_ws(L);
    while (*L->p == '&' && !L->failed)
    {
        gcd_regnode_t *n;
        L->p++;
        n = gcd_node(gcdREG_INTER);
        n->a = left;
        n->b = gcd_parse_factor(L);
        left = n;
        gcd_lex_ws(L);
    }
    return left;
}

static gcd_regnode_t *gcd_parse_expr(gcd_lex_t *L)
{
    gcd_regnode_t *left = gcd_parse_term(L);
    gcd_lex_ws(L);
    while ((*L->p == '+' || *L->p == '-') && !L->failed)
    {
        gcd_regop_t    op = (*L->p == '+') ? gcdREG_UNION : gcdREG_DIFF;
        gcd_regnode_t *n;
        L->p++;
        n = gcd_node(op);
        n->a = left;
        n->b = gcd_parse_term(L);
        left = n;
        gcd_lex_ws(L);
    }
    return left;
}

gcd_regnode_t *gcd_region_parse_ex(const char *expr,
                                   const char *const names[],
                                   gcd_regnode_t *const regs[],
                                   int nreg,
                                   char *errbuf, int errlen)
{
    gcd_lex_t      L;
    gcd_regnode_t *n;

    if (errbuf != NULL && errlen > 0)
    {
        errbuf[0] = '\0';
    }
    L.p = expr;
    L.err = errbuf;
    L.errlen = errlen;
    L.failed = 0;
    L.names = names;
    L.regs  = regs;
    L.nreg  = nreg;

    n = gcd_parse_expr(&L);
    gcd_lex_ws(&L);
    if (*L.p != '\0' && !L.failed)
    {
        gcd_err(errbuf, errlen, "trailing characters in region expression");
        L.failed = 1;
    }
    if (L.failed && n != NULL)
    {
        gcd_region_free(n);
        n = NULL;
    }
    return n;
}

gcd_regnode_t *gcd_region_parse(const char *expr, char *errbuf, int errlen)
{
    return gcd_region_parse_ex(expr, NULL, NULL, 0, errbuf, errlen);
}

void gcd_region_free(gcd_regnode_t *n)
{
    if (n == NULL)
    {
        return;
    }
    gcd_region_free(n->a);
    gcd_region_free(n->b);
    sfree(n);
}

gmx_bool gcd_region_inside(const gcd_regnode_t *n, const rvec x)
{
    if (n == NULL)
    {
        return TRUE;
    }
    switch (n->op)
    {
        case gcdREG_SLAB:
            return (x[n->axis] >= n->lo && x[n->axis] < n->hi);
        case gcdREG_BOX:
            return (x[0] >= n->blo[0] && x[0] < n->bhi[0] &&
                    x[1] >= n->blo[1] && x[1] < n->bhi[1] &&
                    x[2] >= n->blo[2] && x[2] < n->bhi[2]);
        case gcdREG_SPHERE:
        {
            double d[3] = { x[0]-n->c[0], x[1]-n->c[1], x[2]-n->c[2] };
            return (gcd_dot(d, d) <= n->r*n->r);
        }
        case gcdREG_CYL:
        {
            /* perpendicular distance to the coordinate axis n->axis */
            int    u = (n->axis + 1) % 3;
            int    w = (n->axis + 2) % 3;
            double du = x[u] - n->c[u];
            double dw = x[w] - n->c[w];
            double d2 = du*du + dw*dw;
            return (d2 <= n->r*n->r && d2 >= n->r2*n->r2);
        }
        case gcdREG_HALF:
            return (n->dir * (x[n->axis] - n->lo) >= 0.0);
        case gcdREG_UNION:
            return (gcd_region_inside(n->a, x) || gcd_region_inside(n->b, x));
        case gcdREG_INTER:
            return (gcd_region_inside(n->a, x) && gcd_region_inside(n->b, x));
        case gcdREG_DIFF:
            return (gcd_region_inside(n->a, x) && !gcd_region_inside(n->b, x));
    }
    return FALSE;
}

/* ================================================================== */
/* Coordinate transform                                               */
/* ================================================================== */

void gcd_coord_transform(gcd_coord_t c, const rvec x,
                         const double center[3], const double axis[3],
                         double out[3])
{
    double d[3];
    int    k;

    for (k = 0; k < 3; k++)
    {
        d[k] = x[k] - center[k];
    }

    if (c == gcdCOORD_CART)
    {
        out[0] = x[0];
        out[1] = x[1];
        out[2] = x[2];
    }
    else if (c == gcdCOORD_CYL)
    {
        double a[3] = { axis[0], axis[1], axis[2] };
        double e1[3], e2[3], h, perp[3], rr;
        int    i;

        gcd_normalize(a);
        /* build an orthonormal basis (e1,e2) perpendicular to a */
        if (fabs(a[2]) < 0.9)
        {
            e1[0] = a[1]; e1[1] = -a[0]; e1[2] = 0.0;
        }
        else
        {
            e1[0] = 0.0; e1[1] = a[2]; e1[2] = -a[1];
        }
        gcd_normalize(e1);
        gcd_cross(a, e1, e2);

        h = gcd_dot(d, a);
        for (i = 0; i < 3; i++)
        {
            perp[i] = d[i] - h*a[i];
        }
        rr = gcd_norm(perp);
        out[0] = rr;
        out[1] = atan2(gcd_dot(perp, e2), gcd_dot(perp, e1));
        out[2] = h;
    }
    else /* gcdCOORD_SPH */
    {
        double a[3] = { axis[0], axis[1], axis[2] };
        double rr = gcd_norm(d);
        gcd_normalize(a);
        out[0] = rr;
        out[1] = (rr > 1e-12) ? acos(gcd_dot(d, a)/rr) : 0.0;
        out[2] = atan2(d[1], d[0]);
    }
}

void gcd_pair_counts(const gcd_objects_t *a, const gcd_objects_t *b,
                     const t_pbc *pbc, double rmin, double rmax,
                     gmx_bool exclude_same, int counts[])
{
    int    i, j;
    double rmin2 = rmin*rmin;
    double rmax2 = rmax*rmax;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(j)
#endif
    for (i = 0; i < a->nmol; i++)
    {
        counts[i] = 0;
        for (j = 0; j < b->nmol; j++)
        {
            rvec   dx;
            double d2;
            if (exclude_same && i == j)
            {
                continue;
            }
            pbc_dx(pbc, a->cen[i], b->cen[j], dx);
            d2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2];
            if (d2 >= rmin2 && d2 < rmax2)
            {
                counts[i]++;
            }
        }
    }
}

void gcd_pair_counts_cut(const gcd_objects_t *a, const gcd_objects_t *b,
                         const t_pbc *pbc, double rmin, double rmax,
                         const double *cut, int nspb,
                         gmx_bool exclude_same, int counts[])
{
    int    i, j;
    double rmin2 = rmin*rmin;
    double rmax2 = rmax*rmax;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(j)
#endif
    for (i = 0; i < a->nmol; i++)
    {
        int spa = a->mol_species[i];
        counts[i] = 0;
        for (j = 0; j < b->nmol; j++)
        {
            rvec   dx;
            double c2 = rmax2;
            double d2;
            if (exclude_same && i == j)
            {
                continue;
            }
            if (cut != NULL)
            {
                double cc = cut[spa*nspb + b->mol_species[j]];
                if (cc > 0.0 && cc*cc < c2)
                {
                    c2 = cc*cc;
                }
            }
            pbc_dx(pbc, a->cen[i], b->cen[j], dx);
            d2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2];
            if (d2 >= rmin2 && d2 < c2)
            {
                counts[i]++;
            }
        }
    }
}

int gcd_axis_component(gcd_coord_t c, const char *name)
{
    if (c == gcdCOORD_CART)
    {
        if (name[0] == 'x') return 0;
        if (name[0] == 'y') return 1;
        if (name[0] == 'z') return 2;
    }
    else if (c == gcdCOORD_CYL)
    {
        if (name[0] == 'r')     return 0;
        if (name[0] == 'p')     return 1;  /* phi */
        if (name[0] == 'z')     return 2;
    }
    else
    {
        if (name[0] == 'r')     return 0;
        if (name[0] == 't')     return 1;  /* theta */
        if (name[0] == 'p')     return 2;  /* phi */
    }
    return -1;
}

/* ================================================================== */
/* Grid                                                               */
/* ================================================================== */

int gcd_grid_init(gcd_grid_t *g, int ndim, const gcd_axis_t *axis,
                  int keep_time, int ntime_alloc, int ncomp)
{
    long nall;
    int  i;

    memset(g, 0, sizeof(*g));
    if (ndim < 0 || ndim > GCD_MAXDIM)
    {
        return 1;
    }
    g->ndim = ndim;
    g->ncell = 1;
    for (i = 0; i < ndim; i++)
    {
        g->axis[i] = axis[i];
        g->ncell *= axis[i].nbin;
    }
    g->keep_time = keep_time;
    g->ntime = 0;
    g->ntime_alloc = keep_time ? (ntime_alloc > 0 ? ntime_alloc : 1) : 1;
    g->ncomp = (ncomp > 0) ? ncomp : 1;
    g->nsample = 0;
    g->lagvals = NULL;
    g->nlagvals = 0;
    nall = g->ncell * g->ntime_alloc * g->ncomp;
    snew(g->acc, nall);
    for (i = 0; i < nall; i++)
    {
        g->acc[i] = 0.0;
    }
    return 0;
}

void gcd_grid_free(gcd_grid_t *g)
{
    if (g != NULL)
    {
        sfree(g->acc);
        if (g->lagvals != NULL)
        {
            sfree(g->lagvals);
        }
        memset(g, 0, sizeof(*g));
    }
}

long gcd_grid_cell(const gcd_grid_t *g, const double coord[GCD_MAXDIM])
{
    long cell = 0;
    int  d;
    for (d = 0; d < g->ndim; d++)
    {
        double lo = g->axis[d].low;
        double up = g->axis[d].up;
        double db = (up - lo)/g->axis[d].nbin;
        int    idx;
        if (coord[d] < lo || coord[d] >= up)
        {
            return -1;
        }
        idx = (int)((coord[d] - lo)/db);
        if (idx < 0 || idx >= g->axis[d].nbin)
        {
            return -1;
        }
        cell = cell*g->axis[d].nbin + idx;
    }
    return cell;
}

void gcd_grid_accum(gcd_grid_t *g, long cell, int itime, int comp, double val)
{
    long base;
    if (cell < 0 || comp < 0 || comp >= g->ncomp)
    {
        return;
    }
    if (g->keep_time)
    {
        if (itime >= g->ntime_alloc)
        {
            /* grow the time axis dynamically */
            int    old = g->ntime_alloc;
            int    na  = (old > 0) ? old : 1;
            long   i;
            while (na <= itime)
            {
                na *= 2;
            }
            srenew(g->acc, (long)g->ncell*na*g->ncomp);
            for (i = (long)g->ncell*old*g->ncomp;
                 i < (long)g->ncell*na*g->ncomp; i++)
            {
                g->acc[i] = 0.0;
            }
            g->ntime_alloc = na;
        }
        base = ((long)itime*g->ncell + cell)*g->ncomp + comp;
    }
    else
    {
        base = (long)cell*g->ncomp + comp;
    }
    g->acc[base] += val;
}

void gcd_grid_accum_atomic(gcd_grid_t *g, long cell, int itime, int comp, double val)
{
    long base;
    if (cell < 0 || comp < 0 || comp >= g->ncomp)
    {
        return;
    }
    if (g->keep_time)
    {
        gcd_grid_accum(g, cell, itime, comp, val);
        return;
    }
    base = (long)cell*g->ncomp + comp;
#ifdef _OPENMP
#pragma omp atomic
#endif
    g->acc[base] += val;
}

void gcd_grid_nextframe(gcd_grid_t *g)
{
    g->nsample++;
    if (g->keep_time)
    {
        g->ntime++;
    }
}

/* ================================================================== */
/* Output                                                             */
/* ================================================================== */

static void gcd_write_meta(const gcd_grid_t *g, const char *fn,
                           const char *value_label,
                           const char *const comp_labels[],
                           double scale, const char *coord_note)
{
    FILE *fp;
    char  mfn[1024];
    int   d;

    snprintf(mfn, sizeof(mfn), "%s.meta", fn);
    fp = fopen(mfn, "w");
    if (fp == NULL)
    {
        return;
    }
    fprintf(fp, "# gcd_analysis grid metadata (key = value)\n");
    fprintf(fp, "ndim = %d\n", g->ndim);
    fprintf(fp, "keep_time = %d\n", g->keep_time);
    fprintf(fp, "ntime = %d\n", g->ntime);
    fprintf(fp, "nsample = %ld\n", g->nsample);
    fprintf(fp, "ncell = %ld\n", g->ncell);
    fprintf(fp, "scale = %.16g\n", scale);
    fprintf(fp, "value = %s\n", value_label);
    fprintf(fp, "ncomp = %d\n", g->ncomp);
    if (comp_labels != NULL && g->ncomp > 1)
    {
        int c;
        fprintf(fp, "components =");
        for (c = 0; c < g->ncomp; c++)
        {
            fprintf(fp, " %s", comp_labels[c] != NULL ? comp_labels[c] : "?");
        }
        fprintf(fp, "\n");
    }
    fprintf(fp, "coords = %s\n", coord_note != NULL ? coord_note : "cart");
    for (d = 0; d < g->ndim; d++)
    {
        fprintf(fp, "axis%d = %s %d %.16g %.16g\n",
                d, g->axis[d].name, g->axis[d].nbin,
                g->axis[d].low, g->axis[d].up);
    }
    fclose(fp);
}

int gcd_grid_write(const gcd_grid_t *g, const char *fn,
                   const char *value_label,
                   const char *const comp_labels[],
                   double scale, const char *coord_note)
{
    FILE *fp;
    int   d, it;
    char  mfn[1024];

    fp = fopen(fn, "w");
    if (fp == NULL)
    {
        return 1;
    }

    fprintf(fp, "# gcd_analysis v1\n");
    fprintf(fp, "# value: %s\n", value_label);
    if (comp_labels != NULL && g->ncomp > 1)
    {
        int c;
        fprintf(fp, "# components:");
        for (c = 0; c < g->ncomp; c++)
        {
            fprintf(fp, " %s", comp_labels[c] != NULL ? comp_labels[c] : "?");
        }
        fprintf(fp, "\n");
    }
    fprintf(fp, "# coords: %s\n", coord_note != NULL ? coord_note : "cart");
    fprintf(fp, "# dims:");
    for (d = 0; d < g->ndim; d++)
    {
        fprintf(fp, " %s %d %.16g %.16g",
                g->axis[d].name, g->axis[d].nbin,
                g->axis[d].low, g->axis[d].up);
    }
    if (g->keep_time)
    {
        fprintf(fp, " t %d", g->ntime);
    }
    fprintf(fp, "\n");
    fprintf(fp, "# nsample: %ld\n", g->nsample);

    if (g->ndim == 0)
    {
        /* scalar/vector output: one row per frame (or a single average) */
        if (g->keep_time)
        {
            for (it = 0; it < g->ntime; it++)
            {
                int c;
                fprintf(fp, "%d", it);
                for (c = 0; c < g->ncomp; c++)
                {
                    fprintf(fp, " %.10g", g->acc[(long)it*g->ncomp + c]*scale);
                }
                fprintf(fp, "\n");
            }
        }
        else
        {
            int c;
            fprintf(fp, "0");
            for (c = 0; c < g->ncomp; c++)
            {
                fprintf(fp, " %.10g", g->acc[c]*scale);
            }
            fprintf(fp, "\n");
        }
    }
    else
    {
        long cell;
        for (it = 0; it < (g->keep_time ? g->ntime : 1); it++)
        {
            for (cell = 0; cell < g->ncell; cell++)
            {
                long   c2 = cell;
                double coord[GCD_MAXDIM];
                long   base;
                int    c;
                for (d = g->ndim - 1; d >= 0; d--)
                {
                    int nb = g->axis[d].nbin;
                    int idx = (int)(c2 % nb);
                    c2 /= nb;
                    if (d == 0 && g->lagvals != NULL && idx < g->nlagvals)
                    {
                        coord[d] = g->lagvals[idx];
                    }
                    else
                    {
                        coord[d] = g->axis[d].low +
                                   (idx + 0.5)*(g->axis[d].up - g->axis[d].low)/nb;
                    }
                }
                if (g->keep_time)
                {
                    fprintf(fp, "%d", it);
                }
                for (d = 0; d < g->ndim; d++)
                {
                    fprintf(fp, "%s%.6g", (g->keep_time || d > 0) ? " " : "", coord[d]);
                }
                base = ((long)it*g->ncell + cell)*g->ncomp;
                for (c = 0; c < g->ncomp; c++)
                {
                    fprintf(fp, " %.10g", g->acc[base + c]*scale);
                }
                fprintf(fp, "\n");
            }
        }
    }

    fclose(fp);

    snprintf(mfn, sizeof(mfn), "%s.meta", fn);
    (void)mfn;
    gcd_write_meta(g, fn, value_label, comp_labels, scale, coord_note);
    return 0;
}
