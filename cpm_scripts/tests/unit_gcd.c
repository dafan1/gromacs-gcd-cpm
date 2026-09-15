/*
 * unit_gcd.c - unit tests for the GCD/CPM analysis kernel (gcd_analysis.c).
 *
 * Exercises the pure, side-effect-free parts that are easy to get wrong:
 *   - the region-expression parser and its primitives/operators,
 *   - the coordinate transforms and axis-name mapping,
 *   - the N-dimensional binning grid.
 *
 * Build and run with cpm_scripts/tests/run.sh <build_dir>.
 */

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "gcd_analysis.h"

static int nfail = 0;
static int npass = 0;

#define CHECK(cond, msg)                                            \
    do {                                                            \
        if (cond) { npass++; }                                      \
        else { nfail++; printf("FAIL: %s\n", msg); }                \
    } while (0)

static int near(double a, double b, double tol)
{
    return fabs(a - b) <= tol;
}

static void setv(rvec v, double a, double b, double c)
{
    v[0] = a; v[1] = b; v[2] = c;
}

/* Parse expr and check inside() against a set of points. */
static void region_case(const char *expr, const rvec pts[], const int want[], int n)
{
    char           err[256];
    gcd_regnode_t *r = gcd_region_parse(expr, err, sizeof(err));
    int            i;

    if (r == NULL)
    {
        nfail++;
        printf("FAIL: parse '%s': %s\n", expr, err);
        return;
    }
    for (i = 0; i < n; i++)
    {
        gmx_bool got = gcd_region_inside(r, pts[i]);
        if ((int)got != want[i])
        {
            nfail++;
            printf("FAIL: '%s' at (%.2f,%.2f,%.2f): got %d want %d\n",
                   expr, pts[i][0], pts[i][1], pts[i][2], (int)got, want[i]);
        }
        else
        {
            npass++;
        }
    }
    gcd_region_free(r);
}

static void test_regions(void)
{
    rvec p[8];

    setv(p[0], 0.5, 0.5, 1.5);
    setv(p[1], 0.5, 0.5, 2.5);
    setv(p[2], 0.5, 0.5, 0.5);
    setv(p[3], 2.5, 2.5, 2.5);
    setv(p[4], 1.5, 0.0, 0.0);
    setv(p[5], 0.0, 1.5, 0.0);
    setv(p[6], 0.5, 0.5, 2.0);
    setv(p[7], 3.5, 0.5, 0.5);

    {
        const int want[8] = { 1, 0, 0, 0, 0, 0, 0, 0 };
        region_case("slab(z, 1, 2)", p, want, 8);
    }
    {
        const int want[8] = { 1, 1, 1, 0, 0, 0, 1, 0 };
        region_case("box(0, 1, 0, 1, 0, 3)", p, want, 8);
    }
    {
        const int want[8] = { 0, 0, 1, 0, 1, 1, 0, 0 };
        region_case("sphere(0, 0, 0, 1.6)", p, want, 8);
    }
    {
        const int want[8] = { 1, 1, 1, 0, 0, 0, 1, 0 };
        region_case("cyl(z, 0, 0, 0.75)", p, want, 8);
    }
    {
        const int want[8] = { 1, 1, 0, 1, 0, 0, 1, 0 };
        region_case("halfspace(z, 1, 1)", p, want, 8);
    }
    {
        const int want[8] = { 0, 1, 1, 1, 1, 1, 1, 1 };
        region_case("slab(z, 0, 0.6) + slab(z, 2, 3)", p, want, 8);
    }
    {
        const int want[8] = { 1, 1, 1, 1, 1, 1, 0, 1 };
        region_case("slab(z, 0, 3) - slab(z, 1.9, 2.1)", p, want, 8);
    }
    {
        const int want[8] = { 1, 0, 0, 0, 0, 0, 0, 0 };
        region_case("box(0, 2, 0, 2, 0, 2) & slab(z, 1, 2)", p, want, 8);
    }
    {
        const int want[8] = { 0, 1, 1, 1, 1, 0, 1, 1 };
        region_case("(slab(z, 0, 1) + slab(z, 2, 3)) & halfspace(x, 0.1, 1)",
                    p, want, 8);
    }
    {
        const int want[8] = { 0, 0, 1, 1, 0, 0, 0, 0 };
        region_case("box(0, 1, 0, 1, 0, 1) + box(2, 3, 2, 3, 2, 3)", p, want, 8);
    }
}

static void test_named_regions(void)
{
    char           err[256];
    const char    *names[1];
    gcd_regnode_t *regs[1];
    gcd_regnode_t *r;
    rvec           x;

    names[0] = "up";
    regs[0]  = gcd_region_parse("slab(z, 1, 2)", err, sizeof(err));
    CHECK(regs[0] != NULL, "named base region parses");

    r = gcd_region_parse_ex("up + slab(z, 3, 4)", names, regs, 1, err, sizeof(err));
    CHECK(r != NULL, "named region reference parses");
    if (r != NULL)
    {
        setv(x, 0, 0, 1.5);
        CHECK(gcd_region_inside(r, x) == TRUE, "named 'up' is inside");
        setv(x, 0, 0, 3.5);
        CHECK(gcd_region_inside(r, x) == TRUE, "added slab is inside");
        setv(x, 0, 0, 2.5);
        CHECK(gcd_region_inside(r, x) == FALSE, "gap is outside");
        gcd_region_free(r);
    }
    gcd_region_free(regs[0]);
}

static void test_region_errors(void)
{
    char           err[256];
    gcd_regnode_t *r;

    r = gcd_region_parse("slab(z, 1)", err, sizeof(err));
    CHECK(r == NULL, "missing slab argument is rejected");
    if (r != NULL) gcd_region_free(r);

    r = gcd_region_parse("bogus(1, 2)", err, sizeof(err));
    CHECK(r == NULL, "unknown primitive is rejected");
    if (r != NULL) gcd_region_free(r);

    r = gcd_region_parse("slab(z, 1, 2) junk", err, sizeof(err));
    CHECK(r == NULL, "trailing characters are rejected");
    if (r != NULL) gcd_region_free(r);

    r = gcd_region_parse("(slab(z, 0, 1)", err, sizeof(err));
    CHECK(r == NULL, "unbalanced parenthesis is rejected");
    if (r != NULL) gcd_region_free(r);

    r = gcd_region_parse("nope", err, sizeof(err));
    CHECK(r == NULL, "unknown identifier is rejected");
    if (r != NULL) gcd_region_free(r);
}

static void test_coords(void)
{
    double center[3] = { 0.0, 0.0, 0.0 };
    double az[3]     = { 0.0, 0.0, 1.0 };
    double out[3];
    rvec   x;

    setv(x, 1.0, 2.0, 3.0);
    gcd_coord_transform(gcdCOORD_CART, x, center, az, out);
    CHECK(near(out[0], 1.0, 1e-12) && near(out[1], 2.0, 1e-12)
          && near(out[2], 3.0, 1e-12), "CART is the identity");

    setv(x, 3.0, 4.0, 5.0);
    gcd_coord_transform(gcdCOORD_CYL, x, center, az, out);
    CHECK(near(out[0], 5.0, 1e-9), "CYL r = hypot(x,y)");
    CHECK(near(out[2], 5.0, 1e-9), "CYL z = z");

    setv(x, 0.0, 1.0, 0.0);
    gcd_coord_transform(gcdCOORD_CYL, x, center, az, out);
    CHECK(near(out[0], 1.0, 1e-9), "CYL r (unit)");
    CHECK(near(fabs(out[1]), 0.0, 1e-9), "CYL phi = 0 on the reference direction");

    setv(x, 0.0, 0.0, 2.0);
    gcd_coord_transform(gcdCOORD_SPH, x, center, az, out);
    CHECK(near(out[0], 2.0, 1e-9), "SPH r");
    CHECK(near(out[1], 0.0, 1e-9), "SPH theta = 0 on the axis");

    setv(x, 1.0, 0.0, 0.0);
    gcd_coord_transform(gcdCOORD_SPH, x, center, az, out);
    CHECK(near(out[0], 1.0, 1e-9), "SPH r (equator)");
    CHECK(near(out[1], M_PI / 2.0, 1e-9), "SPH theta = pi/2 on the equator");
    CHECK(near(out[2], 0.0, 1e-9), "SPH phi = 0");

    CHECK(gcd_axis_component(gcdCOORD_CART, "x") == 0, "axis x");
    CHECK(gcd_axis_component(gcdCOORD_CART, "z") == 2, "axis z");
    CHECK(gcd_axis_component(gcdCOORD_CYL, "r") == 0, "cyl r");
    CHECK(gcd_axis_component(gcdCOORD_CYL, "phi") == 1, "cyl phi");
    CHECK(gcd_axis_component(gcdCOORD_CYL, "z") == 2, "cyl z");
    CHECK(gcd_axis_component(gcdCOORD_SPH, "theta") == 1, "sph theta");
    CHECK(gcd_axis_component(gcdCOORD_SPH, "phi") == 2, "sph phi");
    CHECK(gcd_axis_component(gcdCOORD_CART, "q") == -1, "unknown axis");
}

static void test_group_center(void)
{
    matrix  box = {{6.0, 0.0, 0.0}, {0.0, 6.0, 0.0}, {0.0, 0.0, 6.0}};
    t_pbc   pbc;
    rvec    x[4];
    atom_id idx[4];
    real    w[4];
    rvec    out;
    int     i;

    set_pbc(&pbc, epbcXYZ, box);
    for (i = 0; i < 4; i++)
    {
        idx[i] = i;
    }

    setv(x[0], 1.0, 1.0, 1.0);
    setv(x[1], 3.0, 1.0, 1.0);
    gcd_group_center(x, idx, 2, NULL, &pbc, out);
    CHECK(near(out[0], 2.0, 1e-9) && near(out[1], 1.0, 1e-9)
          && near(out[2], 1.0, 1e-9), "group center (uniform)");

    setv(x[0], 5.9, 1.0, 1.0);
    setv(x[1], 0.1, 1.0, 1.0);
    gcd_group_center(x, idx, 2, NULL, &pbc, out);
    CHECK(near(out[0], 6.0, 1e-9), "group center unwraps across the boundary");

    setv(x[0], 0.0, 0.0, 0.0);
    setv(x[1], 2.0, 0.0, 0.0);
    w[0] = 1.0; w[1] = 3.0;
    gcd_group_center(x, idx, 2, w, &pbc, out);
    CHECK(near(out[0], 1.5, 1e-9), "group center weighted");

    setv(x[0], 2.0, 3.0, 4.0);
    gcd_group_center(x, idx, 1, NULL, &pbc, out);
    CHECK(near(out[0], 2.0, 1e-9) && near(out[1], 3.0, 1e-9)
          && near(out[2], 4.0, 1e-9), "group center single atom");

    gcd_group_center(x, idx, 0, NULL, &pbc, out);
    CHECK(near(out[0], 0.0, 1e-9), "group center empty is zero");
}

static void test_grid(void)
{
    gcd_grid_t g;
    gcd_axis_t ax[2];
    double     c[GCD_MAXDIM];

    strncpy(ax[0].name, "z", GCD_NAMELEN - 1);
    ax[0].name[GCD_NAMELEN - 1] = '\0';
    ax[0].nbin = 4; ax[0].low = 0.0; ax[0].up = 4.0;
    strncpy(ax[1].name, "r", GCD_NAMELEN - 1);
    ax[1].name[GCD_NAMELEN - 1] = '\0';
    ax[1].nbin = 2; ax[1].low = 0.0; ax[1].up = 2.0;

    CHECK(gcd_grid_init(&g, 2, ax, 0, 1, 1) == 0, "grid init");
    CHECK(g.ncell == 8, "grid ncell = 4*2");

    c[0] = 0.5; c[1] = 0.5;
    CHECK(gcd_grid_cell(&g, c) == 0, "cell (0.5,0.5) -> 0");
    c[0] = 1.5; c[1] = 1.5;
    CHECK(gcd_grid_cell(&g, c) == 1 * 2 + 1, "cell (1.5,1.5) -> 3");
    c[0] = 3.9; c[1] = 1.9;
    CHECK(gcd_grid_cell(&g, c) == 3 * 2 + 1, "cell (3.9,1.9) -> 7");
    c[0] = 4.5; c[1] = 0.5;
    CHECK(gcd_grid_cell(&g, c) == -1, "above range -> -1");
    c[0] = -0.1; c[1] = 0.5;
    CHECK(gcd_grid_cell(&g, c) == -1, "below range -> -1");

    gcd_grid_accum(&g, 3, 0, 0, 2.0);
    gcd_grid_accum(&g, 3, 0, 0, 3.0);
    CHECK(near(g.acc[3], 5.0, 1e-12), "grid accum sums");

    gcd_grid_free(&g);
}

int main(void)
{
    test_regions();
    test_named_regions();
    test_region_errors();
    test_coords();
    test_group_center();
    test_grid();

    printf("%d passed, %d failed\n", npass, nfail);
    return (nfail == 0) ? 0 : 1;
}
